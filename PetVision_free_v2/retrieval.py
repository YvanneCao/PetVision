
import os
import json
import joblib
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from torchvision.datasets import OxfordIIITPet
from transformers import CLIPModel, CLIPProcessor


# 项目路径
BASE_DIR = Path(__file__).resolve().parent

ASSET_DIR = BASE_DIR

DATA_ROOT = os.environ.get(
    "PETVISION_DATA_ROOT",
    str(BASE_DIR / "data")
)


# 自动选择运行设备
device = torch.device("cpu")
if device.type == "cpu":
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))

print("运行设备：", device)


# 加载图库信息
with open(
    ASSET_DIR / "gallery_manifest.json",
    encoding="utf-8"
) as f:

    manifest = json.load(f)


# 加载数据集
print("正在加载Oxford-IIIT Pet数据集...")

train_ds = OxfordIIITPet(
    root=DATA_ROOT,
    split="trainval",
    target_types="category",
    download=True
)

test_ds = OxfordIIITPet(
    root=DATA_ROOT,
    split="test",
    target_types="category",
    download=True
)


# 加载CLIP模型
MODEL_NAME = manifest["model_name"]

model_kwargs = {}

if manifest.get("model_revision"):

    model_kwargs["revision"] = (
        manifest["model_revision"]
    )

print("正在加载CLIP模型...")

processor = CLIPProcessor.from_pretrained(
    MODEL_NAME,
    **model_kwargs
)

model = CLIPModel.from_pretrained(
    MODEL_NAME,
    **model_kwargs
)

model = model.to(device)
model.eval()


# 加载图库向量
gallery_embeddings_cpu = torch.from_numpy(
    np.load(
        ASSET_DIR / "gallery_embeddings.npy"
    )
).float()

gallery_embeddings = (
    gallery_embeddings_cpu.to(device)
)

gallery_labels = np.load(
    ASSET_DIR / "gallery_labels.npy"
)


# 检查图库顺序
current_names = [
    Path(p).name for p in train_ds._images
]

if current_names != manifest["image_names"]:

    raise RuntimeError(
        "图库图片顺序与缓存不一致。"
    )

if list(train_ds.classes) != manifest["classes"]:

    raise RuntimeError(
        "品种类别映射与缓存不一致。"
    )

if not np.array_equal(
    gallery_labels,
    np.asarray(train_ds._labels)
):

    raise RuntimeError(
        "图库标签与缓存不一致。"
    )

if gallery_embeddings.ndim != 2 or gallery_embeddings.shape[1] != 512:
    raise RuntimeError("图库特征维度不正确。")

if not np.array_equal(gallery_labels, np.asarray(manifest["labels"])):
    raise RuntimeError("图库标签与导出清单不一致。")

if len(gallery_embeddings) != len(train_ds):

    raise RuntimeError(
        "图库向量数量与图片数量不一致。"
    )


# 加载Linear Probe分类器
breed_classifier = joblib.load(
    ASSET_DIR / "breed_classifier.joblib"
)

if breed_classifier.n_features_in_ != gallery_embeddings.shape[1]:
    raise RuntimeError("分类器输入维度与图库不一致。")
if not np.array_equal(breed_classifier.classes_, np.unique(gallery_labels)):
    raise RuntimeError("分类器类别与图库不一致。")

print("图库及品种分类器加载成功！")


category_prompts = {'cat': 'a photo of a cat', 'dog': 'a photo of a dog', 'person': 'a photo of a person', 'car': 'a photo of a car', 'building': 'a photo of a building', 'landscape': 'a photo of a natural landscape', 'food': 'a photo of food', 'flower': 'a photo of a flower', 'bird': 'a photo of a bird', 'rabbit': 'a photo of a rabbit', 'horse': 'a photo of a horse', 'fish': 'a photo of a fish', 'object': 'a photo of a household object', 'document': 'an image of a text document'}

category_names = list(category_prompts.keys())


@torch.inference_mode()
def encode_images(images):

    # 确保图片为RGB格式
    images = [img.convert("RGB") for img in images]

    # 图像预处理
    inputs = processor(
        images=images,
        return_tensors="pt"
    )

    pixel_values = inputs["pixel_values"].to(device)

    # CLIP图像编码器
    vision_outputs = model.vision_model(
        pixel_values=pixel_values
    )

    # 获取图像特征
    pooled_output = vision_outputs.pooler_output

    image_features = model.visual_projection(
        pooled_output
    )

    # L2归一化
    image_features = F.normalize(
        image_features,
        p=2,
        dim=-1
    )

    return image_features.cpu()



def get_class_name(dataset, label):
    classes = getattr(dataset, "classes", None)

    if classes is not None:
        return str(classes[int(label)])

    return str(label)



@torch.inference_mode()
def build_text_features():

    inputs = processor.tokenizer(
        list(category_prompts.values()),
        padding=True,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    text_outputs = model.text_model(**inputs)

    features = model.text_projection(
        text_outputs.pooler_output
    )

    return F.normalize(features, p=2, dim=-1)



@torch.inference_mode()
def check_pet_image(image, query_features=None):

    # 提取输入图片的特征
    image_features = (encode_images([image]) if query_features is None else query_features).to(device)

    # 计算图像与各类别文本之间的相似度
    similarities = (
        image_features @ category_text_features.T
    ).squeeze(0)

    scores = {
        name: float(similarities[i].item())
        for i, name in enumerate(category_names)
    }

    # 猫狗类别中的最高相似度
    pet_score = max(
        scores["cat"],
        scores["dog"]
    )

    # 非猫狗类别中的最高相似度
    other_score = max(
        score
        for name, score in scores.items()
        if name not in ["cat", "dog"]
    )

    predicted_category = max(
        scores,
        key=scores.get
    )

    # 当非猫狗类别明显占优时，拒绝检索
    is_pet = other_score <= pet_score + 0.01

    return is_pet, predicted_category, scores



def weighted_breed_vote(labels, scores, temperature=0.05):

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    # Softmax相似度权重
    weights = np.exp(
        (scores - scores.max()) / temperature
    )

    weights = weights / weights.sum()

    # 将同品种图片的权重累加
    breed_scores = {}

    for label, weight in zip(labels, weights):

        label = int(label)

        breed_scores[label] = (
            breed_scores.get(label, 0.0)
            + float(weight)
        )

    # 按品种得分降序排列
    ranked_breeds = sorted(
        breed_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked_breeds



@torch.inference_mode()
def retrieve_with_breed(
    query_image,
    top_k=5,
    vote_k=20,
    query_features=None
):

    # 1. 提取查询图像特征
    query_features = (encode_images([query_image]) if query_features is None else query_features).to(device)

    # 2. 计算与图库的余弦相似度
    similarities = (
        query_features @ gallery_embeddings.T
    ).squeeze(0)

    # 3. 获取Top-20近邻
    k = min(
        max(top_k, vote_k),
        len(gallery_labels)
    )

    scores, indices = torch.topk(
        similarities,
        k=k
    )

    scores = scores.cpu().numpy()
    indices = indices.cpu().numpy()

    labels = gallery_labels[indices]

    # ==================================
    # 方法一：Top-20相似度加权投票
    # ==================================

    ranked_breeds = weighted_breed_vote(
        labels[:vote_k],
        scores[:vote_k],
        temperature=0.05
    )

    knn_predictions = []

    for label, weight in ranked_breeds[:3]:

        knn_predictions.append({
            "name": get_class_name(train_ds, label),
            "weight": float(weight)
        })

    # ==================================
    # 方法二：Linear Probe品种分类
    # ==================================

    query_numpy = query_features.cpu().numpy()

    probabilities = breed_classifier.predict_proba(
        query_numpy
    )[0]

    ranked_indices = np.argsort(
        probabilities
    )[::-1][:3]

    breed_predictions = []

    for idx in ranked_indices:

        label = breed_classifier.classes_[idx]

        breed_predictions.append({
            "name": get_class_name(train_ds, label),
            "weight": float(probabilities[idx])
        })

    # ==================================
    # 网页只展示Top-5相似图片
    # ==================================

    results = []

    for rank, (idx, score) in enumerate(
        zip(indices[:top_k], scores[:top_k])
    ):

        image, label = train_ds[int(idx)]

        breed_name = get_class_name(
            train_ds,
            label
        )

        caption = (
            f"Breed: {breed_name} | "
            f"Similarity: {score:.4f}"
        )

        results.append((image, caption))

    return results, breed_predictions, knn_predictions



category_text_features = build_text_features()

# 文本提示固定；保留其向量，释放不再使用的文本编码器。
del model.text_model
del model.text_projection
import gc
gc.collect()

print("PetVision AI模块初始化完成！")

