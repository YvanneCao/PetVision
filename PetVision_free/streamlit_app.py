"""PetVision: Streamlit Community Cloud demo, original CLIP retrieval/classifiers."""
import io
import json
import time
import traceback
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="PetVision | 宠物智能检索", page_icon="🐾", layout="wide")
ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "gallery_manifest.json").read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def load_backend():
    import retrieval
    return retrieval, Lock()


def read_upload(file):
    if file.size > 10 * 1024 * 1024:
        raise ValueError("图片文件过大，请上传不超过 10 MB 的图片。")
    try:
        with Image.open(io.BytesIO(file.getvalue())) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("图片像素过多，请缩小后重试。")
            return ImageOps.exif_transpose(image).convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法读取图片，请上传有效的图像文件。") from exc


def thumbnail(image, size=(640, 640)):
    out = image.copy().convert("RGB")
    out.thumbnail(size)
    return out


def run_query(upload=None, species=None):
    # 校验文件后才加载大模型；模型和数据集由所有会话共享。
    image = read_upload(upload) if species is None else None
    backend, lock = load_backend()
    with lock:
        if species is not None:
            image, _ = backend.test_ds[backend.test_ds._bin_labels.index(species)]
        start = time.perf_counter()
        features = backend.encode_images([image])
        accepted, category, _ = backend.check_pet_image(image, query_features=features)
        if not accepted:
            return {"image": thumbnail(image), "error": "检测到输入可能不是猫或狗，请换一张宠物图片。"}
        results, linear, knn = backend.retrieve_with_breed(image, top_k=5, vote_k=20, query_features=features)
        elapsed = time.perf_counter() - start
        return {"image": thumbnail(image), "results": [(thumbnail(im), cap) for im, cap in results],
                "linear": linear, "knn": knn, "elapsed": elapsed, "category": category}


def prediction_panel(title, predictions):
    st.subheader(title)
    for rank, item in enumerate(predictions, 1):
        weight = float(item["weight"])
        st.write(f"**{rank}. {item['name']}** · {weight:.1%}")
        st.progress(min(1.0, max(0.0, weight)))


st.markdown("""<div style="background:linear-gradient(115deg,#102449,#2356a5);padding:28px 32px;border-radius:18px;color:white;margin-bottom:16px">
<div style="font-size:13px;letter-spacing:3px;color:#c5dbff">PETVISION · AI IMAGE RETRIEVAL</div>
<div style="font-size:32px;font-weight:750;margin:8px 0">宠物智能图像检索与品种识别</div>
<div style="font-size:15px;color:#dce9ff">CLIP 语义特征 · Weighted KNN · Linear Probe</div></div>""", unsafe_allow_html=True)
metrics = st.columns(4)
for col, label, value in zip(metrics, ["图库图像", "特征维度", "品种类别", "加权近邻"],
                             [f"{len(manifest['image_names']):,}", "512", str(len(manifest['classes'])), "20"]):
    col.metric(label, value)

st.subheader("01 / 上传查询图像")
st.caption("支持猫狗图像（JPG、PNG、WEBP），不超过 10 MB。首次查询需要下载模型和图库，可能等待较久。")
upload = st.file_uploader("选择图片", type=["jpg", "jpeg", "png", "webp"])
a, b, c = st.columns(3)
search = a.button("开始智能检索", type="primary", disabled=upload is None, use_container_width=True)
cat = b.button("试试猫咪示例", use_container_width=True)
dog = c.button("试试狗狗示例", use_container_width=True)
if search or cat or dog:
    st.session_state.pop("result", None)
    try:
        with st.spinner("正在准备模型及图库并执行检索，请稍候……"):
            st.session_state.result = run_query(upload=upload, species=0 if cat else 1 if dog else None)
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        traceback.print_exc()
        st.error("系统初始化或检索失败，请稍后重试；部署者可查看 Manage app 日志。")

result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader("02 / 本次查询")
    q, details = st.columns([1, 2])
    q.image(result["image"], caption="查询图像", use_container_width=True)
    if "error" in result:
        details.warning(result["error"])
    else:
        details.metric("模型检索与分类耗时", f"{result['elapsed']:.3f} s")
        details.caption("包含图像编码、猫狗检测、检索、分类与结果图片读取；不含首次初始化、上传和网页渲染。")
        st.subheader("03 / 品种识别")
        left, right = st.columns(2)
        with left:
            prediction_panel("Linear Probe · Top 3", result["linear"])
        with right:
            prediction_panel("Weighted KNN · Top 3", result["knn"])
        if result["linear"][0]["name"] == result["knn"][0]["name"]:
            st.success("两种方法的首选品种一致。")
        else:
            st.info("两种方法的首选品种不同，请结合检索图像判断。")
        st.caption("得分不是经过校准的真实概率；仅覆盖图库中的 37 个品种。")
        st.subheader("04 / Top-5 相似图像")
        for i, (col, (image, caption)) in enumerate(zip(st.columns(5), result["results"]), 1):
            with col:
                st.markdown(f"**Top {i}**")
                st.image(image, use_container_width=True)
                breed, score = caption.split(" | ", 1)
                st.caption(breed.replace("Breed: ", ""))
                st.write(score.replace("Similarity: ", "相似度："))
        st.caption("相似度为归一化 CLIP 特征的余弦相似度，不是品种识别概率。")
st.divider()
st.caption("南京大学 · 人工智能导论 · Build Track | Oxford-IIIT Pet Dataset / OpenAI CLIP")
