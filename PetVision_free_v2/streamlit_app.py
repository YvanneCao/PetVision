"""PetVision: polished Streamlit demo for CLIP retrieval and pet-breed recognition."""
import io
import json
import time
import traceback
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="PetVision · 宠物智能图像检索",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
CAT_SAMPLE_PATH = ROOT / "assets" / "cat_example.jpg"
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


def thumbnail(image, size=(720, 720)):
    out = image.copy().convert("RGB")
    out.thumbnail(size)
    return out


def get_dog_sample(dataset):
    """Pick a deterministic Beagle image from the test split; no custom labels needed."""
    class_name = next(
        (name for name in dataset.classes if str(name).casefold() == "beagle"),
        None,
    )
    if class_name is None:
        raise ValueError("当前测试集中没有找到 Beagle 示例，请改用上传图片。")
    target_label = int(dataset.class_to_idx[class_name])
    for index, label in enumerate(dataset._labels):
        if int(label) == target_label:
            image, _ = dataset[index]
            return image.convert("RGB")
    raise ValueError("暂时无法找到狗狗示例图片，请改用上传图片。")


def run_query(upload=None, sample_kind=None):
    # Validate uploads before initializing the model, avoiding unnecessary downloads.
    if sample_kind == "cat":
        if not CAT_SAMPLE_PATH.exists():
            raise ValueError("猫咪示例图片缺失，请检查 assets/cat_example.jpg。")
        with Image.open(CAT_SAMPLE_PATH) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        source_label = "示例图片 · Abyssinian"
    elif sample_kind == "dog":
        image = None
        source_label = "示例图片 · Beagle"
    elif upload is not None:
        image = read_upload(upload)
        source_label = "用户上传图片"
    else:
        image = None
        source_label = ""

    backend, lock = load_backend()
    with lock:
        if sample_kind == "dog":
            image = get_dog_sample(backend.test_ds)
            source_label = "示例图片 · Beagle"
        if image is None:
            raise ValueError("请先上传图片，或选择一张示例图片。")

        start = time.perf_counter()
        features = backend.encode_images([image])
        accepted, category, _ = backend.check_pet_image(
            image, query_features=features
        )
        if not accepted:
            elapsed = time.perf_counter() - start
            return {
                "image": thumbnail(image),
                "error": "检测到输入可能不是猫或狗。请更换宠物图片后重试。",
                "category": category,
                "elapsed": elapsed,
                "source": source_label,
            }

        results, linear, knn = backend.retrieve_with_breed(
            image,
            top_k=5,
            vote_k=20,
            query_features=features,
        )
        elapsed = time.perf_counter() - start
        return {
            "image": thumbnail(image),
            "results": [(thumbnail(im), cap) for im, cap in results],
            "linear": linear,
            "knn": knn,
            "elapsed": elapsed,
            "category": category,
            "source": source_label,
        }


def prediction_panel(title, subtitle, predictions):
    st.markdown(f"**{title}**")
    st.caption(subtitle)
    for rank, item in enumerate(predictions, 1):
        score = float(item["weight"])
        st.markdown(
            f"<div class='prediction-line'><span>{rank}. {item['name']}</span>"
            f"<strong>{score:.1%}</strong></div>",
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, max(0.0, score)))


st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}
    [data-testid="stAppViewContainer"] {background: #f4f7fb;}
    .block-container {max-width: 1240px; padding-top: 1.6rem; padding-bottom: 2.5rem;}
    .hero {background: linear-gradient(118deg,#101f3d 0%,#1d3e70 55%,#315f9e 100%);
            border-radius: 24px; padding: 34px 38px; color: white; margin-bottom: 22px;
            box-shadow: 0 14px 34px rgba(20,43,80,.14);}
    .hero-kicker {font-size: 11px; letter-spacing: 3px; color: #bcd4f5; font-weight: 700;}
    .hero-title {font-size: clamp(27px,3.2vw,39px); font-weight: 800; margin: 9px 0 7px; line-height: 1.25;}
    .hero-sub {font-size: 15px; color: #d6e5f8; margin-bottom: 17px;}
    .tag {display:inline-block; border:1px solid rgba(220,235,255,.35); color:#e4efff;
          padding:5px 11px; border-radius:999px; font-size:12px; margin-right:7px;}
    [data-testid="stMetric"] {background:white; border:1px solid #e4eaf3; border-radius:16px;
          padding:15px 17px; box-shadow:0 4px 15px rgba(24,48,82,.035);}
    [data-testid="stMetricLabel"] {color:#68788f; font-size:13px;}
    [data-testid="stMetricValue"] {color:#1c3760; font-weight:750;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-color:#e4eaf3; border-radius:18px;}
    [data-testid="stFileUploaderDropzone"] {background:#f8fbff; border:1.5px dashed #b6c8e1; border-radius:15px;}
    .section-kicker {color:#53729c; letter-spacing:1.5px; font-size:11px; font-weight:800; margin-bottom:4px;}
    .section-title {color:#1a3154; font-size:21px; font-weight:800; margin-bottom:4px;}
    .muted {color:#718096; font-size:13px; line-height:1.65;}
    .prediction-line {display:flex; justify-content:space-between; gap:10px; margin:11px 0 5px;
          color:#263b5a; font-size:14px;}
    .rank-chip {display:inline-block; background:#edf3fc; color:#315b91; border-radius:7px;
          padding:4px 8px; font-size:11px; font-weight:800; letter-spacing:.5px; margin-bottom:8px;}
    .result-breed {font-size:13px; font-weight:700; color:#233b5d; margin-top:6px;}
    .result-score {font-size:12px; color:#718096; margin-top:2px;}
    .footer-note {text-align:center; color:#8a98aa; font-size:12px; padding-top:10px;}
    div.stButton > button {border-radius:11px; min-height:43px; font-weight:650; border:1px solid #d9e3f0;}
    div.stButton > button[kind="primary"] {background:linear-gradient(100deg,#244f8b,#356eb1); border:0;}
    div.stButton > button:hover {border-color:#6c91c1; color:#214b80;}
    .stProgress > div > div > div > div {border-radius:999px;}
    @media(max-width: 700px) {
      .block-container {padding-left:1rem; padding-right:1rem;}
      .hero {padding:25px 22px; border-radius:18px;}
    }
    </style>
    <div class="hero">
      <div class="hero-kicker">PETVISION · VISUAL INTELLIGENCE</div>
      <div class="hero-title">让每一张宠物照片，都能被理解。</div>
      <div class="hero-sub">宠物智能图像检索与品种识别系统 · Semantic Image Retrieval & Breed Recognition</div>
      <span class="tag">CLIP ViT-B/32</span>
      <span class="tag">Weighted KNN</span>
      <span class="tag">Linear Probe</span>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(4)
metric_values = [
    ("图库图像", f"{len(manifest['image_names']):,}", "Oxford-IIIT Pet"),
    ("特征维度", "512", "CLIP embedding"),
    ("品种类别", str(len(manifest["classes"])), "猫狗细粒度类别"),
    ("加权近邻", "Top-20", "Similarity-weighted KNN"),
]
for col, (label, value, help_text) in zip(metric_cols, metric_values):
    col.metric(label, value, help=help_text)

st.write("")
with st.container(border=True):
    st.markdown("<div class='section-kicker'>01 / INPUT</div><div class='section-title'>上传一张宠物图片</div>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>支持 JPG、PNG、WEBP；单张图片不超过 10 MB。系统会先判断输入是否属于猫狗，再执行相似图像检索与品种识别。</div>", unsafe_allow_html=True)
    upload = st.file_uploader("选择或拖入图片", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if upload is not None:
        st.caption(f"已选择：{upload.name} · {upload.size / 1024:.1f} KB")

    st.markdown("**或者，使用内置示例快速体验**")
    sample_cat_col, sample_dog_col = st.columns(2)
    with sample_cat_col:
        cat_img_col, cat_text_col = st.columns([0.72, 1.65])
        with cat_img_col:
            st.image(str(CAT_SAMPLE_PATH), use_container_width=True)
        with cat_text_col:
            st.markdown("**猫咪示例 · Abyssinian**")
            st.caption("精选测试集样例，适合展示相似品种检索。")
            cat = st.button("使用猫咪示例", key="sample_cat", use_container_width=True)
    with sample_dog_col:
        dog_icon_col, dog_text_col = st.columns([0.72, 1.65])
        with dog_icon_col:
            st.markdown("<div style='height:92px;display:flex;align-items:center;justify-content:center;background:#f2f6fc;border-radius:12px;font-size:48px'>🐶</div>", unsafe_allow_html=True)
        with dog_text_col:
            st.markdown("**狗狗示例 · Beagle**")
            st.caption("从测试集中选取固定品种图片，保证示例可复现。")
            dog = st.button("使用狗狗示例", key="sample_dog", use_container_width=True)

    upload_col, spacer_col = st.columns([1.25, 2.75])
    with upload_col:
        search = st.button("开始智能分析  →", type="primary", disabled=upload is None, use_container_width=True)
    with spacer_col:
        st.caption("首次访问需要加载模型与数据集，初始化时间可能较长；后续查询会更快。")

if search or cat or dog:
    st.session_state.pop("result", None)
    try:
        with st.spinner("正在提取图像特征、检查输入类别并分析相似图片……"):
            if cat:
                st.session_state.result = run_query(sample_kind="cat")
            elif dog:
                st.session_state.result = run_query(sample_kind="dog")
            else:
                st.session_state.result = run_query(upload=upload)
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        traceback.print_exc()
        st.error("系统初始化或检索失败，请稍后重试。部署者可在 Streamlit Cloud 的 Manage app 日志中查看详细信息。")

result = st.session_state.get("result")
if result:
    st.write("")
    with st.container(border=True):
        st.markdown("<div class='section-kicker'>02 / QUERY OVERVIEW</div><div class='section-title'>本次分析</div>", unsafe_allow_html=True)
        image_col, info_col = st.columns([0.9, 2.1])
        with image_col:
            st.image(result["image"], caption=result.get("source", "查询图片"), use_container_width=True)
        with info_col:
            if "error" in result:
                st.warning(result["error"])
                st.caption(f"输入类别候选：{result.get('category', 'unknown')} · 本次处理耗时：{result.get('elapsed', 0):.3f} s")
            else:
                m1, m2 = st.columns(2)
                m1.metric("综合处理耗时", f"{result['elapsed'] * 1000:.1f} ms")
                m2.metric("输入类别检测", str(result["category"]).upper())
                st.success("输入通过猫狗筛查，已完成相似图像检索与品种识别。")
                st.markdown("<div class='muted'>耗时包含图像编码、输入筛查、相似度计算与品种预测；不包含首次模型初始化、文件上传和网页渲染。</div>", unsafe_allow_html=True)

    if "error" not in result:
        st.write("")
        with st.container(border=True):
            st.markdown("<div class='section-kicker'>03 / BREED RECOGNITION</div><div class='section-title'>品种识别结果</div>", unsafe_allow_html=True)
            st.markdown("<div class='muted'>两种方法从不同角度分析图像：Linear Probe 学习全局分类边界；Weighted KNN 根据相似近邻进行加权投票。</div>", unsafe_allow_html=True)
            left, right = st.columns(2)
            with left:
                prediction_panel("Linear Probe · Top 3", "基于冻结 CLIP 特征的线性分类器", result["linear"])
            with right:
                prediction_panel("Weighted KNN · Top 3", "基于 Top-20 相似图片的加权投票", result["knn"])
            if result["linear"] and result["knn"] and result["linear"][0]["name"] == result["knn"][0]["name"]:
                st.success(f"两种方法的首选品种一致：{result['linear'][0]['name']}。")
            else:
                st.info("两种方法的首选品种不同。建议结合下方相似图片与输入图像进行判断。")
            st.caption("图中得分用于比较同一方法内的候选排序，不是经过校准的真实概率；模型仅覆盖数据集中的37个品种。")

        st.write("")
        with st.container(border=True):
            st.markdown("<div class='section-kicker'>04 / VISUAL RETRIEVAL</div><div class='section-title'>Top-5 相似图像</div>", unsafe_allow_html=True)
            st.markdown("<div class='muted'>按 CLIP 图像特征的余弦相似度从高到低排列。相似度反映视觉语义接近程度，不等同于品种分类概率。</div>", unsafe_allow_html=True)
            cols = st.columns(5)
            for rank, (col, (image, caption)) in enumerate(zip(cols, result["results"]), 1):
                breed, score = caption.split(" | ", 1)
                breed = breed.replace("Breed: ", "")
                score = score.replace("Similarity: ", "")
                with col:
                    st.markdown(f"<div class='rank-chip'>TOP {rank:02d}</div>", unsafe_allow_html=True)
                    st.image(image, use_container_width=True)
                    st.markdown(f"<div class='result-breed'>{breed}</div><div class='result-score'>余弦相似度 · {float(score):.3f}</div>", unsafe_allow_html=True)

with st.expander("如何理解结果？ / 使用边界"):
    st.markdown(
        "- **相似度**：查询图像与图库图像的 CLIP 特征余弦相似度，不是品种概率。\n"
        "- **品种得分**：Linear Probe 与 Weighted KNN 各自的候选得分，未经过概率校准。\n"
        "- **类别范围**：当前分类器仅覆盖 Oxford-IIIT Pet 的37种猫狗品种。\n"
        "- **异常筛查**：通过 CLIP 图文相似度对明显非猫狗输入进行提示，不能保证识别所有未知类别。\n"
        "- **使用建议**：结果仅用于课程项目演示与图像检索探索，不应替代专业宠物品种鉴定。"
    )

st.markdown(
    "<div class='footer-note'>PETVISION · 南京大学人工智能导论 Build Track · Oxford-IIIT Pet Dataset · CLIP ViT-B/32</div>",
    unsafe_allow_html=True,
)
