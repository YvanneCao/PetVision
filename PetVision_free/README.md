# PetVision — 免费云端部署版

原项目的 CLIP ViT-B/32、3680 张图库、37 品种、Top-5 余弦检索、Top-20 Weighted KNN（温度 0.05）、Linear Probe、猫狗零样本检测均保留。网页由 Flask 改为 Streamlit。查询只编码一次，固定文本向量计算后释放文本编码器以节省内存。无需本地 Python、Docker 或重新训练。

## 部署

1. 登录 https://github.com/new 创建自己的 `PetVision` 仓库，选择 Public（确认愿意公开代码、特征与分类器）。建议勾选 Add a README file 以初始化 main 分支。
2. 解压本 ZIP，把其中全部 8 个文件拖入 GitHub 仓库的 Add file → Upload files 页面，点击 Commit changes。文件直接放在根目录，不上传 ZIP，不额外套文件夹。若初始化时生成 README，可用本 README 覆盖。
3. 登录 https://share.streamlit.io/ （Continue with GitHub），授权访问该仓库，Create app → Yup, I have an app。
4. Repository 选自己的 `用户名/PetVision`，Branch `main`，Main file path `streamlit_app.py`。App URL 可自选未被占用的名称。Advanced settings 选择 Python 3.13，Save → Deploy。
5. 部署完成后打开网页，点击猫咪/狗狗示例。第一次查询会下载 CLIP 模型与 Oxford-IIIT Pet 数据集，可能需要较长时间。随后测试自己上传的宠物图与非宠物图。若失败，打开 Manage app 查看第一处错误。

## 注意

免费 Community Cloud 有资源上限，长时间无人访问会休眠；访问者可唤醒。云端首次下载、安装及内存占用仍需实际验证。保留原 Colab/Flask 版本作为路演备用。本包没有包含原始图片或 CLIP 权重，运行时从原始来源下载。原始模型与分类器资产未修改，分类得分不是校准概率。公开前确认课程与数据集、模型的使用和展示权限。仅加载自己可信的 joblib 文件。

- https://www.robots.ox.ac.uk/~vgg/data/pets/
- https://huggingface.co/openai/clip-vit-base-patch32
