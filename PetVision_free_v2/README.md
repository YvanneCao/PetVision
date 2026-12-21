# PetVision — 精修版免费云端部署包

本版本保留原有 CLIP ViT-B/32、3680 张图库、37 个品种、Top-5 余弦相似度检索、Top-20 Weighted KNN、Linear Probe 与猫狗异常输入筛查。主要更新为：

- 重做 Streamlit 页面布局，加入产品头图、指标卡片、上传区、双方法预测面板和 Top-5 结果卡片。
- 更换猫咪示例为 Notebook 中的 Abyssinian 成功检索案例图片；该案例原始 Top-5 结果全部属于正确品种。
- 修复示例选择逻辑：不再引用不存在的 `_bin_labels`；猫咪示例读取固定图片，狗狗示例从测试集按 Beagle 品种标签稳定选取。
- 将 Pillow 约束调整为 `Pillow>=9.2,<13`，避免与 Streamlit 1.66.0 的依赖范围冲突。

## 部署 / 更新

1. 解压本 ZIP。将其中所有文件和 `assets` 文件夹上传到 GitHub 仓库根目录，覆盖同名 `streamlit_app.py`、`requirements.txt`、`README.md`，并新增 `assets/cat_example.jpg`。原有 `retrieval.py`、`gallery_manifest.json`、`gallery_embeddings.npy`、`gallery_labels.npy`、`breed_classifier.joblib` 保持在仓库根目录。
2. Streamlit Community Cloud 会在 GitHub 提交后自动重新部署。
3. 在 App 的 Advanced settings 中选择 Python 3.13（与本项目固定的 scikit-learn 1.6.1 更兼容），然后重启/重新部署。
4. 部署后分别测试猫咪示例、狗狗示例、上传一张猫狗图片，以及上传一张汽车图片检查异常输入提示。

## 注意

- 首次运行仍需从模型与数据集源下载 CLIP 权重和 Oxford-IIIT Pet 数据集，因此首次初始化需要网络。
- 免费 Community Cloud 可能休眠；唤醒后首次加载可能较慢。
- 分类得分不是经过校准的真实概率；异常输入筛查也不能保证覆盖所有非猫狗图像。
- 本项目为课程演示，不应替代专业宠物品种鉴定。
