# PanicleDiff 精简代码与权重归档 / Minimal Code and Checkpoint Archive

[中文](#中文) | [English](#english)

## 中文

本归档包含实验代码、模型配置、指标计算程序和数据集划分。

### 方法示意图

论文图2展示PanicleDiff的整体流程：DINOv2–GMM特征聚类、SDCAA语义分配，以及SAM2提示与回退机制进行掩码精修。

[![PanicleDiff整体流程（论文图2）](assets/readme/panicle_diff_framework.png)](assets/readme/panicle_diff_framework.png)

### 伪标签生成结果

每个数据集展示2组测试集样例，原图与[09中的归档mask](09_Pseudo_Labels/)逐一对应；白色表示稻穗，黑色表示背景。UAVP和RiceP示例来自表三归档，CVRP示例来自表六归档。

| 数据集 | 原图 1 | 伪标签 1 | 原图 2 | 伪标签 2 |
|---|---|---|---|---|
| UAVP | <a href="assets/readme/examples/uavp_test_10_11_patch_1280_768.jpg"><img src="assets/readme/examples/uavp_test_10_11_patch_1280_768.jpg" alt="UAVP 原图 10_11_patch_1280_768.jpg" width="170"></a> | <a href="09_Pseudo_Labels/UAVP_test/10_11_patch_1280_768.png"><img src="09_Pseudo_Labels/UAVP_test/10_11_patch_1280_768.png" alt="UAVP 伪标签 10_11_patch_1280_768.jpg" width="170"></a> | <a href="assets/readme/examples/uavp_test_10_03_patch_1792_1536.jpg"><img src="assets/readme/examples/uavp_test_10_03_patch_1792_1536.jpg" alt="UAVP 原图 10_03_patch_1792_1536.jpg" width="170"></a> | <a href="09_Pseudo_Labels/UAVP_test/10_03_patch_1792_1536.png"><img src="09_Pseudo_Labels/UAVP_test/10_03_patch_1792_1536.png" alt="UAVP 伪标签 10_03_patch_1792_1536.jpg" width="170"></a> |
| RiceP | <a href="assets/readme/examples/ricep_test_JL_IMG_3990_subset_overlap_1_0.jpg"><img src="assets/readme/examples/ricep_test_JL_IMG_3990_subset_overlap_1_0.jpg" alt="RiceP 原图 JL_IMG_3990_subset_overlap_1_0.jpg" width="170"></a> | <a href="09_Pseudo_Labels/RiceP_test/JL_IMG_3990_subset_overlap_1_0.png"><img src="09_Pseudo_Labels/RiceP_test/JL_IMG_3990_subset_overlap_1_0.png" alt="RiceP 伪标签 JL_IMG_3990_subset_overlap_1_0.jpg" width="170"></a> | <a href="assets/readme/examples/ricep_test_2014_0810_080027_subset_overlap_1_1.jpg"><img src="assets/readme/examples/ricep_test_2014_0810_080027_subset_overlap_1_1.jpg" alt="RiceP 原图 2014_0810_080027_subset_overlap_1_1.jpg" width="170"></a> | <a href="09_Pseudo_Labels/RiceP_test/2014_0810_080027_subset_overlap_1_1.png"><img src="09_Pseudo_Labels/RiceP_test/2014_0810_080027_subset_overlap_1_1.png" alt="RiceP 伪标签 2014_0810_080027_subset_overlap_1_1.jpg" width="170"></a> |
| CVRP | <a href="assets/readme/examples/cvrp_test_T67_21.jpg"><img src="assets/readme/examples/cvrp_test_T67_21.jpg" alt="CVRP 原图 T67_21.jpg" width="170"></a> | <a href="09_Pseudo_Labels/CVRP_test/T67_21.png"><img src="09_Pseudo_Labels/CVRP_test/T67_21.png" alt="CVRP 伪标签 T67_21.jpg" width="170"></a> | <a href="assets/readme/examples/cvrp_test_01252.jpg"><img src="assets/readme/examples/cvrp_test_01252.jpg" alt="CVRP 原图 01252.jpg" width="170"></a> | <a href="09_Pseudo_Labels/CVRP_test/01252.png"><img src="09_Pseudo_Labels/CVRP_test/01252.png" alt="CVRP 伪标签 01252.jpg" width="170"></a> |

点击图片可查看原始文件。

### 仓库目录

| 项目 | 位置 | 内容 |
|---|---|---|
| 1. 数据集划分 | [01_Dataset](01_Dataset/) | UAVP、RiceP、CVRP 的训练、验证及测试图片名称TXT |
| 2. 表一、表二、表三其他方法 | [02_Baselines](02_Baselines/) | 按论文行分别建子文件夹；方法/模型/训练/测试/指标代码及必要配置 |
| 3. 我们的方法 | [03_PanicleDiff](03_PanicleDiff/) | PanicleDiff 完整代码、模型依赖源码和指标代码 |
| 4. 依赖清单 | [04_Dependencies](04_Dependencies/) | 按实验环境分组的安装清单 |
| 5. README | 本文件 | 目录结构、权重下载与来源 |
| 6. SegFormer 伪标签训练和测试 | [06_SegFormer_Pseudo](06_SegFormer_Pseudo/) | 统一 UAVP/RiceP 配置入口、模型源码、训练/测试/指标 |
| 7. 表六 SegFormer | [07_Table6_SegFormer](07_Table6_SegFormer/) | 4组模型权重、训练/推理/评估代码、训练与测试图片名称TXT |
| 8. 逐图指标计算 | [08_Metrics](08_Metrics/) | 逐图IoU、F1、Precision、Recall及算术平均函数 |
| 9. 伪标签掩码 | [09_Pseudo_Labels](09_Pseudo_Labels/) | UAVP、RiceP、CVRP训练集与测试集的6组mask，共4,476张 |

### 公开预训练权重

下列公开大权重不打包。下载后按位置放置；相同初始化可由使用者在本机共享。SD1.5 的三个权重必须与已附带的配置/分词器一起使用，来源固定为公开镜像 `stable-diffusion-v1-5/stable-diffusion-v1-5` 的 revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`；这里明确是公开镜像，不称作 Runway 官方发布。

| 公开模型下载 | 放置位置或加载方式 | SHA-256 |
|---|---|---|
| [resnet18 ImageNet-1K V1](https://download.pytorch.org/models/resnet18-f37072fd.pth) | `相关表三行 experiment/initial/resnet18-f37072fd.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| [DeiT Tiny patch16 224](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth) | `相关表三行 experiment/initial/deit_tiny_patch16_224-a1311bcf.pth` | `a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97` |
| [resnet50 ImageNet-1K V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) | `相关表三行 experiment/initial/resnet50-0676ba61.pth` | `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` |
| [Stable Diffusion 1.5 text_encoder](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/text_encoder/model.safetensors) | `03_PanicleDiff/models/sd15/text_encoder/model.safetensors` | `d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334` |
| [Stable Diffusion 1.5 unet](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/unet/diffusion_pytorch_model.safetensors) | `03_PanicleDiff/models/sd15/unet/diffusion_pytorch_model.safetensors` | `19da7aaa4b880e59d56843f1fcb4dd9b599c28a1d9d9af7c1143057c8ffae9f1` |
| [Stable Diffusion 1.5 vae](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/vae/diffusion_pytorch_model.safetensors) | `03_PanicleDiff/models/sd15/vae/diffusion_pytorch_model.safetensors` | `a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c` |
| [DINOv2 ViT-S/14（无 registers）](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | `Torch Hub 缓存；公开 DINOv2 ViT-S/14，无 registers` | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| [SAM 2.1 Hiera Tiny](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | `03_PanicleDiff/models/sam2.1_hiera_tiny.pt` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |

其他公开依赖：

| 方法 | 下载/项目 | 使用说明 |
|---|---|---|
| 表一 ResNet50 特征 | [ResNet50 V2](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) | 表一使用 V2，不要误用上表 V1 |
| STEGO | [cocostuff27_vit_base_5.ckpt](https://marhamilresearch4.blob.core.windows.net/stego-public/saved_models/cocostuff27_vit_base_5.ckpt) | 放置到该行 `code/official_baselines/`，并设置运行脚本路径 |
| TokenCut | [DINO ViT-S/16](https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth) | 原 DINO v1；该行 `code/models/tokencut/`，按脚本设置文件路径 |
| U2Seg | [作者公开权重目录](https://drive.google.com/drive/folders/186GBbIhEW7W0eidGOGRTmTyM_HedSOQh) | 选择 `cocotrain_800_0089999.pth`，放到该行 `code/official_baselines/` |
| SegFormer 训练初始化 | [SMP MiT-B0 ImageNet](https://huggingface.co/smp-hub/mit_b0.imagenet/tree/9ce53d104d92d75aabb00aae70677aaab67e7c84) | SMP 训练时自动下载公开初始化；不等同于任务训练权重 |
| PanicleDiff 历史 CLIP 分支 | [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | 仅 `ricep-archive` 分支使用，默认 SDCAA 不依赖此模型 |

SAM2 checkpoint 必须搭配 `configs/sam2.1/sam2.1_hiera_t.yaml`。数据集划分TXT见[01_Dataset](01_Dataset/)。

## English

This archive contains experiment code, model configurations, metric calculation scripts, and dataset splits.

### Method overview

Figure 2 from the manuscript presents the PanicleDiff pipeline: DINOv2–GMM feature clustering, SDCAA semantic assignment, and mask refinement using SAM2 prompts and fallback mechanisms.

[![PanicleDiff pipeline (manuscript Figure 2)](assets/readme/panicle_diff_framework.png)](assets/readme/panicle_diff_framework.png)

### Pseudo-label generation examples

Two test-set examples are shown for each dataset. Each input image is paired with its [archived mask in 09](09_Pseudo_Labels/); white denotes panicles and black denotes background. UAVP and RiceP examples come from the Table 3 archive, while CVRP examples come from the Table 6 archive.

| Dataset | Image 1 | Pseudo-label 1 | Image 2 | Pseudo-label 2 |
|---|---|---|---|---|
| UAVP | <a href="assets/readme/examples/uavp_test_10_11_patch_1280_768.jpg"><img src="assets/readme/examples/uavp_test_10_11_patch_1280_768.jpg" alt="UAVP input image 10_11_patch_1280_768.jpg" width="170"></a> | <a href="09_Pseudo_Labels/UAVP_test/10_11_patch_1280_768.png"><img src="09_Pseudo_Labels/UAVP_test/10_11_patch_1280_768.png" alt="UAVP pseudo-label 10_11_patch_1280_768.jpg" width="170"></a> | <a href="assets/readme/examples/uavp_test_10_03_patch_1792_1536.jpg"><img src="assets/readme/examples/uavp_test_10_03_patch_1792_1536.jpg" alt="UAVP input image 10_03_patch_1792_1536.jpg" width="170"></a> | <a href="09_Pseudo_Labels/UAVP_test/10_03_patch_1792_1536.png"><img src="09_Pseudo_Labels/UAVP_test/10_03_patch_1792_1536.png" alt="UAVP pseudo-label 10_03_patch_1792_1536.jpg" width="170"></a> |
| RiceP | <a href="assets/readme/examples/ricep_test_JL_IMG_3990_subset_overlap_1_0.jpg"><img src="assets/readme/examples/ricep_test_JL_IMG_3990_subset_overlap_1_0.jpg" alt="RiceP input image JL_IMG_3990_subset_overlap_1_0.jpg" width="170"></a> | <a href="09_Pseudo_Labels/RiceP_test/JL_IMG_3990_subset_overlap_1_0.png"><img src="09_Pseudo_Labels/RiceP_test/JL_IMG_3990_subset_overlap_1_0.png" alt="RiceP pseudo-label JL_IMG_3990_subset_overlap_1_0.jpg" width="170"></a> | <a href="assets/readme/examples/ricep_test_2014_0810_080027_subset_overlap_1_1.jpg"><img src="assets/readme/examples/ricep_test_2014_0810_080027_subset_overlap_1_1.jpg" alt="RiceP input image 2014_0810_080027_subset_overlap_1_1.jpg" width="170"></a> | <a href="09_Pseudo_Labels/RiceP_test/2014_0810_080027_subset_overlap_1_1.png"><img src="09_Pseudo_Labels/RiceP_test/2014_0810_080027_subset_overlap_1_1.png" alt="RiceP pseudo-label 2014_0810_080027_subset_overlap_1_1.jpg" width="170"></a> |
| CVRP | <a href="assets/readme/examples/cvrp_test_T67_21.jpg"><img src="assets/readme/examples/cvrp_test_T67_21.jpg" alt="CVRP input image T67_21.jpg" width="170"></a> | <a href="09_Pseudo_Labels/CVRP_test/T67_21.png"><img src="09_Pseudo_Labels/CVRP_test/T67_21.png" alt="CVRP pseudo-label T67_21.jpg" width="170"></a> | <a href="assets/readme/examples/cvrp_test_01252.jpg"><img src="assets/readme/examples/cvrp_test_01252.jpg" alt="CVRP input image 01252.jpg" width="170"></a> | <a href="09_Pseudo_Labels/CVRP_test/01252.png"><img src="09_Pseudo_Labels/CVRP_test/01252.png" alt="CVRP pseudo-label 01252.jpg" width="170"></a> |

Click an image to view the original file.

### Repository contents

| Item | Location | Contents |
|---|---|---|
| 1. Dataset splits | [01_Dataset](01_Dataset/) | TXT files listing training, validation, and test image names for UAVP, RiceP, and CVRP |
| 2. Baselines in Tables 1, 2, and 3 | [02_Baselines](02_Baselines/) | One subfolder per manuscript row, containing method, model, training, testing, and metric code with the required configurations |
| 3. Our method | [03_PanicleDiff](03_PanicleDiff/) | Complete PanicleDiff code, source code for model dependencies, and metric calculation scripts |
| 4. Dependencies | [04_Dependencies](04_Dependencies/) | Installation requirements grouped by experiment environment |
| 5. README | This file | Repository structure, checkpoint downloads, and sources |
| 6. SegFormer pseudo-label training and testing | [06_SegFormer_Pseudo](06_SegFormer_Pseudo/) | Unified configuration entry points for UAVP/RiceP, model source code, training, testing, and metrics |
| 7. Table 6 SegFormer | [07_Table6_SegFormer](07_Table6_SegFormer/) | Four sets of model checkpoints, training/inference/evaluation code, and TXT files listing training and test image names |
| 8. Per-image metrics | [08_Metrics](08_Metrics/) | Per-image IoU, F1, precision, recall, and arithmetic-mean functions |
| 9. Pseudo-label masks | [09_Pseudo_Labels](09_Pseudo_Labels/) | Six training/test mask folders for UAVP, RiceP, and CVRP, containing 4,476 masks |

### Public pretrained checkpoints

The large public checkpoints listed below are not bundled. Download them and place them at the indicated locations; identical initialization weights can be shared locally. The three SD1.5 checkpoints must be used with the included configurations and tokenizer. Their source is pinned to revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` of the public mirror `stable-diffusion-v1-5/stable-diffusion-v1-5`. This is a public mirror and is not presented as an official Runway release.

| Public model download | Destination or loading method | SHA-256 |
|---|---|---|
| [resnet18 ImageNet-1K V1](https://download.pytorch.org/models/resnet18-f37072fd.pth) | `corresponding Table 3 row: experiment/initial/resnet18-f37072fd.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| [DeiT Tiny patch16 224](https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth) | `corresponding Table 3 row: experiment/initial/deit_tiny_patch16_224-a1311bcf.pth` | `a1311bcf4f24e3c95adaa75535db67bc4412d95535b98f7c1dfd1164dda41c97` |
| [resnet50 ImageNet-1K V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) | `corresponding Table 3 row: experiment/initial/resnet50-0676ba61.pth` | `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` |
| [Stable Diffusion 1.5 text_encoder](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/text_encoder/model.safetensors) | `03_PanicleDiff/models/sd15/text_encoder/model.safetensors` | `d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334` |
| [Stable Diffusion 1.5 unet](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/unet/diffusion_pytorch_model.safetensors) | `03_PanicleDiff/models/sd15/unet/diffusion_pytorch_model.safetensors` | `19da7aaa4b880e59d56843f1fcb4dd9b599c28a1d9d9af7c1143057c8ffae9f1` |
| [Stable Diffusion 1.5 vae](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/vae/diffusion_pytorch_model.safetensors) | `03_PanicleDiff/models/sd15/vae/diffusion_pytorch_model.safetensors` | `a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c` |
| [DINOv2 ViT-S/14 (without registers)](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | `Torch Hub cache; public DINOv2 ViT-S/14 without registers` | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| [SAM 2.1 Hiera Tiny](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | `03_PanicleDiff/models/sam2.1_hiera_tiny.pt` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |

Other public dependencies:

| Method | Download/project | Usage |
|---|---|---|
| Table 1 ResNet50 features | [ResNet50 V2](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) | Table 1 uses V2; the V1 checkpoint in the table above is not used for this experiment |
| STEGO | [cocostuff27_vit_base_5.ckpt](https://marhamilresearch4.blob.core.windows.net/stego-public/saved_models/cocostuff27_vit_base_5.ckpt) | Place it in the corresponding row's `code/official_baselines/` directory and configure its path in the runner |
| TokenCut | [DINO ViT-S/16](https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth) | Original DINO v1; use the corresponding row's `code/models/tokencut/` directory and configure the file path in the script |
| U2Seg | [Authors' public checkpoint directory](https://drive.google.com/drive/folders/186GBbIhEW7W0eidGOGRTmTyM_HedSOQh) | Select `cocotrain_800_0089999.pth` and place it in the corresponding row's `code/official_baselines/` directory |
| SegFormer training initialization | [SMP MiT-B0 ImageNet](https://huggingface.co/smp-hub/mit_b0.imagenet/tree/9ce53d104d92d75aabb00aae70677aaab67e7c84) | SMP automatically downloads the public initialization weights during training; these are distinct from task-trained checkpoints |
| Historical PanicleDiff CLIP branch | [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | Used only by the `ricep-archive` branch; the default SDCAA configuration does not depend on this model |

The SAM2 checkpoint must be paired with `configs/sam2.1/sam2.1_hiera_t.yaml`. Dataset split TXT files are available in [01_Dataset](01_Dataset/).
