# BiDA: Bidirectional Adaptation for CLIP-Based Class-Incremental Learning

<div align="center">
  <div>
    <a href="https://www.lamda.nju.edu.cn/yich/">Chang-Heng Yi</a>&emsp;
    <a href="https://www.lamda.nju.edu.cn/zhoudw/">Da-Wei Zhou</a>
  </div>
  <div>School of Artificial Intelligence, Nanjing University</div>
  <div>National Key Laboratory for Novel Software Technology, Nanjing University</div>
</div>

<p align="center">
  <a href="https://www.lamda.nju.edu.cn/zhoudw/publication.html#conference-paper"><img src="https://img.shields.io/badge/Venue-AAAI%202027-red" alt="AAAI 2027"></a>
  &nbsp;
  <a href="https://github.com/LAMDA-CL/C3Box"><img src="https://img.shields.io/badge/Codebase-C3BOX-blue" alt="C3BOX"></a>
</p>

This repository provides the official PyTorch implementation of [Bidirectional Adaptation for CLIP-Based Class-Incremental Learning](https://www.lamda.nju.edu.cn/zhoudw/publication.html#conference-paper) (AAAI 2027). If you use BiDA in your research, please cite our paper.

```bibtex
@inproceedings{yi2027bida,
  title     = {Bidirectional Adaptation for {CLIP}-Based Class-Incremental Learning},
  author    = {Yi, Chang-Heng and Zhou, Da-Wei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Introduction

Class-incremental learning (CIL) requires a model to recognize emerging classes without forgetting previously learned ones.
Vision-language models such as CLIP provide a promising foundation for CIL because large-scale pretraining yields transferable visual and semantic representations.
To enhance the continual learning ability of CLIP, existing methods often adapt only one modality or optimize the two modalities independently. However, we find that textual features are relatively compact, whereas visual features exhibit greater variation. Ignoring this distributional discrepancy can result in insufficiently coordinated adaptation, leading to cross-modal mismatch and aggravating forgetting during incremental learning.
We therefore propose Bida, adapting the two branches in different yet coordinated ways. By enriching the textual input with visual information, we obtain more reliable textual representations. We further utilize the refined textual representations to adjust the visual feature distribution. Since continual updates may disrupt the established cross-modal interactions, we employ gradient projection to preserve the responses of the shared cross-modal mappings on retained historical subspaces. Extensive experiments across nine CIL benchmarks demonstrate that Bida achieves state-of-the-art performance.

## Requirements

**Environment.** BiDA runs on a single NVIDIA GPU. To set up the reference environment on Linux, run the following commands from the repository root.

```bash
conda create -n bida python=3.10 -y
conda activate bida
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

This installs the [CUDA 12.4 builds of PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/#v251), OpenCLIP 3.1.0 and the remaining [dependencies](requirements.txt).

**Pre-trained weights.** [OpenCLIP](https://github.com/mlfoundations/open_clip) loads the `laion400m_e32` weights for ViT-B/16 on the first run. To use a local checkpoint, set `BIDA_CLIP_PATH` to the file path.

**Datasets.** BiDA supports nine benchmarks. Torchvision downloads CIFAR-100 automatically. For the other eight, use the processed datasets listed by [ENGINE](https://github.com/LAMDA-CL/ICCV25-ENGINE#-requirements). Set `BIDA_DATA_ROOT` to the directory containing the datasets. It overrides `data_root` in the configuration, which defaults to `./data`.

<details>
<summary>Dataset downloads, folder layout and all 18 experiment configurations</summary>

The download links point to external resources. Please follow the terms of each dataset provider.

| Dataset | Classes | Directory | Download | Equal stages | Half initially |
|---|---:|---|---|---|---|
| Aircraft | 100 | `aircraft/` | [Google Drive](https://drive.google.com/file/d/1xI5r1fU0d6Nff51HuOo5w-e4sGEP46Z2/view?usp=drive_link) · [OneDrive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/ETVliZnmPY9AvZZgcFFJ6jMB2c7TRvcq7-gso2Aqvdl_VQ?e=pWXqdP) | [B0 Inc10](exps/bida/aircraft_0_10.json) | [B50 Inc10](exps/bida/aircraft_50_10.json) |
| CIFAR-100 | 100 | `cifar-100-python/` | Automatic | [B0 Inc10](exps/bida/cifar_0_10.json) | [B50 Inc10](exps/bida/cifar_50_10.json) |
| Cars | 100 | `cars/` | [Google Drive](https://drive.google.com/file/d/1D8ReAuOPenWi6SMNUrOZhbm6ViyhDHbL/view?usp=sharing) · [OneDrive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/EbT1XAstg51Mpy82uHM0D2EBJLrtzmr_V64jeBRjqyyTnQ?e=h6g1rM) | [B0 Inc10](exps/bida/cars_0_10.json) | [B50 Inc10](exps/bida/cars_50_10.json) |
| ImageNet-R | 200 | `imagenet-r/` | [Google Drive](https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view?usp=sharing) · [OneDrive](https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EU4jyLL29CtBsZkB6y-JSbgBzWF5YHhBAUz1Qw8qM2954A?e=hlWpNW) | [B0 Inc20](exps/bida/imagenetr_0_20.json) | [B100 Inc20](exps/bida/imagenetr_100_20.json) |
| CUB-200 | 200 | `cub/` | [Google Drive](https://drive.google.com/file/d/1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb/view?usp=sharing) · [OneDrive](https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EVV4pT9VJ9pBrVs2x0lcwd0BlVQCtSrdbLVfhuajMry-lA?e=L6Wjsc) | [B0 Inc20](exps/bida/cub_0_20.json) | [B100 Inc20](exps/bida/cub_100_20.json) |
| UCF101 | 100 | `ucf/` | [Google Drive](https://drive.google.com/file/d/1Ng4w310_VDqpKbc7eYaumXTOiDxI02Wc/view?usp=sharing) · [OneDrive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/EU2qHQXjASdLh1jIl6ihZmcB6G2KvqmSw-sTlZKDE6xPbg?e=7ezvTr) | [B0 Inc10](exps/bida/ucf_0_10.json) | [B50 Inc10](exps/bida/ucf_50_10.json) |
| SUN397 | 300 | `sun/` | [OneDrive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/EcQq1-1pFulKstYtdknB4O8BGo0hnlDRarAwB4wFEgkx0Q?e=YZ0xYV) | [B0 Inc30](exps/bida/sun_0_30.json) | [B150 Inc30](exps/bida/sun_150_30.json) |
| Food101 | 100 | `food101/` | [Google Drive](https://drive.google.com/file/d/1rupzXpwrbxki4l-RVmsRawhz1Cm0lDY5/view?usp=drive_link) · [OneDrive](https://njuedu-my.sharepoint.cn/:u:/g/personal/ky2409911_365_nju_edu_cn/Eb4xfptD4L5Egus-SiYxrIcBDH1VewLGp4kzyACGF_Na_w?e=duA3Ia) | [B0 Inc10](exps/bida/food_0_10.json) | [B50 Inc10](exps/bida/food_50_10.json) |
| ObjectNet | 200 | `objectnet/` | [OneDrive](https://entuedu-my.sharepoint.com/:u:/g/personal/n2207876b_e_ntu_edu_sg/EZFv9uaaO1hBj7Y40KoCvYkBnuUZHnHnjMda6obiDpiIWw?e=4n8Kpy) | [B0 Inc20](exps/bida/objectnet_0_20.json) | [B100 Inc20](exps/bida/objectnet_100_20.json) |

For ObjectNet, the [file list](https://drive.google.com/file/d/147Mta-HcENF6IhZ8dvPnZ93Romcie7T6/view?usp=sharing) and [preprocessing instructions](https://github.com/zhoudw-zdw/RevisitingCIL/issues/2#issuecomment-2280462493) are also available.

For each image folder dataset, keep the benchmark train/test split and place each class in its own directory.

```text
data/
├── aircraft/
│   ├── train/
│   │   ├── 707-320/
│   │   └── ...
│   └── test/
│       ├── 707-320/
│       └── ...
├── cifar-100-python/
└── ...
```

Use the same class folders in both splits. Their sorted order must match [BiDA's class list](utils/labels.json) before shuffling. Pay particular attention to Cars and Aircraft. The last two classes in the 100-class Cars subset are the Ferrari 458 Italia Convertible and Coupe. The repository includes [prompt templates](utils/templates.json) for all nine datasets.

</details>

## Running

Choose a configuration from [`exps/bida/`](exps/bida). For example, to train and evaluate BiDA on Aircraft with 10 new classes per stage, run the following commands.

```bash
export BIDA_DATA_ROOT=/path/to/data
CUDA_VISIBLE_DEVICES=0 python main.py --config exps/bida/aircraft_0_10.json
```

Files follow the naming pattern `<dataset>_<initial>_<increment>.json`. The two Aircraft configurations illustrate the protocols used across all nine benchmarks.

- **B0** (`aircraft_0_10.json`) introduces 10 classes at each of 10 equal stages.
- **B50** (`aircraft_50_10.json`) starts with 50 classes and adds 10 at each of the next five stages. On larger benchmarks, starting with half the classes gives B100 or B150.

To run all 18 configurations sequentially on one GPU, use `CUDA_VISIBLE_DEVICES=0 python run.py`.




For questions about the implementation or datasets, please [open an issue](https://github.com/LAMDA-CL/AAAI2027-BIDA/issues).

## Acknowledgement

This work builds on [C3BOX](https://github.com/LAMDA-CL/C3Box), [PyCIL](https://github.com/G-U-N/PyCIL), [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT), and [CIL Survey](https://github.com/zhoudw-zdw/CIL_Survey).
