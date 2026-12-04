<h1 align="center">4D-WAM: Infusing Spatiotemporal Awareness into World Action Models through Trajectory Fields</h1>

<!-- ## Supplementary Material

This directory contains the supplementary material for the 4D-WAM paper. It is organized to help readers reproduce the main implementations, inspect the additional experimental details, and connect the paper's trajectory-field formulation with the released training and evaluation code. -->

<!-- <p align="center">
  <a href="https://nv-sana.mit.edu/"><img src="https://img.shields.io/static/v1?label=Demo:6x3090&message=SANA&color=yellow"></a> &ensp;
  <a href="https://nv-sana.mit.edu/4bit/"><img src="https://img.shields.io/static/v1?label=Demo:1x3090&message=4bit&color=yellow"></a> &ensp;
  <a href="https://nv-sana.mit.edu/ctrlnet/"><img src="https://img.shields.io/static/v1?label=Demo:1x3090&message=ControlNet&color=yellow"></a> &ensp;
</p> -->

<p align="center">
  <a href="https://arxiv.org/abs/2608.08023">
    <img src="https://img.shields.io/badge/arXiv-2608.08023-b31b1b.svg" alt="arXiv">
  </a>
  &ensp;
  <a href="https://huggingface.co/collections/lishanyang/4d-wam">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Checkpoint-yellow" alt="Hugging Face">
  </a>
  &ensp;
  <a href="https://lishanyqy.github.io/4DWAM/">
  <img src="https://img.shields.io/badge/Project Page-4DWAM-blue.svg" alt="Project Page">
</a>
</p>

## 📣 Updates

- **Dec 2026** 🎉 Our 4D-WAM paper has been accepted to **AAAI 2027**!
- **Dec 2026** 📊 Updated **RoboTwin-C2R and RoboDojo** results, plus **LIBERO, LIBERO-Plus, and LIBERO-Pro**. [Benchmark results](#benchmark-results)
- **Oct 6, 2026** 🌐 Added the 4D-WAM project page. [Project page](https://lishanyqy.github.io/4DWAM/)
- **Sep 18, 2026** 🤗 Added the 4D-WAM RoboTwin-Full checkpoint for FastWAM-Joint. [Hugging Face](https://huggingface.co/lishanyang/4dwam_fastwam_joint_robotwin_full)
- **Sep 1, 2026** 🛠️ Fixed video frame normalization and gradient scaling for partial accumulation steps in Lingbot-VA.
- **Aug 18, 2026** 🤗 Added the download link for the **4D-WAM-LIBERO (FastWAM-Joint)** checkpoint. [Hugging Face](https://huggingface.co/lishanyang/4dwam_fastwam_joint_libero)
- **Aug 8, 2026** 📄 Submitted the first version of our preprint to arXiv. [arXiv:2608.08023](https://arxiv.org/abs/2608.08023)
- **Aug 7, 2026** 🚀 Released the 4D-WAM training and evaluation code for both backbones. [FastWAM](FastWAM/README.md) · [Lingbot-VA](lingbot-va/README.md)

## What is 4D-WAM?

4D-WAM augments World Action Models (WAMs) with explicit spatiotemporal awareness. Instead of relying only on video latents and action tokens, it introduces trajectory fields that describe how points move through space and time, giving the model a structured signal for object motion, scene dynamics, and action-conditioned change.

<p align="center">
  <img src="./assets/overview.svg" alt="Light-WAM overview" width="80%">
</p>

The method is designed as a lightweight post-training extension for existing WAM backbones. In this repository, 4D-WAM is implemented on top of FastWAM and Lingbot-VA, with preprocessing, training, and evaluation utilities for adding trajectory-field supervision while preserving the original model workflows.



- [FastWAM](FastWAM/README.md): 4D-WAM implementation built on the FastWAM codebase, including configuration files, training scripts, preprocessing utilities, and evaluation entrypoints for LIBERO and RoboTwin.
- [Lingbot-VA](lingbot-va/README.md): 4D-WAM implementation built on the Lingbot-VA codebase, including data preprocessing, post-training, TraceAnything integration, and simulation evaluation utilities.

## Benchmark Results

4D-WAM results as reported by Xin et al. [PrismWAM, Tables 1 and 2](https://arxiv.org/html/2610.26564v1#S4.T1)

### RoboTwin-C2R and RoboDojo

| RoboTwin-C2R | Clean | Randomized | Average |
|---|---:|---:|---:|
| Success rate | 81.50% | 41.80% | **61.65%** |

| RoboDojo | Generalization | Precision | Long horizon | Memory | Open | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Score (/100) | 13.35 | 18.08 | 23.30 | 7.38 | 1.44 | **12.71** |
| Success rate | 8.83% | 10.00% | 14.00% | 6.00% | 1.00% | **7.97%** |

### LIBERO Performance and Transfer

| LIBERO | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| Success rate | 98.8% | 99.5% | 98.6% | 97.4% | **98.6%** |

| LIBERO-Plus | Camera | Robot | Language | Light | Background | Noise | Layout | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Success rate | 45.15% | 64.26% | 90.63% | 94.29% | 57.71% | 69.08% | 79.21% | **71.01%** |

| LIBERO-Pro | Object | Position | Semantics | Task | Environment | Overall |
|---|---:|---:|---:|---:|---:|---:|
| Success rate | 80.75% | 3.90% | 95.85% | 21.10% | 40.10% | **48.34%** |

## Get Started

### Supported base WAMs
Start from the README of the base model you want to reproduce:
- **Lingbot-VA**: 4D-WAM implementation built on the Lingbot-VA codebase, including data preprocessing, post-training, TraceAnything integration, and simulation evaluation utilities.
    - [4DWAM - Lingbot-VA base model](lingbot-va/README.md)
    - [OFFICIAL DOC - Lingbot-VA](lingbot-va/Lingbot-VA-OFFICIAL.md)
- **FastWAM**: 4D-WAM implementation built on the FastWAM codebase, including configuration files, training scripts, preprocessing utilities, and evaluation entrypoints for LIBERO and RoboTwin.
    - [FastWAM base model](FastWAM/README.md)
    - [OFFICIAL DOC - FastWAM](FastWAM/FastWAM-OFFICIAL.md)

### Checkpoint Download
| Model | Hugging Face |
|---|---|
| 4D-WAM-LIBERO (FastWAM-Joint) | 🤗 [lishanyang/4dwam_fastwam_joint_libero](https://huggingface.co/lishanyang/4dwam_fastwam_joint_libero) |
| 4D-WAM RoboTwin-Full (FastWAM-Joint) | 🤗 [lishanyang/4dwam_fastwam_joint_robotwin_full](https://huggingface.co/lishanyang/4dwam_fastwam_joint_robotwin_full) |
| 4D-WAM RoboTwin Clean2Rand (Lingbot-VA) | 🤗 [lishanyang/4dwam_lingbot_robotwin_clean](https://huggingface.co/lishanyang/4dwam_lingbot_robotwin_clean) |

⚠️ Note: If you are unfamiliar with the WAM codebase, please consult the official documentation for detailed guidance.

## Citation
```latex
@misc{yang20264dwaminfusingspatiotemporalawareness,
      title={4D-WAM: Infusing Spatiotemporal Awareness into World Action Models through Trajectory Fields}, 
      author={Lishan Yang and Wenxuan Song and Xi Wang and Pingyue Sheng and Zheng Fang and Ziyang Zhou and Junjie He and Haodong Yan and Jiayi Chen and Nan Sun and Qiao Sun and Lingqiao Liu and Yan Wang and Yuxiang Gao and Feras Dayoub and Haoang Li},
      year={2026},
      eprint={2608.08023},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2608.08023}, 
}
```
