# PoseAction

**Action recognition for patients in the ward using deep learning approaches**

[Zherui Li and Raye Chen-Hua Yeow · arXiv:2310.03288](https://arxiv.org/abs/2310.03288) · [Install](docs/setup.md) · [Weights](#model-weights) · [Run](docs/inference.md) · [Train](docs/training.md) · [Cite](#citation)

## Introduction

A person lying under a blanket may be the most important person in a ward video and the easiest one for a detector to miss. PoseAction uses [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) to find visible body landmarks and link them into a skeleton for each person. A box around those landmarks tells [AlphAction](https://github.com/MVIG-SJTU/AlphAction) where to look. Its SlowFast network reads the **RGB video** inside a temporal window to score actions for each person.

### What changes when the detector uses pose?

| AlphAction · original detector | PoseAction · OpenPose proposals |
|:---:|:---:|
| [![Fig. 14a: Two clinicians are detected](docs/figures/14a.png)](docs/figures/14a.png) | [![Fig. 14b: The patient in bed also has a box](docs/figures/14b.png)](docs/figures/14b.png) |
| [![Fig. 15a: Only the clinician is detected](docs/figures/15a.png)](docs/figures/15a.png) | [![Fig. 15b: Both the clinician and patient are detected](docs/figures/15b.png)](docs/figures/15b.png) |
| [![Fig. 16a: No detection in a crouched pose](docs/figures/16a.png)](docs/figures/16a.png) | [![Fig. 16b: A box around the crouching subject](docs/figures/16b.png)](docs/figures/16b.png) |

Click a frame to enlarge it. From top to bottom: [ward round](https://www.youtube.com/watch?v=6FAV-s3RYNo), [hospital drama](https://www.youtube.com/watch?v=lma2NySRJLE) and [film scene](https://www.youtube.com/watch?v=cfVY9wLKltA). These are the original panels of [Figures 14–16, §4.4](https://arxiv.org/pdf/2310.03288#page=20). They use upstream AVA weights to illustrate **who is detected**. An extra box does not guarantee a correct action label.

The two PoseAction checkpoints below instead recognize 12 staged actions from NTU RGB+D and NTU RGB+D 120. Potential applications include flagging moments for ward staff to review, studying movement during rehabilitation, and indexing long activity recordings. The labels describe visible behavior, not a diagnosis. There is no idle class: the model can label a resting person, miss a fall or lose a track during occlusion. It has not been validated as a clinical alarm.

## Model weights

| Checkpoint | CLI profile | Use |
|---|---|---|
| [ResNet-101 Baseline](https://github.com/ArteryLee/PoseAction/releases/download/v1.0.0/poseaction-r101.pth) · 262 MB | `resnet101_8x8f_baseline` | Best Table 1 mAP; used in the five paired demos and webcam tests |
| [ResNet-50 Baseline](https://github.com/ArteryLee/PoseAction/releases/download/v1.0.0/poseaction-r50-demo.pth) · 148 MB | `resnet50_4x16f_baseline` | Original Figure 18 run at 100,000 steps; used in the five paired demos |

Both files contain model tensors only. The Figure 18 ResNet-50 is an **earlier training run** than the ResNet-50 in Table 1. [Download both models and checksums from v1.0.0](https://github.com/ArteryLee/PoseAction/releases/tag/v1.0.0) · [Setup and integrity checks](docs/setup.md) · [Five case comparison](docs/inference.md#five-fall-examples)

## Run PoseAction

Follow the [Python 3.11 setup](docs/setup.md) first. You need the OpenPose BODY_25 files as well as an action checkpoint. From the repository root:

```sh
python -m poseaction.weights r101
```

**Offline:** annotate a recording of at least 64 frames, using the sampling schedule of the five demos.

```sh
python -m poseaction video input.mp4 runs/demo.mp4 --models models --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --paper-demo --skeleton
```

**Online:** preview a camera with a rolling 64-frame window. Replace `0` with your camera index. Press Q or Esc to quit. With no output path, this command saves neither video nor landmarks.

```sh
python -m poseaction video camera:0 --models models --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --rolling --preview --skeleton
```

[Video, streams and Python integration](docs/inference.md) · [Dataset preparation, training and fine-tuning](docs/training.md)

## PoseAction performance

**Correction to Table 1.** The preprint gives ResNet-101 Baseline mAP as **0.9825**. The analysis script read the ResNet-50 DenseSerial CSV a second time and exported its mAP into the baseline row. The original ResNet-101 log and prediction replay give 0.988248681, or **0.9882**. This changes the top model. Precision, recall and F1 are unchanged.

| Configuration | mAP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| ResNet-50 Baseline | 0.9840 | 0.9435 | 0.9424 | 0.9426 |
| ResNet-50 DenseSerial | 0.9825 | 0.9445 | 0.9421 | 0.9420 |
| ResNet-50 Parallel | 0.9790 | 0.9326 | 0.9225 | 0.9224 |
| ResNet-50 Serial | 0.9837 | 0.9449 | 0.9443 | 0.9442 |
| **ResNet-101 Baseline** | **0.9882** | **0.9539** | **0.9535** | **0.9536** |
| ResNet-101 DenseSerial | 0.9872 | 0.9532 | 0.9531 | 0.9531 |

### Offline and online processing speed

We tested both released weights on an **NVIDIA GeForce RTX 5090** and **AMD Ryzen 9 9950X3D** running Windows 11, PyTorch 2.9.1 and CUDA 13.0. Both tests used OpenPose BODY_25 at a height of 368 pixels and drew skeletons.

- **Offline:** Five H.264 MP4 fall videos, 640 × 360 at 25 FPS (2,734 frames, 109.36 s, 5.05 MB total). Timing includes decoding, pose detection, tracking, action recognition and writing the annotated video and scores.
- **Online:** HIK 2K Camera, 1280 × 720 at 30 FPS (29.93 FPS measured). Each model ran for 40 seconds with a rolling 64-frame window. The times below are webcam medians.

| Released baseline | Offline FPS | Webcam preview FPS | Frame to preview | Classification per window | Time between scores | Scored pose to result |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 50.45 | 29.95 | 24 ms | 135 ms | 268 ms | 1,206 ms |
| ResNet-101 | 46.81 | 29.96 | 24 ms | 152 ms | 267 ms | 1,229 ms |

Both previews kept up with the camera. Each model delivered **142 new scores** in 40 seconds, with the first score after 2.31 s. The classifier scores the middle of the window, so it waits for 31 more frames before inference. That explains why a result describes a pose about **1.2 seconds** behind the live picture. [Per-video speeds and timing details](docs/inference.md#timing-measurements)

## Disclaimer

The PoseAction code and model weights are provided “as is,” without warranty of any kind, express or implied. **Use them at your own risk.**

## Citation

If you use PoseAction, its code or its trained weights, please cite our paper:

```bibtex
@article{li2023poseaction,
  title   = {{PoseAction}: Action Recognition for Patients in the Ward using Deep Learning Approaches},
  author  = {Li, Zherui and Yeow, Raye Chen-Hua},
  journal = {arXiv preprint arXiv:2310.03288},
  year    = {2023},
  doi     = {10.48550/arXiv.2310.03288},
  url     = {https://arxiv.org/abs/2310.03288}
}
```

Please also credit [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose), [AlphAction](https://github.com/MVIG-SJTU/AlphAction) and any datasets you use. The [MIT license](LICENSE) covers the PoseAction code. Third-party components, model assets, datasets and source imagery retain their respective terms.
