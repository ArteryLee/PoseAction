# Developer setup

Use Git and 64-bit Python 3.11. Run commands from the checkout root. The code
reads OpenPose model files with OpenCV and runs both networks in PyTorch.
You do not need a Caffe build, native OpenPose bindings or a custom CUDA extension.

```sh
git clone https://github.com/ArteryLee/PoseAction-Release.git
cd PoseAction-Release
```

### 1. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

Choose **one** PyTorch command. The GPU example uses the CUDA 13.0 wheels for
Windows/Linux with an appropriate NVIDIA driver. See [PyTorch's version
matrix](https://pytorch.org/get-started/previous-versions/) for other builds.

```sh
# NVIDIA GPU
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
```

```sh
# CPU on Linux or Windows (on macOS omit the --index-url option and its value)
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the remaining dependencies and prepare AlphAction:

```sh
python -m pip install -r requirements.txt
git clone --no-checkout https://github.com/MVIG-SJTU/AlphAction.git ../AlphAction
python -m poseaction.bootstrap ../AlphAction
python -m pip check
python -m unittest discover -s tests -v
python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"
```

Bootstrap extracts only Python and YAML files from commit
`4ea202d7491e184f2cae3984aadd8adab62a368d` into `.vendor/` and adapts its
operators. If you already have a full AlphAction Git clone, skip the clone
command and pass its path to bootstrap. The tests do not need weights or video.
Use a desktop OpenCV build for preview. On a server without a display, replace
`opencv-python` with `opencv-python-headless` in the requirements **before**
installing, then omit `--preview`. Do not install both variants together.

### 3. Supply the OpenPose body model

Obtain the BODY_25 deploy graph and weights from the
[OpenPose project](https://github.com/CMU-Perceptual-Computing-Lab/openpose/tree/master/models)
under its terms. The upstream model scripts are `models/getModels.bat` and
`models/getModels.sh`. If you already have the files, pass the existing
`models` directory as `--models`. You need the face model only for `--blur`.

```text
models/
├── pose/body_25/
│   ├── pose_deploy.prototxt
│   └── pose_iter_584000.caffemodel
└── face/
    ├── pose_deploy.prototxt
    └── pose_iter_116000.caffemodel
```

### 4. Choose the action model

```sh
python -m poseaction.weights r101
python -m poseaction.weights r50
```

Each command downloads one tensor-only checkpoint from the
[v1.0.0 release](https://github.com/ArteryLee/PoseAction-Release/releases/tag/v1.0.0)
and verifies the SHA-256 hash. If you download the assets manually, keep the
filenames, put them under `weights/`, and verify without a network request.

```sh
python -m poseaction.weights r50 r101 --verify
```

| File | Profile | Origin |
|---|---|---|
| `poseaction-r50-demo.pth` | `resnet50_4x16f_baseline` | Earlier ResNet-50, step 100,000, Figure 18 |
| `poseaction-r101.pth` | `resnet101_8x8f_baseline` | ResNet-101 Baseline, Table 1 |

These files contain the complete action networks, including their 12-class
heads. They exclude optimizer state, training data and OpenPose. Loading is
strict: an architecture mismatch is an error. See [inference](inference.md)
or [fine-tuning](training.md).
