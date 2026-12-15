# Training and fine-tuning

Complete [setup](setup.md). The training code expects one labeled person
per clip and a fixed 12-class head. Use a GPU for training. Start each run
with a new output directory.

## Prepare the data

Use RGB recordings from [NTU RGB+D and NTU RGB+D 120](https://rose1.ntu.edu.sg/dataset/actionRecognition/)
or your own single-action examples. For custom recordings use the same
filename convention, e.g. `S001C001P012R001A049.mp4` means setup 1, camera
1, performer 12, repetition 1, fanning. Use three digits per field and keep
the same performer ID across cameras. Each clip must have a unique ID.
`.avi`, `.mp4` and an optional `_rgb` suffix are supported.

| Output ID | Action | Output ID | Action |
|---|---|---|---|
| 1 · A041 | Sneeze/cough | 7 · A047 | Neck pain |
| 2 · A042 | Staggering | 8 · A048 | Nausea/vomiting |
| 3 · A043 | Falling down | 9 · A049 | Fan self |
| 4 · A044 | Headache | 10 · A103 | Yawn |
| 5 · A045 | Chest pain | 11 · A104 | Stretch oneself |
| 6 · A046 | Back pain | 12 · A105 | Blow nose |

```sh
python -m poseaction prepare raw --models models --out data/ntu --split subject --seed 2
```

The command samples at 25 fps and 640 × 360, extends short clips with
edge frames and centers longer clips. It writes `clips/<movie>/{0,1,2}.mp4`,
`1.jpg`, `train.csv`, `val.csv`, JSON annotations and `rejected.json`.
The keyframe is frame 25, the start of the second segment. Only clips with
exactly one detected person at that frame are accepted. Inspect the
rejections, check class coverage and make sure both CSVs have rows.

Use `--split subject` for a holdout by performer (requires at least two
accepted performers). The default `--split clip` uses a seeded split within
each class, closer to the historical protocol but not the exact archived
split. For existing prepared clips, each CSV row has no header and follows
`movie,second,x1,y1,x2,y2,class,person_id`. Coordinates are normalized;
`second` is 1 for this layout. The class ID must match the filename.

## Fine-tune a released checkpoint

Train on additional examples of the same 12 classes. The example uses a
smaller base learning rate and shorter warmup than the original training.
These are starting values, not a validated schedule for a new dataset.

```sh
python -m poseaction.weights r101
python -m poseaction train --profile resnet101_8x8f_baseline --weights weights/poseaction-r101.pth --clips data/ntu/clips --train data/ntu/train.csv --val data/ntu/val.csv --lr 0.00001 --warmup 100 --steps 2000 --period 200 --out runs/fit101
```

For the smaller model use `python -m poseaction.weights r50`, then substitute
`--profile resnet50_4x16f_baseline --weights weights/poseaction-r50-demo.pth`
and a new output directory. Both paths initialize the complete model and
start a new optimizer. **Do not use `--backbone` with the release files.**
Changing the class set also requires replacing the predictor, label mapping
and target encoding; renaming the output labels alone does not retrain them.

For a quick integration check, use small disjoint CSVs and replace the schedule
with `--lr 0.00001 --warmup 0 --steps 2 --period 2`. Each evaluation writes a
checkpoint and a validation folder. Inspect `training.csv` for loss, training
accuracy and learning rate. Choose a checkpoint using held-out performance.

## Train from a pretrained SlowFast backbone

Download the matching Kinetics **backbone** from the
[AlphAction model zoo](https://github.com/MVIG-SJTU/AlphAction/blob/master/MODEL_ZOO.md).
Save the R50 4×16 file under the following name:

```sh
python -m poseaction train --profile resnet50_4x16f_baseline --backbone --weights weights/SlowFast-ResNet50-4x16.pth --clips data/ntu/clips --train data/ntu/train.csv --val data/ntu/val.csv --out runs/train50
```

The defaults are two clips per update, base LR 0.000125, 2,000 warmup
steps, 100,000 updates and validation every 10,000 updates. The original
decay milestones fall after the last update. Use the R101 8×8 backbone
for `resnet101_8x8f_baseline`. The other four [profiles](../poseaction/__init__.py)
can also be trained from their respective backbones.

## Validate

```sh
python -m poseaction validate --profile resnet101_8x8f_baseline --weights runs/fit101/model_final.pth --clips data/ntu/clips --val data/ntu/val.csv --out runs/validation
python -m poseaction replay runs/validation/resnet101_8x8f_baseline.csv --val data/ntu/val.csv --out runs/replay.json
```

`validate` uses supplied boxes by default. Add `--models models` and change
`--out` to test newly detected boxes instead. `replay` recomputes metrics
from saved predictions without another network pass. The final column in
the confusion matrix counts targets with no matching detection.

## Interpreting the table

The [corrected Table 1](../README.md#poseaction-performance) refers to the
archived clip split: 8,587 training and 2,147 validation examples. All 103
validation performers also appear in training. It measures neither generalization
to unseen performers nor continuous monitoring. The evaluator matches boxes
at IoU ≥ 0.5. `mean_class_F1` is the mean of per-class F1 scores used in
the table. `F1_eq8` instead combines macro precision and macro recall.

For the ResNet-101 Baseline, the original `inference101b` assignment loaded
`resnet50_4x16f_denseserial_all.csv` instead of the baseline data. The correct
input is `resnet101_8x8f_baseline_all.csv`. The corrected historical mAP is
0.9882486810644014. Fresh inference with the archived supplied boxes gives
0.9882551596736354. These round differently at four decimals. The table uses
the historical result. The mistaken input also affected the original Figure 36.
