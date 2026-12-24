# GIC

**3D IoU-conditioned depth supervision for monocular 3D object detection**

GIC trains the depth residual of a [MonoDLGD](https://github.com/lsy010857/MonoDLGD/tree/b921c695bcb67b2e6cc45dd7c6017cf3516455cb) detector with a ResNet-50 backbone.
It searches along the camera ray for a depth correction that improves the 3D overlap of a matched car.
Inference uses the original detection heads.

| File | Purpose |
| --- | --- |
| [model.py](model.py) | Detector, camera geometry and GIC loss |
| [train.py](train.py) | KITTI training and final checkpoint |
| [val.py](val.py) | 3D and bird’s-eye view AP_R40 on KITTI validation |
| [test.py](test.py) | Label-free inference and KITTI test export |

## Setup

Use Python 3.12 and run `python -m pip install -r requirements.txt`.
The code uses PyTorch for deformable attention. A CUDA-enabled PyTorch build is recommended for training.

Download the left color images, calibration files and training labels from [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d).
Extract the archives under one directory or merge them into this layout.

```text
KITTI/
  training/
    image_2/   calib/   label_2/
  testing/
    image_2/   calib/
```

Keep the original six-digit filenames. The training loader uses the 3,712 IDs in [train_ids.txt](train_ids.txt).
Validation uses the remaining 3,769 labeled images. The test set has 7,518 images.

## Run

```bash
python train.py --data KITTI --init detector.pth --output gic.pth
python val.py   --data KITTI --weights gic.pth
python test.py  --data KITTI --weights gic.pth --output test.zip
```

For fine-tuning, supply a compatible three-class detector checkpoint as `detector.pth`.
The default batch size is 8 and the learning rate is 0.0000125.
Each run saves its final checkpoint for evaluation, regardless of validation scores.
The GIC loss weight rises to 0.2 over the first five epochs.
Omit `--init` for random initialization and adjust `--epochs` and `--lr` for a full training run.
The package contains source code and the split definition. Images and weights are external.

For a quick check, append `--limit 4 --batch-size 2` to a command and add `--epochs 1` for training.
Run validation on the full split for reportable scores.
The test ZIP contains one prediction file per image. KITTI evaluates test predictions separately.

## Study results

The companion archive `GIC_source.zip` (Zenodo DOI `10.5281/zenodo.25467595`) contains the study data and analysis scripts.
After extraction, run `python reproduce_tables.py` from the archive's `GIC/` directory.
See `STUDY.md` for the files used in Tables 2-6, Figs 3-5 and the matched comparison in Section 6.1.
