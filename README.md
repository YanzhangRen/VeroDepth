<div align="center">

<h1>VeroDepth</h1>

<h3>From Feature Fusion to Multi-Scale Belief Verification<br>for Radar–Camera Depth Estimation</h3>

**Yanzhang Ren** &nbsp;·&nbsp; **Tomoaki Ohtsuki**

Keio University

<a href="https://arxiv.org/abs/2612.45033"><img src="https://img.shields.io/badge/arXiv-2612.45033-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>&nbsp; <a href="https://yanzhangren.github.io/VeroDepth/"><img src="https://img.shields.io/badge/Project_Page-VeroDepth-2ea44f?logo=googlechrome&logoColor=white" alt="Project Page"></a>&nbsp; <a href="https://drive.google.com/file/d/1GNpuaSLVOGIpXgkIQqMvFw9YWBvZOYf_/view?usp=drive_link"><img src="https://img.shields.io/badge/Weights-Google_Drive-4285F4?logo=googledrive&logoColor=white" alt="Pretrained weights"></a>&nbsp; <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-f0883e" alt="License"></a>

<a href="https://yanzhangren.github.io/VeroDepth/"><img src="https://raw.githubusercontent.com/YanzhangRen/VeroDepth/project-page/static/images/teaser.webp" width="100%" alt="VeroDepth turns one image and one radar scan into a metric 3D scene"></a>

</div>

Official implementation of **VeroDepth: From Feature Fusion to Multi-Scale Belief Verification for Radar–Camera Depth Estimation**.

VeroDepth estimates dense metric depth from a single RGB image, its camera intrinsics and a single radar scan. Instead of fusing radar features into image features, it maintains an explicit *depth belief* for every pixel and *verifies* it against the radar measurements at several scales:

1. **Explicit depth belief.** Every pixel carries a categorical distribution over 128 log-spaced camera-Z bins (0.5–120 m). The belief is initialised at 1/32 scale, propagated to finer scales by probability interpolation plus a learned logit correction, and fed back into the decoder features after every update.
2. **Multi-scale belief verification.** At 1/16 and 1/8 scale, visual evidence and radar measurements are compared in a shared *depth–column grid* (log camera-Z bin × image column). The belief lifts image features into the grid; radar returns are organised into the same grid by their measured depth and column. A grid network compares the two, and every pixel reads its own correction through a *pixel-specific query* on top of a column-shared term; the gated correction updates the belief logits.
3. **Geometry-aware encoding.** Calibrated camera-ray encodings are injected at every scale, radar returns are encoded as tokens with their local support, and the image decoder uses a global context transformer and axial attention.
4. **Readout.** The final depth is the expectation of the 1/4-scale belief plus a learned residual. **VeroDepth** predicts the residual at full resolution; **VeroDepth-Lite** predicts it at 1/4 scale and upsamples with learned convex combination weights, removing all full-resolution decoding.

## Demo video

https://github.com/user-attachments/assets/dff4a25b-c5ac-41e4-b19f-668de5b12907

VeroDepth-Lite on ZJU-4DRadarCam and View-of-Delft sequences: RGB with the single radar scan (top) and the predicted depth (bottom). [Watch on YouTube](https://youtu.be/L6flT6wKrFw).

## Install

```bash
conda create -n verodepth python=3.10 -y && conda activate verodepth
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # any CUDA build of torch >= 2.4
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.10, PyTorch 2.7.1 (CUDA 12.8), torchvision 0.22.1, NumPy 1.26.4 on an RTX 4090. `nuscenes-devkit` (in `requirements.txt`) is only needed to prepare nuScenes.

## Datasets

Paths are never hard-coded: each config reads them from environment variables, and `--root` / `--depth-root` on the command line override them.

| Variable | Dataset | Points to |
|---|---|---|
| `NUSCENES_ROOT` | nuScenes | the nuScenes `v1.0-trainval` root (`samples/`, `sweeps/`, `v1.0-trainval/`) |
| `NUSCENES_DEPTH_ROOT` | nuScenes | the output directory of `scripts/prepare_nuscenes.py` |
| `ZJU4DRC_ROOT` | ZJU-4DRadarCam | the released `data/` folder |
| `VOD_ROOT` | View-of-Delft | `view_of_delft_PUBLIC/` |

**nuScenes.** Download `v1.0-trainval` from the [nuScenes website](https://www.nuscenes.org/). Evaluation uses the official validation scenes (every keyframe except the last of each scene: 5,869 frames), the full 900×1600 `CAM_FRONT` image, the single `RADAR_FRONT` scan of the keyframe and the single `LIDAR_TOP` sweep as ground truth. Project radar and LiDAR into the camera once:

```bash
python scripts/prepare_nuscenes.py --dataroot $NUSCENES_ROOT --out $NUSCENES_DEPTH_ROOT --splits val
```

```
$NUSCENES_DEPTH_ROOT/
├── val.json              # frame index: image path, radar/LiDAR files, CAM_FRONT intrinsics
└── val/
    ├── radar/<frame>.npy # (u, v, camera-Z) per radar return, float32
    └── lidar/<frame>.png # LiDAR depth, uint16, metres × 256
```

**ZJU-4DRadarCam.** Download the released, pre-projected data from the [dataset authors](https://github.com/MMOCKING/RadarCam-Depth). No preparation is needed. Images are cropped to rows 240–540 (300×1280); the test split has 4,097 frames.

```
$ZJU4DRC_ROOT/
├── image/<id>.png  radar_png/<id>.png  gt/<id>.png
└── train.txt  val.txt  test.txt
```

**View-of-Delft.** Request and download the dataset from the [View-of-Delft website](https://intelligent-vehicles.org/datasets/view-of-delft/). No preparation is needed: radar returns and LiDAR points are projected on the fly with each frame's calibration. Images are cropped to the bottom 608×1936 region; the official test split (`testing/`, 2,247 frames) is evaluated against the LiDAR scan (object labels are not used).

```
$VOD_ROOT/
├── lidar/ImageSets/{train,val,test}.txt
├── lidar/{training,testing}/{image_2,velodyne,calib}/
└── radar/{training,testing}/{velodyne,calib}/
```

## Pretrained weights

A single archive on Google Drive bundles all six released checkpoints:

[Download from Google Drive](https://drive.google.com/file/d/1GNpuaSLVOGIpXgkIQqMvFw9YWBvZOYf_/view?usp=drive_link)

Unzip it in the repository root:

```bash
pip install gdown
gdown 1GNpuaSLVOGIpXgkIQqMvFw9YWBvZOYf_
unzip verodepth_weights.zip    # -> VeroDepth/verodepth_weights/*.pth
(cd verodepth_weights && sha256sum -c SHA256SUMS)
```

The configs expect the weights at `verodepth_weights/<name>.pth`; pass `--weights` to use another location.

| Checkpoint | Model | Dataset | Evaluation split | Frames | MAE (mm) | RMSE (mm) |
|---|---|---|---|---|---|---|
| `verodepth_nuscenes.pth` | VeroDepth | nuScenes | val | 5,869 | 862.50 | 3091.45 |
| `verodepth_zju.pth` | VeroDepth | ZJU-4DRadarCam | test | 4,097 | 1026.16 | 2908.88 |
| `verodepth_vod.pth` | VeroDepth | View-of-Delft | test | 2,247 | 2568.81 | 6306.22 |
| `verodepth_lite_nuscenes.pth` | VeroDepth-Lite | nuScenes | val | 5,869 | 876.18 | 3116.76 |
| `verodepth_lite_zju.pth` | VeroDepth-Lite | ZJU-4DRadarCam | test | 4,097 | 1020.19 | 2932.42 |
| `verodepth_lite_vod.pth` | VeroDepth-Lite | View-of-Delft | test | 2,247 | 2581.00 | 6322.06 |

Errors are evaluated up to 80 m. Every checkpoint is trained on the training split of its dataset. nuScenes results are reported on the validation split, following common practice in radar-camera depth estimation.

## Evaluate

```bash
python scripts/evaluate.py --config configs/verodepth_nuscenes.yaml
python scripts/evaluate.py --config configs/verodepth_zju.yaml
python scripts/evaluate.py --config configs/verodepth_vod.yaml
python scripts/evaluate.py --config configs/verodepth_lite_vod.yaml --root /path/to/view_of_delft_PUBLIC
```

The script prints MAE, RMSE, iMAE, iRMSE, AbsRel and δ1 at 50, 70 and 80 m; `--output results.json` and `--per-frame frames.csv` save them. Protocol: pixels with 0 < GT ≤ cap are evaluated, predictions are clamped to [0.5 m, cap], each metric is averaged over the valid pixels of a frame and then over frames. Inference uses BF16 autocast on CUDA with the batch sizes in the configs (`--precision fp32` runs in full precision; results then differ slightly).

Using the model directly:

```python
import torch
from verodepth.config import load_config
from verodepth.evaluation import load_model

cfg = load_config('configs/verodepth_nuscenes.yaml')
model, _ = load_model(cfg['model'], 'verodepth_weights/verodepth_nuscenes.pth', 'cuda')
# image (B, 3, H, W) uint8 RGB; points (B, N, 3) radar returns as (u, v, camera-Z in m);
# point_mask (B, N) bool; intrinsics (B, 3, 3) of the image
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    depth = model(image, points, point_mask, intrinsics)   # (B, 1, H, W) metres
```

## Repository layout

```
configs/                       one YAML per model × dataset: model hyper-parameters, data paths/crop, evaluation settings
verodepth/models/verodepth.py  VeroDepth, VeroDepthLite, image encoder, global context, decoder stages
verodepth/models/belief.py     depth belief: bins, propagation across scales, feedback, expectation
verodepth/models/verification.py  belief verification on the depth–column grid
verodepth/models/radar.py      radar return tokens
verodepth/models/ray_encoding.py  calibrated camera-ray encoding
verodepth/models/readout.py    full-resolution readout and convex-upsampling readout
verodepth/datasets/            nuScenes, ZJU-4DRadarCam and View-of-Delft loaders
verodepth/metrics.py           depth metrics
verodepth/evaluation.py        weight loading, inference, evaluation loop
scripts/evaluate.py            evaluation on a dataset split
scripts/prepare_nuscenes.py    nuScenes radar/LiDAR projection and frame index
```

Training code is not part of this release.

## Citation

```bibtex
@article{ren2026verodepth,
  title   = {VeroDepth: From Feature Fusion to Multi-Scale Belief
             Verification for Radar--Camera Depth Estimation},
  author  = {Ren, Yanzhang and Ohtsuki, Tomoaki},
  journal = {arXiv preprint arXiv:2612.45033},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.45033}
}
```

## Acknowledgements

VeroDepth is evaluated on nuScenes, ZJU-4DRadarCam and View-of-Delft. Please cite the datasets you use and follow their respective licenses and terms of use.

```bibtex
@inproceedings{caesar2020nuscenes,
  title     = {nuScenes: A Multimodal Dataset for Autonomous Driving},
  author    = {Caesar, Holger and Bankiti, Varun and Lang, Alex H. and Vora, Sourabh and Liong, Venice Erin and Xu, Qiang and Krishnan, Anush and Pan, Yu and Baldan, Giancarlo and Beijbom, Oscar},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}

@inproceedings{li2024radarcam,
  title     = {RadarCam-Depth: Radar-Camera Fusion for Depth Estimation with Learned Metric Scale},
  author    = {Li, Han and Ma, Yukai and Gu, Yaqing and Hu, Kewei and Liu, Yong and Zuo, Xingxing},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2024}
}

@article{palffy2022multi,
  title   = {Multi-class Road User Detection with 3+1D Radar in the View-of-Delft Dataset},
  author  = {Palffy, Andras and Pool, Ewoud and Baratam, Srimannarayana and Kooij, Julian F. P. and Gavrila, Dariu M.},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2022}
}
```

## License

The code and pretrained weights are released under the [Apache License 2.0](LICENSE). The datasets are subject to their own licenses.
