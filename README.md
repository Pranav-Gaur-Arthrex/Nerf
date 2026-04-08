# Basler Arthroscope → Instant-NGP Pipeline

Complete pipeline: Camera → Snapshot Capture → ArUco Pose → Instant-NGP Training → View Synthesis + 3D Reconstruction

## Structure

```
nerf_pipeline/
├── camera_test.py          ← Test camera in separate window (adjust params live)
├── capture_gui.py          ← Snapshot capture GUI → saves NGP dataset
├── test_pipeline.py        ← Test without camera (synthetic data)
├── requirements.txt
│
├── utils/
│   ├── basler_camera.py    ← Full Basler camera API (FPS, exposure, gain, WB, gamma...)
│   └── aruco_pose.py       ← ArUco detect + pose + undistort + dataset writer
│
├── configs/
│   └── camera.json         ← Fisheye intrinsics
│
├── training/
│   └── train.py            ← Instant-NGP training (pyngp / nerfstudio / torch)
│
├── inference/
│   └── infer.py            ← View synthesis (any angle) + 3D reconstruction (.ply)
│
└── data/                   ← Created at runtime
    ├── dataset/            ← images/ + transforms.json
    ├── model/              ← trained weights
    ├── renders/            ← novel view images + video
    └── reconstruction/     ← point_cloud.ply, mesh.ply
```

## Setup

```powershell
cd C:\Pranav_Gaur_Arthrex\nerf_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pypylon
```

## Step 1: Test Camera

```powershell
python camera_test.py
```
Opens a window with live feed + parameter overlay.
Keys: E/D = exposure, G/F = gain, +/- = FPS, A = auto-exposure, Q = quit.

## Step 2: Capture Snapshots → Dataset

```powershell
python capture_gui.py --marker_size 0.004
```
- **C** = capture snapshot (with ArUco pose)
- **A** = auto-capture (saves diverse poses automatically)
- **S** = save transforms.json
- **V** = validate dataset
- **Q** = quit

## Step 3: Train

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install tinycudann

python training/train.py --data data/dataset --steps 20000
```

## Step 4: Inference

```powershell
# Novel views (spiral video)
python inference/infer.py view --model data/model --transforms data/dataset/transforms.json

# Single view from specific angle
python inference/infer.py view --model data/model --transforms data/dataset/transforms.json --mode single --angle 90

# 3D reconstruction (point cloud + mesh)
python inference/infer.py reconstruct --model data/model --transforms data/dataset/transforms.json
```

## Test Without Camera

```powershell
python test_pipeline.py
```
