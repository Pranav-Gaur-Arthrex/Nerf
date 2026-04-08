"""
3D Reconstruction utilities
============================
Extract point cloud + mesh (PLY / STL) from a trained NeRF model.

Public API
----------
    load_nerf_model(model_dir, transforms, device) -> (model, aabb)
    reconstruct_3d(model_dir, transforms_path, output_dir, ..., log_cb) -> dict
"""

import json
import os
import struct

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER  (shared by view_synthesis.py)
# ═══════════════════════════════════════════════════════════════════════════════

def load_nerf_model(model_dir, transforms, device):
    """
    Load trained NeRF model.

    Returns (model, aabb_scale).
    Tries tinycudann first; falls back to pure-PyTorch positional-encoding NeRF.
    """
    import torch
    import torch.nn as nn

    meta_path = os.path.join(model_dir, "train_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        aabb = meta.get("aabb_scale", transforms.get("aabb_scale", 4))
    else:
        aabb = transforms.get("aabb_scale", 4)

    model_path = os.path.join(model_dir, "model_final.pt")

    try:
        import tinycudann as tcnn
        model = tcnn.NetworkWithInputEncoding(
            n_input_dims=3, n_output_dims=4,
            encoding_config={
                "otype": "HashGrid", "n_levels": 16,
                "n_features_per_level": 2, "log2_hashmap_size": 19,
                "base_resolution": 16, "per_level_scale": 1.5,
            },
            network_config={
                "otype": "FullyFusedMLP", "activation": "ReLU",
                "output_activation": "None", "n_neurons": 64,
                "n_hidden_layers": 2,
            },
        ).to(device)
    except ImportError:
        class _PE(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("f", 2.0 ** torch.arange(10))
            def forward(self, x):
                o = [x]
                for fi in self.f:
                    o.extend([torch.sin(fi * x), torch.cos(fi * x)])
                return torch.cat(o, -1)

        class _NeRF(nn.Module):
            def __init__(self):
                super().__init__()
                self.pe = _PE()
                self.net = nn.Sequential(
                    nn.Linear(63, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 4))
            def forward(self, x):
                return self.net(self.pe(x))

        model = _NeRF().to(device)

    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, aabb


# ═══════════════════════════════════════════════════════════════════════════════
#  RECONSTRUCT 3D
# ═══════════════════════════════════════════════════════════════════════════════

def reconstruct_3d(model_dir, transforms_path, output_dir,
                   resolution=128, density_threshold=10.0, log_cb=None):
    """
    Extract a 3D point cloud and mesh from a trained NeRF.

    Args:
        model_dir          : Directory containing model_final.pt (+ train_meta.json).
        transforms_path    : Path to transforms.json (dataset).
        output_dir         : Where to write point_cloud.ply / mesh.ply / mesh.stl.
        resolution         : Voxel grid resolution (resolution^3 queries).
        density_threshold  : Density value above which a voxel is considered solid.
        log_cb             : Optional callable(str) for progress updates.

    Returns:
        dict with keys 'point_cloud', 'mesh_ply', 'mesh_stl' (file paths).
    """
    import torch

    def log(msg):
        print(msg)
        if log_cb:
            log_cb(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    with open(transforms_path) as f:
        transforms = json.load(f)

    model, aabb = load_nerf_model(model_dir, transforms, device)
    os.makedirs(output_dir, exist_ok=True)

    # ── sample voxel grid ──────────────────────────────────────────────────────
    log(f"Sampling {resolution}^3 voxel grid...")
    coords = torch.linspace(0.05, 0.95, resolution)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).to(device)

    chunk = 65536
    all_rgb, all_sigma = [], []
    with torch.no_grad():
        for ci in range(0, grid_pts.shape[0], chunk):
            pts = grid_pts[ci:ci + chunk]
            raw = model(pts.float())
            all_rgb.append(torch.sigmoid(raw[:, :3]).cpu())
            all_sigma.append(torch.relu(raw[:, 3]).cpu())

    rgb   = torch.cat(all_rgb,   0).numpy()
    sigma = torch.cat(all_sigma, 0).numpy()

    mask  = sigma > density_threshold
    n_pts = int(mask.sum())
    log(f"Points above threshold ({density_threshold}): {n_pts}")

    if n_pts == 0:
        log("[WARN] No points found — try lowering density_threshold.")
        return {}

    pts_world = grid_pts.cpu().numpy()[mask] * aabb - aabb / 2
    colors    = (rgb[mask] * 255).astype(np.uint8)

    # ── PLY point cloud ────────────────────────────────────────────────────────
    ply_path = os.path.join(output_dir, "point_cloud.ply")
    with open(ply_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n_pts}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for pt, col in zip(pts_world, colors):
            f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} "
                    f"{col[0]} {col[1]} {col[2]}\n")
    log(f"Point cloud: {ply_path} ({n_pts} points)")

    result = {"point_cloud": ply_path}

    # ── marching cubes mesh ────────────────────────────────────────────────────
    try:
        from skimage.measure import marching_cubes
        sigma_grid = sigma.reshape(resolution, resolution, resolution)
        verts, faces, normals, _ = marching_cubes(sigma_grid,
                                                   level=density_threshold)
        verts = verts / resolution * aabb - aabb / 2

        mesh_ply = os.path.join(output_dir, "mesh.ply")
        with open(mesh_ply, "w") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v in verts:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        log(f"Mesh (PLY): {mesh_ply} ({len(verts)} verts, {len(faces)} faces)")
        result["mesh_ply"] = mesh_ply

        mesh_stl = os.path.join(output_dir, "mesh.stl")
        with open(mesh_stl, "wb") as f:
            f.write(b"\x00" * 80)
            f.write(struct.pack("<I", len(faces)))
            for face in faces:
                v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                n = normals[face[0]] if normals is not None else np.zeros(3)
                f.write(struct.pack("<3f", *n))
                f.write(struct.pack("<3f", *v0))
                f.write(struct.pack("<3f", *v1))
                f.write(struct.pack("<3f", *v2))
                f.write(struct.pack("<H", 0))
        log(f"Mesh (STL): {mesh_stl} ({len(faces)} faces)")
        result["mesh_stl"] = mesh_stl

    except ImportError:
        log("[INFO] Install scikit-image for mesh: pip install scikit-image")

    return result
