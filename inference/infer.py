"""
Inference: View Synthesis + 3D Reconstruction
===============================================

Two modes:
  1. view_synthesis — Render the scene from any camera angle
  2. reconstruct_3d — Extract a 3D point cloud from the trained NeRF

Usage:
    # Render 120 frames on a spiral trajectory → video
    python inference/infer.py view --model data/model --transforms data/dataset/transforms.json

    # Render from a specific pose
    python inference/infer.py view --model data/model --transforms data/dataset/transforms.json --mode single --angle 45

    # Extract 3D point cloud
    python inference/infer.py reconstruct --model data/model --transforms data/dataset/transforms.json

Output:
    data/renders/
        renders/render_0000.png, ...
        novel_views.mp4
    data/reconstruction/
        point_cloud.ply
        mesh.ply (if marching cubes available)
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ═══════════════════════════════════════════════
#  TRAJECTORY GENERATORS
# ═══════════════════════════════════════════════

def spiral_trajectory(transforms, n_frames=120, n_turns=2.0, radius_scale=0.5):
    """Generate spiral camera path around the scene center."""
    training_poses = [np.array(f["transform_matrix"]) for f in transforms["frames"]]
    positions = np.array([T[:3, 3] for T in training_poses])
    center = positions.mean(axis=0)
    radius = np.linalg.norm(positions - center, axis=1).mean() * radius_scale

    poses = []
    for i in range(n_frames):
        t = i / n_frames
        theta = 2 * np.pi * n_turns * t
        h = 0.03 * np.sin(2 * np.pi * t)  # gentle vertical oscillation

        cam = center.copy()
        cam[0] += radius * np.cos(theta)
        cam[1] += radius * np.sin(theta)
        cam[2] += h

        fwd = (np.array([0, 0, 0]) - cam)
        fwd /= (np.linalg.norm(fwd) + 1e-8)
        right = np.cross(fwd, [0, 0, 1])
        right /= (np.linalg.norm(right) + 1e-8)
        up = np.cross(right, fwd)

        R = np.eye(3)
        R[:, 0] = right
        R[:, 1] = up
        R[:, 2] = -fwd

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = cam
        poses.append(T)

    return poses


def swing_trajectory(transforms, n_frames=120, angle_range=5.0):
    """Oscillate the camera ±angle_range degrees around the mean scene pose.

    Produces a gentle rock-and-forth motion useful for small objects.
    The camera stays at the mean training distance and elevation; only
    the azimuth swings from -angle_range to +angle_range and back.
    """
    training_poses = [np.array(f["transform_matrix"]) for f in transforms["frames"]]
    positions      = np.array([T[:3, 3] for T in training_poses])
    center         = positions.mean(axis=0)
    distance       = np.linalg.norm(positions - center, axis=1).mean()

    # Mean azimuth & elevation of training cameras
    mean_pos  = positions.mean(axis=0) - center
    mean_az   = np.arctan2(mean_pos[1], mean_pos[0])
    mean_el   = np.arctan2(mean_pos[2],
                           np.linalg.norm(mean_pos[:2]) + 1e-8)

    poses = []
    for i in range(n_frames):
        # Smooth oscillation: 0 → +range → 0 → -range → 0
        t     = i / n_frames
        swing = np.radians(angle_range) * np.sin(2 * np.pi * t)
        az    = mean_az + swing
        el    = mean_el

        cam    = center.copy()
        cam[0] += distance * np.cos(el) * np.cos(az)
        cam[1] += distance * np.cos(el) * np.sin(az)
        cam[2] += distance * np.sin(el)

        fwd   = center - cam
        fwd  /= (np.linalg.norm(fwd) + 1e-8)
        right = np.cross(fwd, np.array([0, 0, 1]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1, 0, 0])
        right /= np.linalg.norm(right)
        up    = np.cross(right, fwd)

        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = right
        T[:3, 1] = up
        T[:3, 2] = -fwd
        T[:3, 3] = cam
        poses.append(T)

    return poses


def single_view_pose(transforms, azimuth_deg=0, elevation_deg=0, distance=None):
    """Generate a single camera pose at the given azimuth and elevation."""
    training_poses = [np.array(f["transform_matrix"]) for f in transforms["frames"]]
    positions = np.array([T[:3, 3] for T in training_poses])
    center = positions.mean(axis=0)

    if distance is None:
        distance = np.linalg.norm(positions - center, axis=1).mean()

    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)

    cam = center.copy()
    cam[0] += distance * np.cos(el) * np.cos(az)
    cam[1] += distance * np.cos(el) * np.sin(az)
    cam[2] += distance * np.sin(el)

    fwd = (np.array([0, 0, 0]) - cam)
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(fwd, [0, 0, 1])
    right /= (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, fwd)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = up
    T[:3, 2] = -fwd
    T[:3, 3] = cam
    return [T]


# ═══════════════════════════════════════════════
#  LOAD MODEL
# ═══════════════════════════════════════════════

def load_model(model_dir, transforms, device):
    """Load trained NeRF model. Returns (model, aabb, backend)."""
    import torch
    import torch.nn as nn

    meta_path = os.path.join(model_dir, "train_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        aabb = meta.get("aabb_scale", transforms.get("aabb_scale", 4))
        arch = meta.get("arch", {})
    else:
        aabb = transforms.get("aabb_scale", 4)
        arch = {}

    # Architecture params — read from train_meta.json so inference always
    # builds the exact same model that was trained.
    log2_hashmap_size    = arch.get("log2_hashmap_size",    19)
    n_features_per_level = arch.get("n_features_per_level", 2)
    n_levels             = arch.get("n_levels",             16)
    n_neurons            = arch.get("n_neurons",            64)
    n_hidden_layers      = arch.get("n_hidden_layers",      2)

    model_path = os.path.join(model_dir, "model_final.pt")

    try:
        import tinycudann as tcnn
        model = tcnn.NetworkWithInputEncoding(
            n_input_dims=3, n_output_dims=4,
            encoding_config={
                "otype": "HashGrid",
                "n_levels":             n_levels,
                "n_features_per_level": n_features_per_level,
                "log2_hashmap_size":    log2_hashmap_size,
                "base_resolution": 16, "per_level_scale": 1.5,
            },
            network_config={
                "otype": "FullyFusedMLP", "activation": "ReLU",
                "output_activation": "None",
                "n_neurons":       n_neurons,
                "n_hidden_layers": n_hidden_layers,
            },
        ).to(device)
    except ImportError:
        class PE(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("f", 2.0 ** torch.arange(10))
            def forward(self, x):
                o = [x]
                for f in self.f:
                    o.extend([torch.sin(f*x), torch.cos(f*x)])
                return torch.cat(o, -1)
        class NeRF(nn.Module):
            def __init__(self):
                super().__init__()
                self.pe = PE()
                self.net = nn.Sequential(
                    nn.Linear(63, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 4))
            def forward(self, x):
                return self.net(self.pe(x))
        model = NeRF().to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, aabb


# ═══════════════════════════════════════════════
#  VIEW SYNTHESIS
# ═══════════════════════════════════════════════

def render_views(model, aabb, transforms, poses, output_dir, device):
    """Render frames from given camera poses."""
    import torch

    W, H = int(transforms["w"]), int(transforms["h"])
    fx, fy = float(transforms["fl_x"]), float(transforms["fl_y"])
    cx, cy = float(transforms["cx"]), float(transforms["cy"])

    ds = 4
    rW, rH = W // ds, H // ds
    fx_r, fy_r, cx_r, cy_r = fx/ds, fy/ds, cx/ds, cy/ds

    renders_dir = os.path.join(output_dir, "renders")
    os.makedirs(renders_dir, exist_ok=True)

    near, far, ns = 0.01, 1.0, 192
    rendered = []

    print(f"  Rendering {len(poses)} views at {rW}x{rH}...")

    with torch.no_grad():
        for vi, T in enumerate(poses):
            T = torch.tensor(T, dtype=torch.float32, device=device)
            j, i = torch.meshgrid(
                torch.arange(rH, device=device, dtype=torch.float32),
                torch.arange(rW, device=device, dtype=torch.float32), indexing="ij")
            dirs = torch.stack([(i-cx_r)/fx_r, (j-cy_r)/fy_r, -torch.ones_like(i)], -1)
            R = T[:3, :3]
            rd = dirs @ R.T
            rd = rd / (rd.norm(dim=-1, keepdim=True)+1e-8)
            ro = T[:3, 3].expand_as(rd).reshape(-1, 3)
            rd = rd.reshape(-1, 3)

            chunk = 8192
            rgb_parts = []
            for ci in range(0, ro.shape[0], chunk):
                r_o, r_d = ro[ci:ci+chunk], rd[ci:ci+chunk]
                t_vals = torch.linspace(near, far, ns, device=device)
                pts = r_o[:, None, :] + r_d[:, None, :] * t_vals[None, :, None]
                flat = ((pts.reshape(-1, 3) + aabb/2) / aabb).clamp(0.0, 1.0)
                raw = model(flat.float()).reshape(-1, ns, 4)
                rgb = torch.sigmoid(raw[..., :3])
                sigma = torch.relu(raw[..., 3])
                deltas = torch.cat([t_vals[1:]-t_vals[:-1], torch.tensor([1e10], device=device)])
                alpha = 1 - torch.exp(-sigma * deltas[None, :])
                Tr = torch.cumprod(1-alpha+1e-10, -1)
                Tr = torch.cat([torch.ones(Tr.shape[0], 1, device=device), Tr[:, :-1]], -1)
                rgb_parts.append((alpha * Tr)[..., None] * rgb)

            rgb_full = torch.cat([c.sum(1) for c in rgb_parts], 0).reshape(rH, rW, 3)
            img = (rgb_full.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            fname = f"render_{vi:04d}.png"
            cv2.imwrite(os.path.join(renders_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rendered.append(fname)

            if (vi+1) % 10 == 0:
                print(f"    Rendered {vi+1}/{len(poses)}")

    # Compile video
    if len(rendered) > 1:
        sample = cv2.imread(os.path.join(renders_dir, rendered[0]))
        h, w = sample.shape[:2]
        vid_path = os.path.join(output_dir, "novel_views.mp4")
        writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for fn in rendered:
            writer.write(cv2.imread(os.path.join(renders_dir, fn)))
        writer.release()
        print(f"  Video: {vid_path}")

    print(f"  {len(rendered)} frames saved to {renders_dir}/")
    return rendered


# ═══════════════════════════════════════════════
#  3D RECONSTRUCTION (Point Cloud)
# ═══════════════════════════════════════════════

def reconstruct_3d(model, aabb, output_dir, device, resolution=128, density_threshold=10.0):
    """
    Extract 3D point cloud from NeRF by querying density on a voxel grid.

    Outputs:
        point_cloud.ply — colored point cloud
    """
    import torch

    os.makedirs(output_dir, exist_ok=True)
    print(f"  Sampling {resolution}^3 voxel grid...")

    # Create 3D grid in [0, 1] (normalized by AABB)
    coords = torch.linspace(0.05, 0.95, resolution)
    x, y, z = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = torch.stack([x, y, z], dim=-1).reshape(-1, 3).to(device)

    # Query model in chunks
    chunk = 65536
    all_rgb = []
    all_sigma = []

    with torch.no_grad():
        for ci in range(0, grid_pts.shape[0], chunk):
            pts = grid_pts[ci:ci+chunk]
            raw = model(pts.float())
            all_rgb.append(torch.sigmoid(raw[:, :3]).cpu())
            all_sigma.append(torch.relu(raw[:, 3]).cpu())

    rgb = torch.cat(all_rgb, 0).numpy()
    sigma = torch.cat(all_sigma, 0).numpy()

    # Filter by density
    mask = sigma > density_threshold
    n_pts = mask.sum()
    print(f"  Points above threshold ({density_threshold}): {n_pts}")

    if n_pts == 0:
        print("  [WARN] No points found. Try lowering --density_threshold")
        return None

    # Convert back to world coordinates
    pts_norm = grid_pts.cpu().numpy()[mask]
    pts_world = pts_norm * aabb - aabb / 2  # un-normalize
    colors = (rgb[mask] * 255).astype(np.uint8)

    # Write PLY
    ply_path = os.path.join(output_dir, "point_cloud.ply")
    with open(ply_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_pts}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for pt, col in zip(pts_world, colors):
            f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} {col[0]} {col[1]} {col[2]}\n")

    print(f"  Point cloud: {ply_path} ({n_pts} points)")

    # Try marching cubes for mesh
    try:
        from skimage.measure import marching_cubes
        sigma_grid = sigma.reshape(resolution, resolution, resolution)
        verts, faces, normals, _ = marching_cubes(sigma_grid, level=density_threshold)
        # Scale vertices to world coords
        verts = verts / resolution * aabb - aabb / 2

        mesh_path = os.path.join(output_dir, "mesh.ply")
        with open(mesh_path, "w") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v in verts:
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        print(f"  Mesh (PLY): {mesh_path} ({len(verts)} verts, {len(faces)} faces)")

        # STL export (binary)
        stl_path = os.path.join(output_dir, "mesh.stl")
        import struct
        with open(stl_path, "wb") as f:
            f.write(b"\x00" * 80)                          # header
            f.write(struct.pack("<I", len(faces)))          # face count
            for face in faces:
                v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                n = normals[face[0]] if normals is not None else np.zeros(3)
                f.write(struct.pack("<3f", *n))
                f.write(struct.pack("<3f", *v0))
                f.write(struct.pack("<3f", *v1))
                f.write(struct.pack("<3f", *v2))
                f.write(struct.pack("<H", 0))               # attribute byte count
        print(f"  Mesh (STL): {stl_path} ({len(faces)} faces)")
    except ImportError:
        print("  [INFO] Install scikit-image for mesh extraction: pip install scikit-image")

    return ply_path


# ═══════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="NeRF Inference")
    sub = parser.add_subparsers(dest="command")

    # View synthesis
    v = sub.add_parser("view", help="Render novel views")
    v.add_argument("--model", required=True, help="Model directory")
    v.add_argument("--transforms", required=True, help="transforms.json path")
    v.add_argument("--output", default="data/renders")
    v.add_argument("--mode", default="spiral", choices=["spiral", "single", "swing"])
    v.add_argument("--num_views", type=int, default=120)
    v.add_argument("--angle", type=float, default=0, help="Azimuth for single view (deg)")
    v.add_argument("--elevation", type=float, default=0, help="Elevation for single view (deg)")
    v.add_argument("--swing_range", type=float, default=5.0,
                   help="Half-angle for swing mode in degrees (default: 5.0)")

    # 3D reconstruction
    r = sub.add_parser("reconstruct", help="Extract 3D point cloud / mesh")
    r.add_argument("--model", required=True)
    r.add_argument("--transforms", required=True)
    r.add_argument("--output", default="data/reconstruction")
    r.add_argument("--resolution", type=int, default=128, help="Voxel grid resolution")
    r.add_argument("--density_threshold", type=float, default=10.0)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.transforms) as f:
        transforms = json.load(f)

    model, aabb = load_model(args.model, transforms, device)

    if args.command == "view":
        os.makedirs(args.output, exist_ok=True)
        if args.mode == "spiral":
            poses = spiral_trajectory(transforms, n_frames=args.num_views)
        elif args.mode == "swing":
            poses = swing_trajectory(transforms, n_frames=args.num_views,
                                     angle_range=args.swing_range)
        else:
            poses = single_view_pose(transforms, args.angle, args.elevation)
        render_views(model, aabb, transforms, poses, args.output, device)

    elif args.command == "reconstruct":
        reconstruct_3d(model, aabb, args.output, device,
                       resolution=args.resolution,
                       density_threshold=args.density_threshold)


if __name__ == "__main__":
    main()
