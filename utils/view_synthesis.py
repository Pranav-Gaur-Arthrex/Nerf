"""
View Synthesis utilities
=========================
Generate novel-view renders from a trained NeRF model.

Public API
----------
    spiral_trajectory(transforms, n_frames, n_turns, radius_scale) -> list[4x4]
    single_view_pose(transforms, azimuth_deg, elevation_deg, distance) -> list[4x4]
    render_views(model_dir, transforms_path, output_dir, poses, log_cb) -> str|None
    render_spiral(model_dir, transforms_path, output_dir, n_frames, log_cb) -> str|None
    render_single_angle(model_dir, transforms_path, output_dir, az, el, log_cb) -> str|None
"""

import json
import os

import cv2
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAJECTORY GENERATORS
# ═══════════════════════════════════════════════════════════════════════════════

def spiral_trajectory(transforms, n_frames=120, n_turns=2.0, radius_scale=0.5):
    """Generate a spiral camera path centred around the scene."""
    training_poses = [np.array(f["transform_matrix"]) for f in transforms["frames"]]
    positions = np.array([T[:3, 3] for T in training_poses])
    center    = positions.mean(axis=0)
    radius    = np.linalg.norm(positions - center, axis=1).mean() * radius_scale

    poses = []
    for i in range(n_frames):
        t     = i / n_frames
        theta = 2 * np.pi * n_turns * t
        h     = 0.03 * np.sin(2 * np.pi * t)

        cam    = center.copy()
        cam[0] += radius * np.cos(theta)
        cam[1] += radius * np.sin(theta)
        cam[2] += h

        fwd   = (center - cam)
        fwd  /= np.linalg.norm(fwd) + 1e-8
        right = np.cross(fwd, [0, 0, 1])
        right /= np.linalg.norm(right) + 1e-8
        up    = np.cross(right, fwd)

        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = right
        T[:3, 1] = up
        T[:3, 2] = -fwd
        T[:3, 3] = cam
        poses.append(T)

    return poses


def single_view_pose(transforms, azimuth_deg=0, elevation_deg=0, distance=None):
    """Generate one camera pose at a given azimuth / elevation."""
    training_poses = [np.array(f["transform_matrix"]) for f in transforms["frames"]]
    positions = np.array([T[:3, 3] for T in training_poses])
    center    = positions.mean(axis=0)

    if distance is None:
        distance = np.linalg.norm(positions - center, axis=1).mean()

    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)

    cam    = center.copy()
    cam[0] += distance * np.cos(el) * np.cos(az)
    cam[1] += distance * np.cos(el) * np.sin(az)
    cam[2] += distance * np.sin(el)

    fwd   = (center - cam)
    fwd  /= np.linalg.norm(fwd) + 1e-8
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right) + 1e-8
    up    = np.cross(right, fwd)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = up
    T[:3, 2] = -fwd
    T[:3, 3] = cam
    return [T]


# ═══════════════════════════════════════════════════════════════════════════════
#  RENDERER
# ═══════════════════════════════════════════════════════════════════════════════

def render_views(model_dir, transforms_path, output_dir, poses, log_cb=None):
    """
    Render frames from the given camera poses and write a MP4 video.

    Args:
        model_dir       : Directory containing model_final.pt.
        transforms_path : Path to transforms.json.
        output_dir      : Root output dir; renders saved to output_dir/renders/.
        poses           : List of 4x4 camera-to-world matrices.
        log_cb          : Optional callable(str) for progress messages.

    Returns:
        Path to novel_views.mp4 or None if only one frame was rendered.
    """
    import torch
    from .reconstruction import load_nerf_model

    def log(msg):
        print(msg)
        if log_cb:
            log_cb(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(transforms_path) as f:
        transforms = json.load(f)

    model, aabb = load_nerf_model(model_dir, transforms, device)

    W,  H  = int(transforms["w"]),   int(transforms["h"])
    fx, fy = float(transforms["fl_x"]), float(transforms["fl_y"])
    cx, cy = float(transforms["cx"]),   float(transforms["cy"])

    ds = 4
    rW, rH = W // ds, H // ds
    fx_r, fy_r, cx_r, cy_r = fx/ds, fy/ds, cx/ds, cy/ds

    renders_dir = os.path.join(output_dir, "renders")
    os.makedirs(renders_dir, exist_ok=True)

    near, far, ns = 0.01, 1.0, 192
    rendered = []

    log(f"Rendering {len(poses)} views at {rW}x{rH}...")

    with torch.no_grad():
        for vi, T in enumerate(poses):
            T_t = torch.tensor(T, dtype=torch.float32, device=device)
            j, i = torch.meshgrid(
                torch.arange(rH, device=device, dtype=torch.float32),
                torch.arange(rW, device=device, dtype=torch.float32),
                indexing="ij")
            dirs = torch.stack(
                [(i - cx_r)/fx_r, (j - cy_r)/fy_r, -torch.ones_like(i)], -1)
            R    = T_t[:3, :3]
            rd   = dirs @ R.T
            rd   = rd / (rd.norm(dim=-1, keepdim=True) + 1e-8)
            ro   = T_t[:3, 3].expand_as(rd).reshape(-1, 3)
            rd   = rd.reshape(-1, 3)

            chunk = 8192
            rgb_parts = []
            for ci in range(0, ro.shape[0], chunk):
                r_o, r_d = ro[ci:ci + chunk], rd[ci:ci + chunk]
                t_vals = torch.linspace(near, far, ns, device=device)
                pts    = r_o[:, None, :] + r_d[:, None, :] * t_vals[None, :, None]
                flat   = (pts.reshape(-1, 3) + aabb / 2) / aabb
                raw    = model(flat.float()).reshape(-1, ns, 4)
                rgb    = torch.sigmoid(raw[..., :3])
                sigma  = torch.relu(raw[..., 3])
                deltas = torch.cat([t_vals[1:] - t_vals[:-1],
                                    torch.tensor([1e10], device=device)])
                alpha  = 1 - torch.exp(-sigma * deltas[None, :])
                Tr     = torch.cumprod(1 - alpha + 1e-10, -1)
                Tr     = torch.cat([torch.ones(Tr.shape[0], 1, device=device),
                                    Tr[:, :-1]], -1)
                rgb_parts.append((alpha * Tr)[..., None] * rgb)

            rgb_full = torch.cat([c.sum(1) for c in rgb_parts], 0).reshape(rH, rW, 3)
            img      = (rgb_full.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            fname    = f"render_{vi:04d}.png"
            cv2.imwrite(os.path.join(renders_dir, fname),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rendered.append(fname)

            if (vi + 1) % 10 == 0:
                log(f"  Rendered {vi+1}/{len(poses)}")

    if len(rendered) > 1:
        sample = cv2.imread(os.path.join(renders_dir, rendered[0]))
        h, w   = sample.shape[:2]
        vid_path = os.path.join(output_dir, "novel_views.mp4")
        writer   = cv2.VideoWriter(
            vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for fn in rendered:
            writer.write(cv2.imread(os.path.join(renders_dir, fn)))
        writer.release()
        log(f"Video: {vid_path}")
        log(f"{len(rendered)} frames saved to {renders_dir}/")
        return vid_path

    log(f"{len(rendered)} frame(s) saved to {renders_dir}/")
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE WRAPPERS
# ═══════════════════════════════════════════════════════════════════════════════

def render_spiral(model_dir, transforms_path, output_dir,
                  n_frames=120, log_cb=None):
    """Render a full spiral fly-around and save as novel_views.mp4."""
    with open(transforms_path) as f:
        transforms = json.load(f)
    poses = spiral_trajectory(transforms, n_frames=n_frames)
    return render_views(model_dir, transforms_path, output_dir,
                        poses, log_cb=log_cb)


def render_single_angle(model_dir, transforms_path, output_dir,
                        azimuth=0, elevation=0, log_cb=None):
    """Render one frame from a custom azimuth / elevation."""
    with open(transforms_path) as f:
        transforms = json.load(f)
    poses = single_view_pose(transforms,
                             azimuth_deg=azimuth,
                             elevation_deg=elevation)
    return render_views(model_dir, transforms_path, output_dir,
                        poses, log_cb=log_cb)
