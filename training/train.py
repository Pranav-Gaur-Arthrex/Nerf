"""
Instant-NGP Training
=====================
Train NeRF on ArUco-posed dataset.

Backends (auto-detected in order):
  1. pyngp   — NVIDIA instant-ngp Python bindings (fastest)
  2. nerfstudio — ns-train CLI
  3. torch   — PyTorch + tiny-cuda-nn hash encoding (fallback)

Usage:
    python training/train.py --data data/dataset
    python training/train.py --data data/dataset --steps 30000 --backend torch
"""

import argparse
import json
import os
import sys
import time
import shutil

import cv2
import numpy as np


def detect_backend(preferred=None):
    """Auto-detect available training backend."""
    if preferred and preferred != "auto":
        return preferred

    try:
        import pyngp
        return "pyngp"
    except ImportError:
        pass

    if shutil.which("ns-train"):
        return "nerfstudio"

    try:
        import torch
        return "torch"
    except ImportError:
        pass

    return None


def train_pyngp(data_dir, model_dir, steps):
    import pyngp as ngp
    tf_path = os.path.join(data_dir, "transforms.json")

    testbed = ngp.Testbed(ngp.TestbedMode.Nerf)
    testbed.load_training_data(tf_path)
    testbed.nerf.training.random_bg_color = True

    print(f"  Training {steps} steps...")
    t0 = time.time()
    for step in range(steps):
        testbed.frame()
        if (step + 1) % 2000 == 0:
            print(f"    Step {step+1}/{steps}  loss={testbed.loss:.6f}")

    snap = os.path.join(model_dir, "model.msgpack")
    testbed.save_snapshot(snap, False)
    print(f"  Done in {time.time()-t0:.1f}s → {snap}")
    return snap


def train_nerfstudio(data_dir, model_dir, steps):
    import subprocess
    cmd = ["ns-train", "instant-ngp", "--data", os.path.abspath(data_dir),
           "--output-dir", os.path.abspath(model_dir),
           "--max-num-iterations", str(steps)]
    print(f"  Running: {' '.join(cmd[:4])}...")
    subprocess.run(cmd)
    return model_dir


def train_torch(data_dir, model_dir, steps, batch_size, lr=1e-2, aabb_override=None,
                log2_hashmap_size=19, n_features_per_level=2, n_levels=16,
                n_neurons=64, n_hidden_layers=2, checkpoint_every=0):
    import torch
    import torch.nn as nn
    import math

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device:             {device}")
    print(f"  Steps:              {steps}")
    print(f"  Batch:              {batch_size}")
    print(f"  LR:                 {lr}")
    print(f"  log2_hashmap_size:  {log2_hashmap_size}")
    print(f"  n_features/level:   {n_features_per_level}")
    print(f"  n_levels:           {n_levels}")
    print(f"  n_neurons:          {n_neurons}")
    print(f"  n_hidden_layers:    {n_hidden_layers}")

    tf_path = os.path.join(data_dir, "transforms.json")
    with open(tf_path) as f:
        tf = json.load(f)

    W, H = int(tf["w"]), int(tf["h"])
    fx, fy = float(tf["fl_x"]), float(tf["fl_y"])
    cx, cy = float(tf["cx"]), float(tf["cy"])
    aabb = aabb_override if aabb_override is not None else tf.get("aabb_scale", 4)
    print(f"  AABB scale: {aabb}")

    ds = 4
    rW, rH = W // ds, H // ds
    fx_r, fy_r, cx_r, cy_r = fx / ds, fy / ds, cx / ds, cy / ds

    images, poses = [], []
    for fr in tf["frames"]:
        img = cv2.imread(os.path.join(data_dir, fr["file_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (rW, rH)).astype(np.float32) / 255.0
        images.append(torch.from_numpy(img))
        poses.append(torch.tensor(fr["transform_matrix"], dtype=torch.float32))

    images = torch.stack(images).to(device)
    poses  = torch.stack(poses).to(device)
    N = len(images)
    print(f"  Loaded {N} images at {rW}x{rH}\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    try:
        import tinycudann as tcnn
        print("  Encoding: tiny-cuda-nn HashGrid")
        model = tcnn.NetworkWithInputEncoding(
            n_input_dims=3, n_output_dims=4,
            encoding_config={
                "otype": "HashGrid", "n_levels": n_levels,
                "n_features_per_level": n_features_per_level,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": 16, "per_level_scale": 1.5,
            },
            network_config={
                "otype": "FullyFusedMLP", "activation": "ReLU",
                "output_activation": "None", "n_neurons": n_neurons,
                "n_hidden_layers": n_hidden_layers,
            },
        ).to(device)
    except ImportError:
        print("  Encoding: positional (tinycudann not found)")
        class PE(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("f", 2.0 ** torch.arange(10))
            def forward(self, x):
                o = [x]
                for fi in self.f:
                    o.extend([torch.sin(fi*x), torch.cos(fi*x)])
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

    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    warmup_steps = 5000

    def get_lr(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        return lr

    near, far, ns = 0.01, 1.0, 64

    LOG_INTERVAL = 500          # print every N steps
    BAR_WIDTH    = 30           # width of ASCII loss bar
    psnr_history = []
    best_psnr    = -float("inf")
    loss_min     = float("inf")
    loss_max     = 0.1          # initial scale for bar chart

    t0 = time.time()
    print(f"\n  {'Step':>7} {'Loss':>10} {'PSNR':>8} {'LR':>9} {'Time':>7}  Loss curve")
    print(f"  {'-'*7} {'-'*10} {'-'*8} {'-'*9} {'-'*7}  {'-'*BAR_WIDTH}")

    for step in range(steps):
        cur_lr = get_lr(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx  = torch.randint(0, N, (1,)).item()
        pose = poses[idx]
        ri   = torch.randint(0, rH * rW, (batch_size,))
        j, i = (ri // rW).float(), (ri % rW).float()
        dirs = torch.stack([(i-cx_r)/fx_r, (j-cy_r)/fy_r, -torch.ones_like(i)], -1).to(device)
        R    = pose[:3, :3]
        rd   = dirs @ R.T
        rd   = rd / (rd.norm(dim=-1, keepdim=True) + 1e-8)
        ro   = pose[:3, 3].expand_as(rd)
        gt   = images[idx].reshape(-1, 3)[ri]

        t_vals = torch.linspace(near, far, ns, device=device)
        pts    = ro[:, None, :] + rd[:, None, :] * t_vals[None, :, None]
        flat   = ((pts.reshape(-1, 3) + aabb / 2) / aabb).clamp(0.0, 1.0)
        raw    = model(flat.float()).reshape(-1, ns, 4)
        rgb, sigma = torch.sigmoid(raw[..., :3]), torch.relu(raw[..., 3])
        deltas = torch.cat([t_vals[1:]-t_vals[:-1], torch.tensor([1e10], device=device)])
        alpha  = 1 - torch.exp(-sigma * deltas[None, :])
        T      = torch.cumprod(1 - alpha + 1e-10, -1)
        T      = torch.cat([torch.ones(T.shape[0], 1, device=device), T[:, :-1]], -1)
        pred   = ((alpha * T)[..., None] * rgb).sum(1)

        loss = ((pred - gt)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (step + 1) % LOG_INTERVAL == 0:
            mse     = loss.item()
            psnr    = -10.0 * math.log10(max(mse, 1e-10))
            elapsed = time.time() - t0
            phase   = "warmup" if step < warmup_steps else "train "

            # ASCII bar: length proportional to loss (longer = worse)
            loss_max = max(loss_max, mse)
            loss_min = min(loss_min, mse)
            span     = max(loss_max - loss_min, 1e-8)
            bar_len  = int((mse - loss_min) / span * BAR_WIDTH)
            bar      = "#" * bar_len + "." * (BAR_WIDTH - bar_len)

            if psnr > best_psnr:
                best_psnr = psnr

            psnr_history.append((step + 1, psnr))
            print(f"  [{phase}] {step+1:>6}  {mse:>9.6f}  {psnr:>6.2f}dB"
                  f"  {cur_lr:.1e}  {elapsed:>5.0f}s  |{bar}|", flush=True)

            # Periodic checkpoint
            if checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
                ckpt_path = os.path.join(model_dir, f"checkpoint_{step+1:06d}.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"  [CKPT] Saved -> {ckpt_path}")

    # ── Save ──────────────────────────────────────────────────────────────────
    path = os.path.join(model_dir, "model_final.pt")
    torch.save(model.state_dict(), path)
    meta = {
        "backend": "torch", "steps": steps, "batch_size": batch_size,
        "lr": lr, "aabb_scale": aabb,
        "best_psnr": round(best_psnr, 3),
        "psnr_history": psnr_history,
        "arch": {
            "log2_hashmap_size":    log2_hashmap_size,
            "n_features_per_level": n_features_per_level,
            "n_levels":             n_levels,
            "n_neurons":            n_neurons,
            "n_hidden_layers":      n_hidden_layers,
        },
    }
    with open(os.path.join(model_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    elapsed = time.time() - t0
    print(f"\n  Best PSNR : {best_psnr:.2f} dB")
    print(f"  Done in   : {elapsed:.1f}s -> {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Train Instant-NGP")
    parser.add_argument("--data", required=True, help="Dataset dir with transforms.json")
    parser.add_argument("--output", default="data/model")
    parser.add_argument("--steps",   type=int,   default=25000)
    parser.add_argument("--batch",   type=int,   default=8192)
    parser.add_argument("--lr",      type=float, default=1e-2)
    parser.add_argument("--aabb",                  type=int,   default=None,
                        help="Override aabb_scale (default: read from transforms.json)")
    parser.add_argument("--checkpoint_every",       type=int,   default=0,
                        help="Save checkpoint every N steps (0 = disabled)")
    parser.add_argument("--log2_hashmap_size",     type=int,   default=19)
    parser.add_argument("--n_features_per_level",  type=int,   default=2)
    parser.add_argument("--n_levels",              type=int,   default=16)
    parser.add_argument("--n_neurons",             type=int,   default=64)
    parser.add_argument("--n_hidden_layers",       type=int,   default=2)
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "pyngp", "nerfstudio", "torch"])
    args = parser.parse_args()

    backend = detect_backend(args.backend)
    if backend is None:
        print("[ERROR] No backend found. Install: torch, tinycudann, pyngp, or nerfstudio")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    print(f"\nBackend: {backend}")
    print(f"Data:    {args.data}")
    print(f"Steps:   {args.steps}")

    if backend == "pyngp":
        train_pyngp(args.data, args.output, args.steps)
    elif backend == "nerfstudio":
        train_nerfstudio(args.data, args.output, args.steps)
    elif backend == "torch":
        train_torch(args.data, args.output, args.steps, args.batch,
                    lr=args.lr, aabb_override=args.aabb,
                    log2_hashmap_size=args.log2_hashmap_size,
                    n_features_per_level=args.n_features_per_level,
                    n_levels=args.n_levels,
                    n_neurons=args.n_neurons,
                    n_hidden_layers=args.n_hidden_layers,
                    checkpoint_every=args.checkpoint_every)


if __name__ == "__main__":
    main()
