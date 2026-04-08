"""
NeRF Snapshot Capture GUI
==========================
Live camera feed.

Workflow:
  1. Click "Capture Frame"  → freezes the frame, runs ArUco detection, shows pose.
  2. Click "Save Frame"     → saves undistorted image + 4x4 transform to dataset.
  3. Click "Finalize"       → writes transforms.json for NeRF training.

Each saved image has its exact camera-to-world transform stored in transforms.json.

Output:
  <output>/images/          undistorted PNG frames
  <output>/transforms.json  Instant-NGP compatible dataset

Usage:
    python capture_gui.py
    python capture_gui.py --marker_size 0.006 --output data/dataset
"""

import argparse
import sys
import os
import shutil
import time
import threading
import queue

import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox

try:
    from PIL import Image, ImageTk
except ImportError:
    print("Pillow is required.  Run:  pip install Pillow")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.basler_camera import BaslerCamera, load_intrinsics
from utils.aruco_pose import (
    ArucoDetector, FisheyeUndistorter,
    NGPDatasetWriter, cam_marker_to_ngp, invert_pose,
)
from utils.mask_utils import detect_fov_circle, build_mask, apply_mask

# ─── mask config ──────────────────────────────────────────────────────────────
MASK_SHRINK_PX = 20   # pixels to erode inward from detected FOV edge
# ──────────────────────────────────────────────────────────────────────────────

# ─── folder config ────────────────────────────────────────────────────────────
PATHS = {
    "data_root":   "data",
    "session":     "test_gig3",        # ← change this to switch sessions
    "images_dir":  "images",
    "transforms":  "transforms.json",
}
PATHS["output"] = f"{PATHS['data_root']}/{PATHS['session']}"
# ──────────────────────────────────────────────────────────────────────────────

# ─── colours ──────────────────────────────────────────────────────────────────
BG       = "#1a1a2e"
PANEL    = "#16213e"
CARD     = "#0f3460"
ACCENT   = "#e94560"
GREEN    = "#4ade80"
RED      = "#f87171"
YELLOW   = "#fbbf24"
MUTED    = "#94a3b8"
FG       = "#e2e8f0"
BTN_BLUE = "#3b82f6"
BTN_GRN  = "#22c55e"
BTN_DRK  = "#334155"
# ──────────────────────────────────────────────────────────────────────────────


class CaptureGUI:
    DISP_W = 1024
    DISP_H = 768

    def __init__(self, root: tk.Tk, args):
        self.root     = root
        self.args     = args
        self._running = True
        self._latest  = None        # most recent live (raw, vis, det)
        self._frozen  = None        # (raw, vis, det) held after Capture
        self._q       = queue.Queue(maxsize=2)

        self.root.title("NeRF Capture")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── ensure output dirs exist (never clear existing data) ──────────────
        images_dir = os.path.join(args.output, "images")
        os.makedirs(images_dir, exist_ok=True)

        # ── pipeline objects ──────────────────────────────────────────────────
        K, D, img_w, img_h = load_intrinsics(args.intrinsics)
        print(f"Intrinsics: {img_w}x{img_h}  fx={K[0,0]:.2f}  fy={K[1,1]:.2f}")

        self.K       = K
        self.D       = D
        self.aruco   = ArucoDetector(K, D, args.marker_size, fisheye=True, target_id=86)
        self.undist  = FisheyeUndistorter(K, D, img_w, img_h)
        self.dataset = NGPDatasetWriter(args.output, self.undist.K_new, img_w, img_h)

        # Resume from existing transforms.json if present
        tf_path = os.path.join(args.output, "transforms.json")
        self._resume_count = 0
        if os.path.isfile(tf_path):
            self.dataset.load_existing(tf_path)
            self._resume_count = self.dataset.count
            print(f"Resuming — {self.dataset.count} existing frame(s) loaded.")

        # FOV mask — built from the first grabbed frame, then reused
        self._mask     = None   # uint8 (H, W)
        self._fov      = None   # (cx, cy, r) for debug

        self._build_ui()
        # Update frame counter after UI is built
        if self._resume_count:
            self._count_var.set(f"{self._resume_count} frame(s) saved")
        self._open_camera()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self._schedule_refresh()

    # ═══════════════════════════════════════════════════════════════════════════
    #  UI
    # ═══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        # ── main row: video left, panel right ─────────────────────────────────
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill=tk.BOTH, expand=True)

        # video canvas
        self._canvas = tk.Canvas(
            main, width=self.DISP_W, height=self.DISP_H,
            bg="black", highlightthickness=0)
        self._canvas.pack(side=tk.LEFT)

        # vertical separator
        tk.Frame(main, bg=ACCENT, width=2).pack(side=tk.LEFT, fill=tk.Y)

        # ── right panel ───────────────────────────────────────────────────────
        right = tk.Frame(main, bg=PANEL, padx=20, pady=20, width=280)
        right.pack(side=tk.LEFT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(right, text="NeRF Capture", bg=PANEL, fg=FG,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(0, 20))

        # buttons
        self._capture_btn = tk.Button(
            right, text="Capture Frame",
            bg=BTN_BLUE, fg="white", relief="flat", bd=0,
            padx=0, pady=12, font=("Segoe UI", 11, "bold"),
            activebackground="#2563eb", activeforeground="white",
            cursor="hand2", command=self._do_capture)
        self._capture_btn.pack(fill=tk.X, pady=(0, 10))

        self._save_btn = tk.Button(
            right, text="Save Frame",
            bg=BTN_GRN, fg="white", relief="flat", bd=0,
            padx=0, pady=12, font=("Segoe UI", 11, "bold"),
            activebackground="#16a34a", activeforeground="white",
            cursor="hand2", state=tk.DISABLED,
            command=self._do_save)
        self._save_btn.pack(fill=tk.X, pady=(0, 10))

        tk.Button(
            right, text="Finalize",
            bg=BTN_DRK, fg=FG, relief="flat", bd=0,
            padx=0, pady=10, font=("Segoe UI", 10),
            activebackground="#475569", activeforeground=FG,
            cursor="hand2", command=self._do_finalize
        ).pack(fill=tk.X, pady=(0, 10))

        tk.Button(
            right, text="Train NeRF",
            bg="#7c3aed", fg="white", relief="flat", bd=0,
            padx=0, pady=10, font=("Segoe UI", 10, "bold"),
            activebackground="#6d28d9", activeforeground="white",
            cursor="hand2", command=self._do_train
        ).pack(fill=tk.X, pady=(0, 20))

        tk.Frame(right, bg=ACCENT, height=1).pack(fill=tk.X, pady=(0, 14))

        # status card
        card = tk.Frame(right, bg=CARD, padx=12, pady=12)
        card.pack(fill=tk.X)

        self._marker_var = tk.StringVar(value="Live feed")
        self._marker_lbl = tk.Label(
            card, textvariable=self._marker_var,
            bg=CARD, fg=MUTED, font=("Segoe UI", 9, "bold"),
            wraplength=220, justify=tk.LEFT)
        self._marker_lbl.pack(anchor="w")

        self._depth_var = tk.StringVar(value="")
        tk.Label(card, textvariable=self._depth_var,
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 4))

        self._pose_var = tk.StringVar(value="")
        tk.Label(card, textvariable=self._pose_var,
                 bg=CARD, fg="#7dd3fc", font=("Courier New", 8),
                 justify=tk.LEFT).pack(anchor="w")

        tk.Frame(right, bg=BTN_DRK, height=1).pack(fill=tk.X, pady=(14, 8))

        self._count_var = tk.StringVar(value="0 frames saved")  # updated after dataset loads
        tk.Label(right, textvariable=self._count_var,
                 bg=PANEL, fg=GREEN, font=("Segoe UI", 10, "bold")).pack(anchor="w")

    # ═══════════════════════════════════════════════════════════════════════════
    #  CAMERA
    # ═══════════════════════════════════════════════════════════════════════════

    def _open_camera(self):
        self.cam = BaslerCamera()
        while True:
            ok, msg = self.cam.open()
            print(f"\n{msg}")
            if ok:
                break
            retry = messagebox.askretrycancel(
                "Camera Not Found",
                f"{msg}\n\nMake sure the Basler camera is plugged in, then click Retry.")
            if not retry:
                self.root.destroy()
                sys.exit(0)
        self.cam.apply_arthroscope_preset()
        self.cam.start_grabbing()

    def _camera_loop(self):
        """Background thread: grab → detect → mask → queue."""
        while self._running:
            ok, raw = self.cam.grab(timeout_ms=500)
            if not ok or raw is None:
                continue

            # Build FOV mask once from the first frame
            if self._mask is None:
                cx, cy, r = detect_fov_circle(raw)
                self._fov  = (cx, cy, r)
                self._mask = build_mask(raw.shape, cx, cy, r,
                                        shrink_px=MASK_SHRINK_PX)
                print(f"FOV mask: centre=({cx},{cy})  r={r}px  "
                      f"shrunk r={r - MASK_SHRINK_PX}px")

            dets, corners_list, ids = self.aruco.detect(raw)
            det = dets[0] if dets else None

            vis = apply_mask(raw, self._mask) if self._mask is not None else raw.copy()
            if det is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners_list, ids)
                try:
                    cv2.drawFrameAxes(
                        vis, self.K, self.D[:4],
                        det["rvec"], det["tvec"],
                        self.args.marker_size * 0.5)
                except Exception:
                    pass
                depth = float(np.linalg.norm(det["tvec"].flatten()))
                pos   = invert_pose(det["T_cam_marker"])[:3, 3]
                label = (f"Marker #{det['id']}   depth={depth:.3f}m   "
                         f"pos=[{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}]")
                cv2.putText(vis, label, (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 80), 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "No ArUco marker detected", (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 255), 2, cv2.LINE_AA)

            try:
                self._q.put_nowait((raw, vis, det))
            except queue.Full:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._q.put_nowait((raw, vis, det))
                except queue.Full:
                    pass

    # ═══════════════════════════════════════════════════════════════════════════
    #  DISPLAY REFRESH
    # ═══════════════════════════════════════════════════════════════════════════

    def _schedule_refresh(self):
        self.root.after(30, self._refresh)

    def _refresh(self):
        if not self._running:
            return

        # Always drain the queue to keep it fresh
        try:
            self._latest = self._q.get_nowait()
        except queue.Empty:
            pass

        # Show frozen frame if one is pending save, otherwise show live
        display = self._frozen if self._frozen is not None else self._latest
        if display is not None:
            self._draw_frame(display[1])   # index 1 = vis (annotated)

        self._schedule_refresh()

    def _draw_frame(self, vis: np.ndarray):
        h, w  = vis.shape[:2]
        scale = min(self.DISP_W / w, self.DISP_H / h)
        dw, dh = int(w * scale), int(h * scale)
        disp  = cv2.resize(vis, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb   = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._canvas.config(width=dw, height=dh)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)

    # ═══════════════════════════════════════════════════════════════════════════
    #  ACTIONS
    # ═══════════════════════════════════════════════════════════════════════════

    def _do_capture(self):
        """Freeze the current live frame and run ArUco detection."""
        if self._latest is None:
            return

        raw, vis, det = self._latest
        self._frozen = (raw, vis, det)   # freeze display

        if det is not None:
            depth = float(np.linalg.norm(det["tvec"].flatten()))
            T_ngp = cam_marker_to_ngp(det["T_cam_marker"])
            pos   = T_ngp[:3, 3]

            self._marker_var.set(f"Marker #{det['id']} detected  —  ready to save")
            self._marker_lbl.config(fg=GREEN)
            self._depth_var.set(f"Depth: {depth:.4f} m")
            self._pose_var.set(
                f"transform_matrix (4×4 OpenGL / Instant-NGP):\n"
                f"  [{T_ngp[0,0]:+.4f}  {T_ngp[0,1]:+.4f}  {T_ngp[0,2]:+.4f}  {T_ngp[0,3]:+.4f}]\n"
                f"  [{T_ngp[1,0]:+.4f}  {T_ngp[1,1]:+.4f}  {T_ngp[1,2]:+.4f}  {T_ngp[1,3]:+.4f}]\n"
                f"  [{T_ngp[2,0]:+.4f}  {T_ngp[2,1]:+.4f}  {T_ngp[2,2]:+.4f}  {T_ngp[2,3]:+.4f}]\n"
                f"  [ 0.0000   0.0000   0.0000   1.0000]"
            )
            self._save_btn.config(state=tk.NORMAL)
        else:
            self._marker_var.set("No marker detected  —  cannot save this frame")
            self._marker_lbl.config(fg=RED)
            self._depth_var.set("")
            self._pose_var.set("")
            self._save_btn.config(state=tk.DISABLED)

    def _do_save(self):
        """Save the frozen frame + its pose to the NeRF dataset."""
        if self._frozen is None:
            return
        raw, vis, det = self._frozen
        if det is None:
            return

        T_ngp      = cam_marker_to_ngp(det["T_cam_marker"])
        # Undistort the full raw fisheye frame directly — no masking before undistort.
        # balance=0 ensures the output rectangle contains only valid pixels (no black borders).
        # The undistorted K_new stored in transforms.json exactly describes this output image.
        img_undist = self.undist.undistort(raw)
        n          = self.dataset.add_frame(img_undist, T_ngp, marker_id=det["id"])

        depth = float(np.linalg.norm(det["tvec"].flatten()))
        print(f"  [SAVED {n:3d}]  marker#{det['id']}  depth={depth:.4f}m")

        self._count_var.set(f"{self.dataset.count} frame(s) saved")

        # Unfreeze — resume live feed
        self._frozen = None
        self._save_btn.config(state=tk.DISABLED)
        self._marker_var.set("Saved  —  live feed resumed")
        self._marker_lbl.config(fg=YELLOW)
        self._depth_var.set("")
        self._pose_var.set("")

    def _do_finalize(self):
        if self.dataset.count == 0:
            messagebox.showinfo("No Data", "No frames saved yet.")
            return
        tf_path   = self.dataset.save()
        ok_v, rep = self.dataset.validate()
        print(f"\n{'='*55}\n{rep}\nPath: {tf_path}\n{'='*55}")
        messagebox.showinfo("Dataset Saved",
                            f"Saved {self.dataset.count} frames\n\n{rep}\n\n{tf_path}")

    def _do_train(self):
        """Open a separate training window and launch NeRF training."""
        if self.dataset.count == 0:
            messagebox.showinfo("No Data", "No frames saved yet. Capture some frames first.")
            return

        # Finalize dataset first
        self.dataset.save()

        # ── Training window ───────────────────────────────────────────────────
        win = tk.Toplevel(self.root)
        win.title("NeRF Training")
        win.configure(bg=BG)
        win.geometry("720x500")
        win.resizable(True, True)

        tk.Label(win, text="NeRF Training", bg=BG, fg=FG,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=16, pady=(14, 4))

        info = tk.Label(win,
                        text=f"Dataset: {self.args.output}   |   Frames: {self.dataset.count}",
                        bg=BG, fg=MUTED, font=("Segoe UI", 9))
        info.pack(anchor="w", padx=16)

        # Steps control
        ctrl = tk.Frame(win, bg=BG)
        ctrl.pack(fill=tk.X, padx=16, pady=8)
        tk.Label(ctrl, text="Steps:", bg=BG, fg=FG,
                 font=("Segoe UI", 9)).pack(side=tk.LEFT)
        steps_var = tk.StringVar(value="10000")
        tk.Entry(ctrl, textvariable=steps_var, width=8,
                 bg=CARD, fg=FG, insertbackground=FG,
                 relief="flat", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=6)

        # Log area
        log_frame = tk.Frame(win, bg=CARD)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))
        log_box = tk.Text(log_frame, bg=CARD, fg=FG, font=("Courier New", 8),
                          state=tk.DISABLED, relief="flat", wrap=tk.WORD)
        scroll = tk.Scrollbar(log_frame, command=log_box.yview)
        log_box.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        log_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        status_var = tk.StringVar(value="Ready")
        tk.Label(win, textvariable=status_var, bg=BG, fg=YELLOW,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16)

        def _log(msg):
            log_box.configure(state=tk.NORMAL)
            log_box.insert(tk.END, msg + "\n")
            log_box.see(tk.END)
            log_box.configure(state=tk.DISABLED)

        def _run_training():
            import subprocess, sys as _sys
            steps = steps_var.get().strip()
            status_var.set("Training …")
            train_btn.config(state=tk.DISABLED)
            _log(f"Starting training: {self.args.output}  steps={steps}")

            script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "training", "train.py")
            cmd = [_sys.executable, script,
                   "--data", self.args.output,
                   "--steps", steps]
            _log(f"CMD: {' '.join(cmd)}\n")

            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                    cwd=os.path.dirname(os.path.abspath(__file__)))
                for line in proc.stdout:
                    win.after(0, _log, line.rstrip())
                proc.wait()
                if proc.returncode == 0:
                    win.after(0, status_var.set, "Training complete!")
                    win.after(0, _log, "\nDone.")
                else:
                    win.after(0, status_var.set, f"Failed (exit {proc.returncode})")
            except Exception as e:
                win.after(0, _log, f"Error: {e}")
                win.after(0, status_var.set, "Error")
            finally:
                win.after(0, train_btn.config, {"state": tk.NORMAL})

        train_btn = tk.Button(
            win, text="Start Training",
            bg="#7c3aed", fg="white", relief="flat", bd=0,
            padx=20, pady=10, font=("Segoe UI", 10, "bold"),
            activebackground="#6d28d9", cursor="hand2",
            command=lambda: threading.Thread(target=_run_training, daemon=True).start())
        train_btn.pack(pady=(0, 14))

    # ═══════════════════════════════════════════════════════════════════════════
    #  CLEANUP
    # ═══════════════════════════════════════════════════════════════════════════

    def _on_close(self):
        self._running = False
        time.sleep(0.15)
        if hasattr(self, "cam"):
            self.cam.close()
        if self.dataset.count > 0:
            tf_path = self.dataset.save()
            print(f"\nAuto-saved dataset: {tf_path}")
        self.root.destroy()


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="NeRF Snapshot Capture GUI")
    parser.add_argument("--intrinsics",    default="configs/camera.json")
    parser.add_argument("--output",        default=PATHS["output"])
    parser.add_argument("--marker_size",   type=float, default=0.006,
                        help="ArUco marker side in metres")
    parser.add_argument("--target_frames", type=int,   default=150)
    args = parser.parse_args()

    root = tk.Tk()
    CaptureGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
