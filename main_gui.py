"""
NeRF Pipeline GUI
==================
All-in-one interface: capture dataset, train NeRF, reconstruct 3-D, render views.

Layout
------
  Left  — live camera feed (1024×768)
  Right — vertical panel (320 px):
    ┌ DATASET ─────────────────────────────┐
    │  [Capture Frame]  [Save Frame]        │
    │  [Finalize Dataset]   N frames saved  │
    └───────────────────────────────────────┘
    ┌ PIPELINE ─────────────────────────────┐
    │  Steps: [10000]  [Train NeRF]         │
    │  [3-D Reconstruct]                    │
    └───────────────────────────────────────┘
    ┌ VIEW SYNTHESIS ────────────────────────┐
    │  Az: [0]  El: [0]                      │
    │  [Spiral Video]   [Single Angle]       │
    └────────────────────────────────────────┘
    ┌ LOG ───────────────────────────────────┐
    │  (scrollable output)                   │
    └────────────────────────────────────────┘

Usage
-----
    python main_gui.py
    python main_gui.py --session test_gig2 --steps 10000
"""

import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox, scrolledtext

try:
    from PIL import Image, ImageTk
except ImportError:
    print("Pillow required:  pip install Pillow")
    sys.exit(1)

# Make sure the package root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.basler_camera import BaslerCamera, load_intrinsics
from utils.aruco_pose import (
    ArucoDetector, FisheyeUndistorter,
    NGPDatasetWriter, cam_marker_to_ngp, invert_pose,
)
from utils.reconstruction import reconstruct_3d
from utils.view_synthesis import render_spiral, render_single_angle


# ─── session / folder config ───────────────────────────────────────────────────
PATHS = {
    "data_root":   "data",
    "session":     "test_gig2",        # ← change to switch sessions
    "images_dir":  "images",
    "transforms":  "transforms.json",
    "model_dir":   "model",
    "recon_dir":   "reconstruction",
    "renders_dir": "renders",
}
PATHS["output"]      = f"{PATHS['data_root']}/{PATHS['session']}"
PATHS["model_path"]  = f"{PATHS['output']}/{PATHS['model_dir']}"
PATHS["recon_path"]  = f"{PATHS['output']}/{PATHS['recon_dir']}"
PATHS["render_path"] = f"{PATHS['output']}/{PATHS['renders_dir']}"
PATHS["tf_path"]     = f"{PATHS['output']}/{PATHS['transforms']}"
# ──────────────────────────────────────────────────────────────────────────────

# ─── colour theme ──────────────────────────────────────────────────────────────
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
BTN_ORG  = "#f97316"
BTN_PUR  = "#a855f7"
BTN_CYN  = "#06b6d4"
# ──────────────────────────────────────────────────────────────────────────────


def _section_label(parent, text):
    """Styled section header."""
    tk.Label(parent, text=text, bg=PANEL, fg=ACCENT,
             font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(12, 4))
    tk.Frame(parent, bg=ACCENT, height=1).pack(fill=tk.X, pady=(0, 8))


def _btn(parent, text, color, command, state=tk.NORMAL):
    """Styled button helper."""
    b = tk.Button(
        parent, text=text,
        bg=color, fg="white", relief="flat", bd=0,
        padx=0, pady=10, font=("Segoe UI", 10, "bold"),
        activebackground=color, activeforeground="white",
        cursor="hand2", state=state, command=command)
    b.pack(fill=tk.X, pady=(0, 6))
    return b


class PipelineGUI:
    DISP_W = 1024
    DISP_H = 768

    def __init__(self, root: tk.Tk, args):
        self.root  = root
        self.args  = args
        self._run  = True
        self._latest = None        # (raw, vis, det) — live frame
        self._frozen = None        # (raw, vis, det) — frozen after Capture
        self._q    = queue.Queue(maxsize=2)
        self._log_q = queue.Queue()   # for background-thread log messages

        self.root.title("NeRF Pipeline")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── prepare dataset folder ───────────────────────────────────────────
        images_dir = os.path.join(args.output, "images")
        tf_path    = os.path.join(args.output, "transforms.json")
        if os.path.isdir(images_dir):
            shutil.rmtree(images_dir)
        if os.path.isfile(tf_path):
            os.remove(tf_path)
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(args.output, exist_ok=True)

        # ── pipeline objects ─────────────────────────────────────────────────
        K, D, img_w, img_h = load_intrinsics(args.intrinsics)
        self.K      = K
        self.D      = D
        self.aruco  = ArucoDetector(K, D, args.marker_size,
                                    fisheye=True, target_id=99)
        self.undist  = FisheyeUndistorter(K, D, img_w, img_h)
        self.dataset = NGPDatasetWriter(args.output, self.undist.K_new,
                                        img_w, img_h)

        self._build_ui()
        self._open_camera()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self._poll_log()
        self._schedule_refresh()

    # ═══════════════════════════════════════════════════════════════════════════
    #  BUILD UI
    # ═══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill=tk.BOTH, expand=True)

        # ── left: video canvas ───────────────────────────────────────────────
        self._canvas = tk.Canvas(main, width=self.DISP_W, height=self.DISP_H,
                                 bg="black", highlightthickness=0)
        self._canvas.pack(side=tk.LEFT)

        tk.Frame(main, bg=ACCENT, width=2).pack(side=tk.LEFT, fill=tk.Y)

        # ── right: scrollable panel ──────────────────────────────────────────
        right_outer = tk.Frame(main, bg=PANEL, width=320)
        right_outer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right_outer.pack_propagate(False)

        # Scrollable inner panel
        canvas_r = tk.Canvas(right_outer, bg=PANEL,
                              highlightthickness=0, width=300)
        vsb = tk.Scrollbar(right_outer, orient="vertical",
                           command=canvas_r.yview)
        canvas_r.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right = tk.Frame(canvas_r, bg=PANEL, padx=16, pady=16)
        canvas_r.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>",
                   lambda e: canvas_r.configure(
                       scrollregion=canvas_r.bbox("all")))

        tk.Label(right, text="NeRF Pipeline", bg=PANEL, fg=FG,
                 font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 4))
        tk.Label(right, text=f"Session: {self.args.session}",
                 bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 10))

        # ── DATASET ──────────────────────────────────────────────────────────
        _section_label(right, "DATASET")

        self._capture_btn = _btn(right, "Capture Frame", BTN_BLUE,
                                 self._do_capture)
        self._save_btn    = _btn(right, "Save Frame",    BTN_GRN,
                                 self._do_save, state=tk.DISABLED)
        self._final_btn   = _btn(right, "Finalize Dataset", BTN_DRK,
                                 self._do_finalize)

        # marker status card
        card = tk.Frame(right, bg=CARD, padx=10, pady=10)
        card.pack(fill=tk.X, pady=(0, 6))
        self._marker_var = tk.StringVar(value="Live feed")
        self._marker_lbl = tk.Label(card, textvariable=self._marker_var,
                                    bg=CARD, fg=MUTED,
                                    font=("Segoe UI", 9, "bold"),
                                    wraplength=250, justify=tk.LEFT)
        self._marker_lbl.pack(anchor="w")
        self._depth_var  = tk.StringVar(value="")
        tk.Label(card, textvariable=self._depth_var,
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        self._pose_var   = tk.StringVar(value="")
        tk.Label(card, textvariable=self._pose_var,
                 bg=CARD, fg="#7dd3fc", font=("Courier New", 7),
                 justify=tk.LEFT).pack(anchor="w")

        self._count_var = tk.StringVar(value="0 frames saved")
        tk.Label(right, textvariable=self._count_var, bg=PANEL, fg=GREEN,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 0))

        # ── PIPELINE ─────────────────────────────────────────────────────────
        _section_label(right, "PIPELINE")

        steps_row = tk.Frame(right, bg=PANEL)
        steps_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(steps_row, text="Steps:", bg=PANEL, fg=FG,
                 font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._steps_var = tk.StringVar(value=str(self.args.steps))
        tk.Entry(steps_row, textvariable=self._steps_var, width=8,
                 bg=CARD, fg=FG, insertbackground=FG,
                 relief="flat", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=6)

        self._train_btn  = _btn(right, "Train NeRF",       BTN_ORG,
                                self._do_train)
        self._recon_btn  = _btn(right, "3-D Reconstruct",  BTN_PUR,
                                self._do_reconstruct)

        self._train_status = tk.StringVar(value="")
        tk.Label(right, textvariable=self._train_status,
                 bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8), wraplength=270,
                 justify=tk.LEFT).pack(anchor="w", pady=(0, 4))

        # ── VIEW SYNTHESIS ───────────────────────────────────────────────────
        _section_label(right, "VIEW SYNTHESIS")

        angle_row = tk.Frame(right, bg=PANEL)
        angle_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(angle_row, text="Az:", bg=PANEL, fg=FG,
                 font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self._az_var = tk.StringVar(value="0")
        tk.Entry(angle_row, textvariable=self._az_var, width=5,
                 bg=CARD, fg=FG, insertbackground=FG,
                 relief="flat", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=4)
        tk.Label(angle_row, text="El:", bg=PANEL, fg=FG,
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(6, 0))
        self._el_var = tk.StringVar(value="0")
        tk.Entry(angle_row, textvariable=self._el_var, width=5,
                 bg=CARD, fg=FG, insertbackground=FG,
                 relief="flat", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=4)

        self._spiral_btn = _btn(right, "Spiral Video (120 frames)", BTN_CYN,
                                self._do_spiral)
        self._angle_btn  = _btn(right, "Single Angle View", BTN_CYN,
                                self._do_single_angle)

        self._view_status = tk.StringVar(value="")
        tk.Label(right, textvariable=self._view_status,
                 bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8), wraplength=270,
                 justify=tk.LEFT).pack(anchor="w", pady=(0, 4))

        # ── LOG ──────────────────────────────────────────────────────────────
        _section_label(right, "LOG")
        self._log_box = scrolledtext.ScrolledText(
            right, height=14, bg="#0d1117", fg="#c9d1d9",
            font=("Courier New", 8), relief="flat",
            wrap=tk.WORD, state=tk.DISABLED)
        self._log_box.pack(fill=tk.X)

    # ═══════════════════════════════════════════════════════════════════════════
    #  LOG
    # ═══════════════════════════════════════════════════════════════════════════

    def _log(self, msg):
        """Append a message to the log box (call from any thread)."""
        self._log_q.put(str(msg))

    def _poll_log(self):
        try:
            while True:
                msg = self._log_q.get_nowait()
                self._log_box.config(state=tk.NORMAL)
                self._log_box.insert(tk.END, msg + "\n")
                self._log_box.see(tk.END)
                self._log_box.config(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log)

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
                f"{msg}\n\nPlug in the Basler camera, then click Retry.")
            if not retry:
                self.root.destroy()
                sys.exit(0)
        self.cam.apply_arthroscope_preset()
        self.cam.start_grabbing()

    def _camera_loop(self):
        while self._run:
            ok, raw = self.cam.grab(timeout_ms=500)
            if not ok or raw is None:
                continue

            dets, corners_list, ids = self.aruco.detect(raw)
            det = dets[0] if dets else None

            vis = raw.copy()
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
                label = (f"Marker #{det['id']}  depth={depth:.3f}m  "
                         f"pos=[{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}]")
                cv2.putText(vis, label, (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (80, 255, 80), 2, cv2.LINE_AA)
            else:
                cv2.putText(vis, "No ArUco marker detected", (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (80, 80, 255), 2, cv2.LINE_AA)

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
        if not self._run:
            return
        try:
            self._latest = self._q.get_nowait()
        except queue.Empty:
            pass

        display = self._frozen if self._frozen is not None else self._latest
        if display is not None:
            self._draw_frame(display[1])

        self._schedule_refresh()

    def _draw_frame(self, vis: np.ndarray):
        h, w   = vis.shape[:2]
        scale  = min(self.DISP_W / w, self.DISP_H / h)
        dw, dh = int(w * scale), int(h * scale)
        disp   = cv2.resize(vis, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb    = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._canvas.config(width=dw, height=dh)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)

    # ═══════════════════════════════════════════════════════════════════════════
    #  DATASET ACTIONS
    # ═══════════════════════════════════════════════════════════════════════════

    def _do_capture(self):
        if self._latest is None:
            return
        raw, vis, det = self._latest
        self._frozen = (raw, vis, det)

        if det is not None:
            depth = float(np.linalg.norm(det["tvec"].flatten()))
            T_ngp = cam_marker_to_ngp(det["T_cam_marker"])
            pos   = T_ngp[:3, 3]
            self._marker_var.set(f"Marker #{det['id']} detected — ready to save")
            self._marker_lbl.config(fg=GREEN)
            self._depth_var.set(f"Depth: {depth:.4f} m")
            self._pose_var.set(
                f"[{T_ngp[0,0]:+.3f} {T_ngp[0,1]:+.3f} "
                f"{T_ngp[0,2]:+.3f} {T_ngp[0,3]:+.3f}]\n"
                f"[{T_ngp[1,0]:+.3f} {T_ngp[1,1]:+.3f} "
                f"{T_ngp[1,2]:+.3f} {T_ngp[1,3]:+.3f}]\n"
                f"[{T_ngp[2,0]:+.3f} {T_ngp[2,1]:+.3f} "
                f"{T_ngp[2,2]:+.3f} {T_ngp[2,3]:+.3f}]\n"
                f"[ 0.000  0.000  0.000  1.000]"
            )
            self._save_btn.config(state=tk.NORMAL)
        else:
            self._marker_var.set("No marker — cannot save")
            self._marker_lbl.config(fg=RED)
            self._depth_var.set("")
            self._pose_var.set("")
            self._save_btn.config(state=tk.DISABLED)

    def _do_save(self):
        if self._frozen is None:
            return
        raw, vis, det = self._frozen
        if det is None:
            return
        T_ngp      = cam_marker_to_ngp(det["T_cam_marker"])
        img_undist = self.undist.undistort(raw)
        n          = self.dataset.add_frame(img_undist, T_ngp,
                                            marker_id=det["id"])
        depth = float(np.linalg.norm(det["tvec"].flatten()))
        msg   = f"[SAVED {n:3d}]  marker#{det['id']}  depth={depth:.4f}m"
        print(msg)
        self._log(msg)
        self._count_var.set(f"{self.dataset.count} frame(s) saved")
        self._frozen = None
        self._save_btn.config(state=tk.DISABLED)
        self._marker_var.set("Saved — live feed resumed")
        self._marker_lbl.config(fg=YELLOW)
        self._depth_var.set("")
        self._pose_var.set("")

    def _do_finalize(self):
        if self.dataset.count == 0:
            messagebox.showinfo("No Data", "No frames saved yet.")
            return
        tf_path  = self.dataset.save()
        ok_v, rep = self.dataset.validate()
        self._log(f"Dataset saved: {tf_path}")
        self._log(rep)
        messagebox.showinfo("Dataset Saved",
                            f"Saved {self.dataset.count} frames\n\n{rep}\n\n{tf_path}")

    # ═══════════════════════════════════════════════════════════════════════════
    #  PIPELINE ACTIONS  (run in background threads)
    # ═══════════════════════════════════════════════════════════════════════════

    def _set_pipeline_busy(self, busy: bool):
        state = tk.DISABLED if busy else tk.NORMAL
        for b in (self._train_btn, self._recon_btn,
                  self._spiral_btn, self._angle_btn):
            b.config(state=state)

    # ── Train ──────────────────────────────────────────────────────────────────

    def _do_train(self):
        tf_path = os.path.join(self.args.output, "transforms.json")
        if not os.path.exists(tf_path):
            messagebox.showerror("Missing Dataset",
                                 f"transforms.json not found.\n"
                                 f"Capture and finalize a dataset first.\n{tf_path}")
            return
        try:
            steps = int(self._steps_var.get())
        except ValueError:
            steps = 10000

        self._set_pipeline_busy(True)
        self._train_status.set("Training...")
        self._log(f"=== Train NeRF  steps={steps} ===")

        def run():
            train_script = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "training", "train.py")
            model_out = os.path.join(self.args.output, "model")
            os.makedirs(model_out, exist_ok=True)
            cmd = [
                sys.executable, train_script,
                "--data",    self.args.output,
                "--output",  model_out,
                "--steps",   str(steps),
                "--backend", "torch",
            ]
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                    cwd=os.path.dirname(os.path.abspath(__file__)))
                for line in proc.stdout:
                    line = line.rstrip()
                    if line:
                        self._log(line)
                proc.wait()
                status = "Training complete." if proc.returncode == 0 \
                         else f"Training failed (code {proc.returncode})."
            except Exception as e:
                status = f"Training error: {e}"
            self._log(status)
            self.root.after(0, lambda: (
                self._train_status.set(status),
                self._set_pipeline_busy(False),
            ))

        threading.Thread(target=run, daemon=True).start()

    # ── 3-D Reconstruct ────────────────────────────────────────────────────────

    def _do_reconstruct(self):
        tf_path    = os.path.join(self.args.output, "transforms.json")
        model_path = os.path.join(self.args.output, "model")
        if not os.path.exists(tf_path):
            messagebox.showerror("Missing Dataset", f"transforms.json not found.\n{tf_path}")
            return
        if not os.path.exists(os.path.join(model_path, "model_final.pt")):
            messagebox.showerror("No Model", "Train a NeRF model first.")
            return

        self._set_pipeline_busy(True)
        self._train_status.set("Reconstructing...")
        self._log("=== 3-D Reconstruction ===")

        def run():
            recon_out = os.path.join(self.args.output, "reconstruction")
            try:
                result = reconstruct_3d(
                    model_dir=model_path,
                    transforms_path=tf_path,
                    output_dir=recon_out,
                    log_cb=self._log,
                )
                status = ("Reconstruction complete.\n"
                          + "\n".join(f"  {k}: {v}"
                                      for k, v in result.items()))
            except Exception as e:
                status = f"Reconstruction error: {e}"
            self._log(status)
            self.root.after(0, lambda: (
                self._train_status.set("Reconstruction done."),
                self._set_pipeline_busy(False),
            ))

        threading.Thread(target=run, daemon=True).start()

    # ── View Synthesis ─────────────────────────────────────────────────────────

    def _do_spiral(self):
        self._run_view_synthesis(mode="spiral")

    def _do_single_angle(self):
        self._run_view_synthesis(mode="single")

    def _run_view_synthesis(self, mode):
        tf_path    = os.path.join(self.args.output, "transforms.json")
        model_path = os.path.join(self.args.output, "model")
        if not os.path.exists(tf_path):
            messagebox.showerror("Missing Dataset", f"transforms.json not found.\n{tf_path}")
            return
        if not os.path.exists(os.path.join(model_path, "model_final.pt")):
            messagebox.showerror("No Model", "Train a NeRF model first.")
            return

        try:
            az = float(self._az_var.get())
            el = float(self._el_var.get())
        except ValueError:
            az, el = 0.0, 0.0

        self._set_pipeline_busy(True)
        self._view_status.set("Rendering...")
        self._log(f"=== View Synthesis  mode={mode}  az={az}  el={el} ===")

        def run():
            renders_out = os.path.join(self.args.output, "renders")
            os.makedirs(renders_out, exist_ok=True)
            try:
                if mode == "spiral":
                    vid = render_spiral(
                        model_dir=model_path,
                        transforms_path=tf_path,
                        output_dir=renders_out,
                        n_frames=120,
                        log_cb=self._log,
                    )
                else:
                    vid = render_single_angle(
                        model_dir=model_path,
                        transforms_path=tf_path,
                        output_dir=renders_out,
                        azimuth=az,
                        elevation=el,
                        log_cb=self._log,
                    )
                status = f"Render complete: {vid}" if vid else "Render complete."
            except Exception as e:
                status = f"Render error: {e}"
            self._log(status)
            self.root.after(0, lambda: (
                self._view_status.set(status),
                self._set_pipeline_busy(False),
            ))

        threading.Thread(target=run, daemon=True).start()

    # ═══════════════════════════════════════════════════════════════════════════
    #  CLEANUP
    # ═══════════════════════════════════════════════════════════════════════════

    def _on_close(self):
        self._run = False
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
    parser = argparse.ArgumentParser(description="NeRF Pipeline GUI")
    parser.add_argument("--session",     default=PATHS["session"],
                        help="Session subfolder under data/")
    parser.add_argument("--intrinsics",  default="configs/camera.json")
    parser.add_argument("--marker_size", type=float, default=0.006,
                        help="ArUco marker side in metres")
    parser.add_argument("--steps",       type=int,   default=10000,
                        help="Default training steps")
    args = parser.parse_args()

    # Derive output from session
    args.output = f"{PATHS['data_root']}/{args.session}"

    root = tk.Tk()
    PipelineGUI(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
