"""
Camera Test Window
====================
Opens the Basler camera and shows a split window:
  LEFT  — raw (distorted) live feed with HUD
  RIGHT — fisheye-undistorted live feed

Controls:
  Q         — Quit
  E / D     — Increase / Decrease exposure by 2000 us
  Shift+E/D — Increase / Decrease exposure by 10000 us
  G / F     — Increase / Decrease gain by 1 dB
  +/-       — Increase / Decrease FPS by 5
  A         — Toggle auto-exposure + auto-gain
  Z         — Toggle center zoom (focus check)
  K         — Toggle focus peaking overlay
  H         — Toggle histogram stretch (enhance dark images)
  P         — Print full camera info to console

Usage:
    python camera_test.py
    python camera_test.py --intrinsics configs/camera.json
"""

import argparse
import sys
import os
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.basler_camera import BaslerCamera, load_intrinsics
from utils.aruco_pose import FisheyeUndistorter


def apply_clahe(frame):
    """Histogram-equalize each channel for better visibility in dark scenes."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def focus_peaking(frame, threshold=30, color=(0, 0, 255)):
    """Highlight high-frequency edges in red — indicates in-focus regions."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
    edges = cv2.convertScaleAbs(edges)
    _, mask = cv2.threshold(edges, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, kernel, iterations=1)
    out = frame.copy()
    out[mask > 0] = color
    return out


def draw_sharpness_bar(img, score, x, y, w=200, h=16):
    """Draw a colour-coded sharpness bar. Green = sharp, red = blurry."""
    # Typical arthroscope: <50 blurry, 50-200 ok, >200 sharp
    norm = min(score / 300.0, 1.0)
    filled = int(norm * w)
    colour = (0, int(255 * norm), int(255 * (1 - norm)))   # red → green
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + filled, y + h), colour, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (180, 180, 180), 1)
    label = f"Sharpness {score:.0f}"
    cv2.putText(img, label, (x + w + 6, y + h - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)


def main():
    parser = argparse.ArgumentParser(description="Basler Camera Test")
    parser.add_argument("--intrinsics", default="configs/camera.json",
                        help="Path to camera calibration JSON")
    args = parser.parse_args()

    print("=" * 50)
    print("  BASLER CAMERA TEST")
    print("=" * 50)

    # ── Load intrinsics & build undistortion maps ─────────────────────────────
    try:
        K, D, img_w, img_h = load_intrinsics(args.intrinsics)
        undist = FisheyeUndistorter(K, D, img_w, img_h)
        print(f"Intrinsics loaded: {img_w}x{img_h}  "
              f"fx={K[0,0]:.2f}  fy={K[1,1]:.2f}  "
              f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")
    except Exception as e:
        print(f"[WARN] Could not load intrinsics ({e}) — undistorted panel disabled")
        undist = None

    cam = BaslerCamera()

    print("\nSearching for cameras...")
    try:
        devices = cam.find_devices()
        if not devices:
            print("[FAIL] No Basler camera found. Check USB + Pylon drivers.")
            sys.exit(1)
        for d in devices:
            print(f"  Found: {d['model']} (SN: {d['serial']})")
    except Exception as e:
        print(f"[FAIL] {e}")
        sys.exit(1)

    ok, msg = cam.open()
    print(f"\n{msg}")
    if not ok:
        sys.exit(1)

    # Start with auto-exposure + auto-gain so the image is bright right away
    # cam.set_fps(10.0)
    # cam.set_auto_exposure("Continuous")
    # cam.set_auto_gain("Continuous", lower_limit=0.0, upper_limit=18.0)
    # cam.print_info()

    cam.start_grabbing()

    print("\n  Controls:")
    print("  Q=quit  E/D=exp+/-  Shift+E/D=exp±10k  G/F=gain+/-")
    print("  +/-=FPS  A=auto  Z=zoom  K=focus-peak  H=hist-stretch  P=info")
    print()

    auto_mode   = True
    zoom_mode   = False
    peak_mode   = False
    hist_mode   = False
    frame_times = []

    while True:
        t0 = time.time()
        ok, frame = cam.grab()
        dt = time.time() - t0

        if not ok or frame is None:
            time.sleep(0.01)
            continue

        frame_times.append(dt)
        if len(frame_times) > 30:
            frame_times.pop(0)
        actual_fps = 1.0 / np.mean(frame_times) if frame_times else 0

        h, w = frame.shape[:2]
        exp_info  = cam.get_exposure()
        gain_info = cam.get_gain()

        # ── Sharpness on full frame ──
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.Laplacian(gray, cv2.CV_64F).var()

        # ── Processing pipeline ──
        vis = frame.copy()
        if hist_mode:
            vis = apply_clahe(vis)
        if peak_mode:
            vis = focus_peaking(vis)

        # ── Centre zoom for focus check ──
        if zoom_mode:
            cx, cy  = w // 2, h // 2
            zw, zh  = w // 4, h // 4
            crop    = vis[cy - zh : cy + zh, cx - zw : cx + zw]
            scale   = min(960 / crop.shape[1], 720 / crop.shape[0])
            disp    = cv2.resize(crop, (int(crop.shape[1] * scale),
                                        int(crop.shape[0] * scale)))
            # Red border to indicate zoom
            cv2.rectangle(disp, (0, 0), (disp.shape[1]-1, disp.shape[0]-1),
                          (0, 60, 255), 3)
            cv2.putText(disp, "ZOOM (centre 50%)", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)
        else:
            scale = min(960 / w, 720 / h, 1.0)
            disp  = cv2.resize(vis, (int(w * scale), int(h * scale)))

        dw, dh = disp.shape[1], disp.shape[0]

        # ── HUD overlay ──
        flags = []
        if auto_mode:  flags.append("AUTO")
        if zoom_mode:  flags.append("ZOOM")
        if peak_mode:  flags.append("PEAK")
        if hist_mode:  flags.append("HIST")
        flag_str = "  ".join(flags) if flags else ""

        lines = [
            f"{w}x{h} | {actual_fps:.1f} FPS (set: {cam.get_fps():.0f})  {flag_str}",
            f"Exposure: {exp_info['exposure_us']:.0f} us  (auto: {exp_info.get('auto','N/A')})",
            f"Gain:     {gain_info['gain_db']:.1f} dB  (auto: {gain_info.get('auto','N/A')})",
            f"Format:   {cam.get_pixel_format()}",
        ]

        # Dark semi-transparent banner
        banner_h = len(lines) * 22 + 40
        overlay = disp.copy()
        cv2.rectangle(overlay, (0, 0), (dw, banner_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, disp, 0.55, 0, disp)

        y = 22
        for line in lines:
            cv2.putText(disp, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (0, 230, 0), 1, cv2.LINE_AA)
            y += 22

        draw_sharpness_bar(disp, blur, 10, y + 4)

        # Sharpness status text
        if blur < 50:
            status, sc = "BLURRY / OUT OF FOCUS", (0, 0, 255)
        elif blur < 150:
            status, sc = "SOFT — adjust focus", (0, 165, 255)
        else:
            status, sc = "SHARP", (0, 230, 0)
        cv2.putText(disp, status, (220, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, sc, 2, cv2.LINE_AA)

        cv2.putText(disp,
                    "Q=quit E/D=exp Shift+E/D=exp±10k G/F=gain +/-=FPS A=auto Z=zoom K=peak H=hist P=info",
                    (6, dh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        # ── Undistorted right panel ──────────────────────────────────────────
        if undist is not None:
            right_raw  = undist.undistort(frame)
            right_disp = cv2.resize(right_raw, (dw, dh), interpolation=cv2.INTER_LINEAR)

            # Label banner
            label_h = 28
            cv2.rectangle(right_disp, (0, 0), (dw, label_h), (0, 0, 0), -1)
            cv2.putText(right_disp, "UNDISTORTED",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1,
                        cv2.LINE_AA)

            # Add "DISTORTED" label to left panel to match
            cv2.rectangle(disp, (dw - 145, 0), (dw, label_h), (0, 0, 0), -1)
            cv2.putText(disp, "DISTORTED",
                        (dw - 138, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 1,
                        cv2.LINE_AA)

            # 2-pixel white divider
            divider = np.full((dh, 2, 3), 200, dtype=np.uint8)
            combined = np.concatenate([disp, divider, right_disp], axis=1)
        else:
            combined = disp

        cv2.imshow("Basler Camera Test", combined)

        # ── Key handling ──
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('e'):          # +2000 us
            cam.set_auto_exposure("Off")
            auto_mode = False
            new_exp = min(exp_info['exposure_us'] + 2000, exp_info['max_us'])
            cam.set_exposure(new_exp)
            print(f"  Exposure → {new_exp:.0f} us")

        elif key == ord('E'):          # +10000 us  (Shift+E)
            cam.set_auto_exposure("Off")
            auto_mode = False
            new_exp = min(exp_info['exposure_us'] + 10000, exp_info['max_us'])
            cam.set_exposure(new_exp)
            print(f"  Exposure → {new_exp:.0f} us")

        elif key == ord('d'):          # -2000 us
            cam.set_auto_exposure("Off")
            auto_mode = False
            new_exp = max(exp_info['exposure_us'] - 2000, exp_info['min_us'])
            cam.set_exposure(new_exp)
            print(f"  Exposure → {new_exp:.0f} us")

        elif key == ord('D'):          # -10000 us  (Shift+D)
            cam.set_auto_exposure("Off")
            auto_mode = False
            new_exp = max(exp_info['exposure_us'] - 10000, exp_info['min_us'])
            cam.set_exposure(new_exp)
            print(f"  Exposure → {new_exp:.0f} us")

        elif key == ord('g'):
            cam.set_auto_gain("Off", 0, 24)
            auto_mode = False
            new_gain = min(gain_info['gain_db'] + 1, gain_info['max_db'])
            cam.set_gain(new_gain)
            print(f"  Gain → {new_gain:.1f} dB")

        elif key == ord('f'):
            cam.set_auto_gain("Off", 0, 24)
            auto_mode = False
            new_gain = max(gain_info['gain_db'] - 1, gain_info['min_db'])
            cam.set_gain(new_gain)
            print(f"  Gain → {new_gain:.1f} dB")

        elif key == ord('+') or key == ord('='):
            new_fps = cam.get_fps() + 5
            cam.set_fps(new_fps)
            print(f"  FPS → {new_fps:.0f}")

        elif key == ord('-'):
            new_fps = max(cam.get_fps() - 5, 1)
            cam.set_fps(new_fps)
            print(f"  FPS → {new_fps:.0f}")

        elif key == ord('a'):
            auto_mode = not auto_mode
            if auto_mode:
                cam.set_auto_exposure("Continuous")
                cam.set_auto_gain("Continuous", lower_limit=0.0, upper_limit=18.0)
                print("  Auto exposure+gain ON")
            else:
                cam.set_auto_exposure("Off")
                cam.set_auto_gain("Off", 0, 24)
                print("  Auto OFF — manual mode")

        elif key == ord('z'):
            zoom_mode = not zoom_mode
            print(f"  Zoom: {'ON' if zoom_mode else 'OFF'}")

        elif key == ord('k'):
            peak_mode = not peak_mode
            print(f"  Focus peaking: {'ON' if peak_mode else 'OFF'}")

        elif key == ord('h'):
            hist_mode = not hist_mode
            print(f"  Histogram stretch: {'ON' if hist_mode else 'OFF'}")

        elif key == ord('p'):
            print()
            cam.print_info()
            print()

    cam.close()
    cv2.destroyAllWindows()
    print("\nCamera test done.")


if __name__ == "__main__":
    main()
