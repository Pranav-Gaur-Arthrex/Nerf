"""
calibrate_fisheye_charuco.py
============================
Arthroscope fisheye calibration using a ChArUco board.

Board parameters (fixed):
    dictionary   : DICT_4X4_100
    squares      : 6 x 6
    square_size  : 0.006 m
    marker_size  : 0.0042 m

Modes
-----
Capture + calibrate (recommended):
    python calibrate_fisheye_charuco.py --capture --images_dir data/calib_frames

    Live camera window opens.  Controls:
        SPACE       save current frame  (green overlay = board detected)
        D           toggle detection overlay on / off
        Q / ESC     stop capture and run calibration immediately

Calibrate only (existing frames):
    python calibrate_fisheye_charuco.py --images_dir data/calib_frames

Full options:
    python calibrate_fisheye_charuco.py --capture --images_dir data/calib_frames
        --output configs/camera.json --val_dir data/calib_validation

Calibration pipeline:
    1. Load PNG frames from --images_dir
    2. Apply HoughCircles mask to remove vignette on each frame
    3. Detect ChArUco corners on the masked grayscale image
    4. Reject frames with < 6 detected corners
    5. cv2.fisheye.calibrate  (RECOMPUTE_EXTRINSIC + FIX_SKEW + CHECK_COND)
    6. Save K, D, image_size, rms, per-frame reprojection errors to JSON
    7. Warn if overall RMS > 0.5 px
    8. Write per-frame validation images (green=detected, red=reprojected)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

# ── board constants (do not change without recapturing) ──────────────────────
BOARD_COLS   = 6        # squares along x
BOARD_ROWS   = 6        # squares along y
SQUARE_SIZE  = 0.006    # metres
MARKER_SIZE  = 0.0042   # metres
MIN_CORNERS  = 6        # reject frames with fewer detected corners
RMS_WARN_THR = 0.5      # pixels — print warning above this
# ─────────────────────────────────────────────────────────────────────────────


# =============================================================================
#  Circular FOV mask helpers  (shared by capture preview and calibration)
# =============================================================================

def _detect_circle(gray: np.ndarray) -> tuple[int, int, int]:
    """Return (cx, cy, radius) of the arthroscope FOV circle.

    Uses HoughCircles on the blurred image; falls back to a centred circle.
    """
    h, w    = gray.shape
    half    = min(h, w) / 2.0
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=half * 0.5,
        param1=50,
        param2=30,
        minRadius=int(half * 0.25),
        maxRadius=int(half * 0.55),
    )

    if circles is not None:
        cx_f, cy_f = w / 2.0, h / 2.0
        best = min(
            circles[0],
            key=lambda c: (c[0] - cx_f) ** 2 + (c[1] - cy_f) ** 2,
        )
        return int(round(best[0])), int(round(best[1])), int(round(best[2]))

    return w // 2, h // 2, int(half)


def _make_mask(shape: tuple, cx: int, cy: int, r: int, shrink: int = 15) -> np.ndarray:
    """uint8 binary mask: 255 inside the shrunk circle, 0 outside."""
    h, w  = shape[:2]
    mask  = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), max(1, r - shrink), 255, -1)
    return mask


# =============================================================================
#  Live capture
# =============================================================================

def _draw_capture_hud(
    vis:       np.ndarray,
    n_saved:   int,
    corners:   np.ndarray | None,
    n_corners: int,
    show_det:  bool,
) -> np.ndarray:
    """Overlay capture instructions and detection status on *vis* (in-place)."""
    h, w = vis.shape[:2]

    # semi-transparent top bar
    bar = vis[:50, :].copy()
    cv2.rectangle(vis, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.35, vis[:50, :], 0.65, 0, vis[:50, :])

    # detection indicator
    if n_corners >= MIN_CORNERS:
        status_col = (0, 220, 0)
        status_txt = f"Board OK  ({n_corners} corners)"
    elif n_corners > 0:
        status_col = (0, 165, 255)
        status_txt = f"Partial   ({n_corners} corners, need {MIN_CORNERS})"
    else:
        status_col = (60, 60, 255)
        status_txt = "Board not found"

    cv2.putText(vis, status_txt, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, status_txt, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_col,  2, cv2.LINE_AA)

    saved_txt = f"Saved: {n_saved}"
    cv2.putText(vis, saved_txt, (w - 160, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0),       4, cv2.LINE_AA)
    cv2.putText(vis, saved_txt, (w - 160, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    # bottom hint bar
    hint = "SPACE save   D toggle overlay   Q/ESC calibrate & quit"
    cv2.putText(vis, hint, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0),       3, cv2.LINE_AA)
    cv2.putText(vis, hint, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)

    # draw detected corners when overlay is on
    if show_det and corners is not None:
        cv2.aruco.drawDetectedCornersCharuco(vis, corners, cornerColor=(0, 255, 0))

    return vis


def capture_frames(
    images_dir: str,
    detector:   cv2.aruco.CharucoDetector,
    shrink_px:  int = 15,
    preview_w:  int = 900,
) -> None:
    """Open the Basler camera and let the user save calibration frames.

    SPACE  — save current frame as PNG
    D      — toggle ChArUco corner overlay
    Q/ESC  — stop capture
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from utils.basler_camera import BaslerCamera

    os.makedirs(images_dir, exist_ok=True)

    # Count existing frames so we don't overwrite
    existing = [
        f for f in os.listdir(images_dir)
        if f.lower().endswith(".png") and f.startswith("calib_")
    ]
    n_saved = len(existing)

    cam = BaslerCamera()
    ok, msg = cam.open()
    if not ok:
        print(f"[ERROR] Camera: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"Camera: {msg}")
    cam.apply_arthroscope_preset()
    cam.start_grabbing()

    # Detect FOV circle from first good frame
    fov_mask = None

    show_det = True
    win      = "ChArUco Calibration Capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, preview_w, int(preview_w * 0.75))

    print(f"\n[CAPTURE]  Saving to '{images_dir}'")
    print("  SPACE  = save frame")
    print("  D      = toggle corner overlay")
    print("  Q/ESC  = stop capture and proceed to calibration\n")

    while True:
        ok, frame = cam.grab(timeout_ms=500)
        if not ok or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Build mask once
        if fov_mask is None:
            cx, cy, r = _detect_circle(gray)
            fov_mask  = _make_mask(gray.shape, cx, cy, r, shrink=shrink_px)
            print(f"  FOV mask: centre=({cx},{cy})  r={r}px")

        gray_m = cv2.bitwise_and(gray, fov_mask)

        # Detect ChArUco corners for live feedback
        corners, ids, _, _ = detector.detectBoard(gray_m)
        n_corners = len(ids) if ids is not None else 0

        # Build preview
        vis = frame.copy()
        _draw_capture_hud(vis, n_saved, corners, n_corners, show_det)

        scale = preview_w / vis.shape[1]
        disp  = cv2.resize(vis, (preview_w, int(vis.shape[0] * scale)))
        cv2.imshow(win, disp)

        key = cv2.waitKey(30) & 0xFF

        if key == ord(' '):
            path = os.path.join(images_dir, f"calib_{n_saved:04d}.png")
            cv2.imwrite(path, frame)
            n_saved += 1
            status = f"  [SAVED {n_saved:3d}]  {os.path.basename(path)}"
            if n_corners >= MIN_CORNERS:
                status += f"  ({n_corners} corners)"
            else:
                status += "  (board NOT detected — frame saved anyway)"
            print(status)

        elif key == ord('d') or key == ord('D'):
            show_det = not show_det

        elif key in (ord('q'), ord('Q'), 27):  # ESC
            break

    cam.close()
    cv2.destroyAllWindows()
    print(f"\nCapture done.  {n_saved} frame(s) in '{images_dir}'")


# =============================================================================
#  Frame loading & ChArUco detection (calibration phase)
# =============================================================================

def _load_frames(images_dir: str) -> list[tuple[str, np.ndarray]]:
    """Return (path, bgr) list sorted by filename."""
    exts  = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
    paths = sorted(
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if os.path.splitext(f)[1].lower() in exts
    )
    if not paths:
        print(f"[ERROR] No images found in '{images_dir}'", file=sys.stderr)
        sys.exit(1)

    out = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"  [SKIP] Cannot read {p}")
            continue
        out.append((p, img))
    return out


def _detect_charuco(
    bgr:      np.ndarray,
    detector: cv2.aruco.CharucoDetector,
    shrink:   int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Run ChArUco detection on a masked grayscale frame.

    Returns (corners, ids) shaped for fisheye.calibrate, or (None, None).
    """
    gray    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cx, cy, r = _detect_circle(gray)
    mask    = _make_mask(gray.shape, cx, cy, r, shrink=shrink)
    gray_m  = cv2.bitwise_and(gray, mask)

    corners, ids, _, _ = detector.detectBoard(gray_m)

    if ids is None or len(ids) < MIN_CORNERS:
        return None, None
    return corners, ids


# =============================================================================
#  Calibration
# =============================================================================

def _run_calibration(
    obj_pts_list: list[np.ndarray],
    img_pts_list: list[np.ndarray],
    image_size:   tuple[int, int],
) -> tuple[float, np.ndarray, np.ndarray, list, list]:
    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)

    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        | cv2.fisheye.CALIB_FIX_SKEW
        | cv2.fisheye.CALIB_CHECK_COND
    )

    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objectPoints = obj_pts_list,
        imagePoints  = img_pts_list,
        image_size   = image_size,
        K            = K,
        D            = D,
        flags        = flags,
        criteria     = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7),
    )
    return rms, K, D, rvecs, tvecs


def _per_frame_rms(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    rvec:    np.ndarray,
    tvec:    np.ndarray,
    K:       np.ndarray,
    D:       np.ndarray,
) -> tuple[float, np.ndarray]:
    proj, _ = cv2.fisheye.projectPoints(obj_pts, rvec, tvec, K, D)
    proj    = proj.reshape(-1, 2)
    meas    = img_pts.reshape(-1, 2)
    err     = float(np.sqrt(np.mean(np.sum((proj - meas) ** 2, axis=1))))
    return err, proj


# =============================================================================
#  Validation images
# =============================================================================

def _save_validation_image(
    bgr:       np.ndarray,
    meas_pts:  np.ndarray,
    proj_pts:  np.ndarray,
    frame_rms: float,
    out_path:  str,
) -> None:
    vis = bgr.copy()

    for pt in meas_pts:
        cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 4, (0, 255, 0), -1)
    for pt in proj_pts:
        cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 0, 255), -1)

    label = f"RMS: {frame_rms:.3f} px"
    cv2.putText(vis, label, (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0),    4, cv2.LINE_AA)
    cv2.putText(vis, label, (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2, cv2.LINE_AA)

    for i, (color, text) in enumerate([
        ((0, 255, 0), "detected"),
        ((0, 0, 255), "reprojected"),
    ]):
        y = 70 + i * 26
        cv2.putText(vis, text, (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color,      1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, vis)


# =============================================================================
#  Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Fisheye ChArUco calibration")
    parser.add_argument("--capture",    action="store_true",
                        help="Open live camera to collect calibration frames first")
    parser.add_argument("--images_dir", default="data/calib_frames",
                        help="Directory for calibration PNGs (default: data/calib_frames)")
    parser.add_argument("--output",     default="configs/camera.json",
                        help="Output calibration JSON (default: configs/camera.json)")
    parser.add_argument("--val_dir",    default=None,
                        help="Validation image output dir (default: <images_dir>/validation)")
    parser.add_argument("--shrink_px",  type=int, default=15,
                        help="FOV mask inward erosion in pixels (default: 15)")
    args = parser.parse_args()

    val_dir = args.val_dir or os.path.join(args.images_dir, "validation")

    # ── shared board / detector (used by both capture and calibration) ────────
    dictionary     = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    board          = cv2.aruco.CharucoBoard(
        (BOARD_COLS, BOARD_ROWS), SQUARE_SIZE, MARKER_SIZE, dictionary
    )
    det_params     = cv2.aruco.DetectorParameters()
    ch_params      = cv2.aruco.CharucoParameters()
    ch_params.tryRefineMarkers = True
    detector       = cv2.aruco.CharucoDetector(board, ch_params, det_params)

    # ── capture phase ─────────────────────────────────────────────────────────
    if args.capture:
        capture_frames(args.images_dir, detector, shrink_px=args.shrink_px)

    # ── calibration phase ─────────────────────────────────────────────────────
    frames = _load_frames(args.images_dir)
    print(f"\nLoaded {len(frames)} image(s) from '{args.images_dir}'")

    image_size   = None
    valid_frames = []   # (path, bgr, obj_pts (N,1,3), img_pts (N,1,2))

    for path, bgr in frames:
        h, w = bgr.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif image_size != (w, h):
            print(f"  [SKIP] {os.path.basename(path)} — size mismatch {(w,h)} vs {image_size}")
            continue

        corners, ids = _detect_charuco(bgr, detector, args.shrink_px)
        if corners is None:
            print(f"  [SKIP] {os.path.basename(path)} — fewer than {MIN_CORNERS} corners")
            continue

        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        if obj_pts is None or len(obj_pts) < MIN_CORNERS:
            print(f"  [SKIP] {os.path.basename(path)} — insufficient matched points")
            continue

        obj_pts = obj_pts.reshape(-1, 1, 3).astype(np.float64)
        img_pts = img_pts.reshape(-1, 1, 2).astype(np.float64)
        valid_frames.append((path, bgr, obj_pts, img_pts))
        print(f"  [OK]   {os.path.basename(path)} — {len(obj_pts)} corners")

    print(f"\n{len(valid_frames)} / {len(frames)} frame(s) accepted.")

    if len(valid_frames) < 3:
        print("[ERROR] Need at least 3 valid frames to calibrate.", file=sys.stderr)
        sys.exit(1)

    print("\nRunning cv2.fisheye.calibrate ...")
    try:
        rms, K, D, rvecs, tvecs = _run_calibration(
            [f[2] for f in valid_frames],
            [f[3] for f in valid_frames],
            image_size,
        )
    except cv2.error as e:
        print(f"[ERROR] Calibration failed: {e}", file=sys.stderr)
        sys.exit(1)

    # ── per-frame errors + validation images ──────────────────────────────────
    frame_errors = []
    print("\nPer-frame reprojection errors:")
    for i, (path, bgr, obj_pts, img_pts) in enumerate(valid_frames):
        fr_rms, proj_pts = _per_frame_rms(obj_pts, img_pts, rvecs[i], tvecs[i], K, D)
        frame_errors.append({"file": os.path.basename(path), "rms_px": fr_rms})
        flag = "  <<" if fr_rms > RMS_WARN_THR else ""
        print(f"  {os.path.basename(path):40s}  {fr_rms:.4f} px{flag}")

        val_path = os.path.join(
            val_dir, os.path.splitext(os.path.basename(path))[0] + "_val.png"
        )
        _save_validation_image(bgr, img_pts.reshape(-1, 2), proj_pts, fr_rms, val_path)

    # ── summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Overall RMS : {rms:.4f} px")
    print(f"  K  (3x3)   :\n{K}")
    print(f"  D  (k1-k4) : {D.ravel()}")
    print(f"  Image size  : {image_size[0]} x {image_size[1]}")
    print(f"{'='*55}")

    if rms > RMS_WARN_THR:
        print(f"\n[WARNING] RMS {rms:.4f} px > {RMS_WARN_THR} px threshold.")
        print("  Consider recapturing with better board coverage or "
              "removing high-error frames.")

    # ── save JSON ─────────────────────────────────────────────────────────────
    cal = {
        "camera_model": "fisheye",
        "image_size":   {"width": image_size[0], "height": image_size[1]},
        "rms_px":       float(rms),
        "K": {
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        },
        "K_matrix":    K.tolist(),
        "D_fisheye":   D.ravel().tolist(),
        "board": {
            "type":          "charuco",
            "dictionary":    "DICT_4X4_100",
            "cols":          BOARD_COLS,
            "rows":          BOARD_ROWS,
            "square_size_m": SQUARE_SIZE,
            "marker_size_m": MARKER_SIZE,
        },
        "frames_used":   len(valid_frames),
        "frames_total":  len(frames),
        "per_frame_rms": frame_errors,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(cal, f, indent=2)

    print(f"\nCalibration saved -> {args.output}")
    print(f"Validation images  -> {val_dir}/")


if __name__ == "__main__":
    main()
