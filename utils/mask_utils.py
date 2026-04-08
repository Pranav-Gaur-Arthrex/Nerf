"""
mask_utils.py — Arthroscope circular FOV masking utilities.

Arthroscope lenses produce a circular field-of-view that is typically centred in
the frame with black corners.  This module:

  1. detect_fov_circle  – finds the circle via Hough transform (fallback: frame centre).
  2. build_mask         – creates a shrunk uint8 binary mask (white inside, black outside).
  3. apply_mask         – zeros pixels outside the FOV in BGR or grayscale frames.
  4. visualize_mask     – debug overlay showing detected and shrunk circles.

Typical usage
-------------
    from utils.mask_utils import detect_fov_circle, build_mask, apply_mask, visualize_mask

    cx, cy, r = detect_fov_circle(frame)
    mask      = build_mask(frame.shape, cx, cy, r, shrink_px=20)
    clean     = apply_mask(frame, mask)

    # debug — show the overlay, then wait
    cv2.imshow("mask debug", visualize_mask(frame, cx, cy, r, shrink_px=20))
    cv2.waitKey(0)
"""

from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. FOV circle detection
# ---------------------------------------------------------------------------

def detect_fov_circle(
    frame: np.ndarray,
    *,
    dp: float = 1.2,
    min_dist_factor: float = 0.5,
    param1: float = 50.0,
    param2: float = 30.0,
    min_r_factor: float = 0.20,
    max_r_factor: float = 0.55,
    blur_ksize: int = 7,
) -> tuple[int, int, int]:
    """Auto-detect the arthroscope circular FOV from a single frame.

    Uses ``cv2.HoughCircles`` on a blurred grayscale image.  If no circle is
    found the function falls back to a centred circle whose radius is
    ``min(h, w) // 2`` so downstream code always receives valid values.

    Parameters
    ----------
    frame:
        BGR *or* grayscale image (any dtype — will be converted internally).
    dp:
        Inverse ratio of the accumulator resolution to image resolution.
    min_dist_factor:
        Minimum distance between detected circle centres as a fraction of
        ``min(h, w)``.
    param1:
        Higher Canny threshold passed to ``HoughCircles``.
    param2:
        Accumulator threshold for circle centres (lower → more false positives).
    min_r_factor, max_r_factor:
        Radius search bounds as fractions of ``min(h, w) / 2``.
    blur_ksize:
        Gaussian blur kernel size (must be odd).

    Returns
    -------
    (cx, cy, radius) — all integers, in pixels.
    """
    h, w = frame.shape[:2]
    half = min(h, w) / 2.0

    # Convert to grayscale if needed
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    # Normalise to uint8 so Hough thresholds are stable
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=half * min_dist_factor,
        param1=param1,
        param2=param2,
        minRadius=int(half * min_r_factor),
        maxRadius=int(half * max_r_factor),
    )

    if circles is not None:
        # Pick the circle whose centre is closest to the frame centre
        cx_f, cy_f = w / 2.0, h / 2.0
        best = min(
            circles[0],
            key=lambda c: (c[0] - cx_f) ** 2 + (c[1] - cy_f) ** 2,
        )
        return int(round(best[0])), int(round(best[1])), int(round(best[2]))

    # ── Fallback: centred circle ──────────────────────────────────────────
    return w // 2, h // 2, int(half)


# ---------------------------------------------------------------------------
# 2. Mask construction
# ---------------------------------------------------------------------------

def build_mask(
    shape: tuple[int, int] | tuple[int, int, int],
    cx: int,
    cy: int,
    radius: int,
    *,
    shrink_px: int = 0,
) -> np.ndarray:
    """Build a uint8 binary mask for the detected FOV circle.

    Parameters
    ----------
    shape:
        ``(h, w)`` or ``(h, w, c)`` — only the first two elements are used.
    cx, cy:
        Circle centre in pixels.
    radius:
        Detected radius in pixels.
    shrink_px:
        Number of pixels to erode the radius inward before drawing the mask.
        Positive values exclude a border ring (useful to avoid vignetting
        artefacts near the edge of the arthroscope lens).

    Returns
    -------
    Single-channel uint8 ndarray of shape ``(h, w)`` with 255 inside the
    (shrunk) circle and 0 outside.
    """
    h, w = shape[:2]
    effective_r = max(1, radius - shrink_px)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), effective_r, 255, thickness=-1)
    return mask


# ---------------------------------------------------------------------------
# 3. Mask application
# ---------------------------------------------------------------------------

def apply_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero pixels outside the FOV mask using bitwise AND.

    Parameters
    ----------
    frame:
        BGR (H×W×3) or grayscale (H×W) image, any dtype.
    mask:
        uint8 binary mask of shape ``(H, W)`` — typically from :func:`build_mask`.

    Returns
    -------
    Masked image with the same shape and dtype as *frame*.

    Raises
    ------
    ValueError
        If *frame* and *mask* spatial dimensions do not match.
    """
    if frame.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Frame shape {frame.shape[:2]} does not match mask shape {mask.shape[:2]}"
        )

    if frame.ndim == 3:
        # Expand mask to 3 channels for bitwise_and
        mask3 = cv2.merge([mask, mask, mask])
        return cv2.bitwise_and(frame, mask3)
    else:
        return cv2.bitwise_and(frame, mask)


# ---------------------------------------------------------------------------
# 4. Debug visualisation
# ---------------------------------------------------------------------------

def visualize_mask(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    *,
    shrink_px: int = 0,
    detected_color: tuple[int, int, int] = (0, 255, 0),
    shrunk_color:   tuple[int, int, int] = (0, 165, 255),
    centre_color:   tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw detected and shrunk FOV circles on a copy of *frame*.

    Overlays:
      * **Green circle** — raw detected radius.
      * **Orange circle** — shrunk radius (after ``shrink_px``).
      * **Red dot**       — detected centre.
      * Text legend in the top-left corner.

    Parameters
    ----------
    frame:
        BGR or grayscale source image (not modified).
    cx, cy:
        Circle centre from :func:`detect_fov_circle`.
    radius:
        Detected radius from :func:`detect_fov_circle`.
    shrink_px:
        Same value passed to :func:`build_mask`.
    detected_color, shrunk_color, centre_color:
        BGR colours for each overlay element.
    thickness:
        Line thickness for the circles.

    Returns
    -------
    BGR uint8 image with overlays drawn on it.
    """
    # Always work on a BGR uint8 copy
    if frame.ndim == 2:
        vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        vis = frame.copy()

    if vis.dtype != np.uint8:
        vis = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Detected circle (green)
    cv2.circle(vis, (cx, cy), radius, detected_color, thickness)

    # Shrunk circle (orange)
    effective_r = max(1, radius - shrink_px)
    if shrink_px > 0:
        cv2.circle(vis, (cx, cy), effective_r, shrunk_color, thickness)

    # Centre dot (red)
    cv2.circle(vis, (cx, cy), 5, centre_color, -1)

    # Legend
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    line_h    = 22
    y0        = 20

    labels = [
        (detected_color, f"detected  r={radius}px"),
        (shrunk_color,   f"shrunk    r={effective_r}px  (shrink={shrink_px}px)"),
        (centre_color,   f"centre  ({cx}, {cy})"),
    ]
    for i, (color, text) in enumerate(labels):
        y = y0 + i * line_h
        cv2.putText(vis, text, (10, y), font, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (10, y), font, font_scale, color,     1, cv2.LINE_AA)

    return vis
