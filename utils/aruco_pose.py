"""
ArUco Pose + Fisheye Undistortion + NGP Dataset Writer
========================================================
"""

import cv2
import numpy as np
import json
import os
from typing import Optional, Tuple, Dict, List, Any


# ═══════════════════════════════════════════════
#  ARUCO DETECTOR
# ═══════════════════════════════════════════════

class ArucoDetector:
    """Detect ArUco markers and estimate pose via fisheye solvePnP."""

    def __init__(self, K, D, marker_size_m, fisheye=True,
                 dict_type=cv2.aruco.DICT_4X4_100, target_id=None):
        self.K = K.astype(np.float32)
        self.D = D.astype(np.float32).flatten()
        self.marker_size = marker_size_m
        self.fisheye = fisheye
        self.target_id = target_id

        dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.cornerRefinementWinSize = 7
        p.cornerRefinementMaxIterations = 50
        p.cornerRefinementMinAccuracy = 0.01
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 55
        p.adaptiveThreshWinSizeStep = 2
        p.adaptiveThreshConstant = 5
        p.minMarkerPerimeterRate = 0.002
        p.maxMarkerPerimeterRate = 0.4
        p.minCornerDistanceRate = 0.001
        p.minMarkerDistanceRate = 0.001
        self.detector = cv2.aruco.ArucoDetector(dictionary, p)

        half = marker_size_m / 2.0
        self.obj_points = np.array([
            [-half, half, 0], [half, half, 0],
            [half, -half, 0], [-half, -half, 0],
        ], dtype=np.float32)

    def detect(self, frame):
        """
        Detect markers and solve PnP.
        Returns: (detections_list, corners_list, ids)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners_list, ids, _ = self.detector.detectMarkers(gray)

        if ids is None or len(ids) == 0:
            return [], corners_list, ids

        results = []
        for corner, mid in zip(corners_list, ids.flatten()):
            mid = int(mid)
            if self.target_id is not None and mid != self.target_id:
                continue
            img_pts = corner.reshape(-1, 2).astype(np.float32)

            if self.fisheye:
                ok, rvec, tvec = cv2.fisheye.solvePnP(
                    self.obj_points.reshape(-1, 1, 3),
                    img_pts.reshape(-1, 1, 2),
                    self.K, self.D[:4])
            else:
                ok, rvec, tvec = cv2.solvePnP(
                    self.obj_points, img_pts, self.K, self.D,
                    flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        self.obj_points, img_pts, self.K, self.D, rvec, tvec)
            if not ok:
                continue

            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = tvec.flatten()

            results.append({"id": mid, "rvec": rvec, "tvec": tvec,
                            "T_cam_marker": T, "corners_2d": img_pts})
        return results, corners_list, ids


# ═══════════════════════════════════════════════
#  POSE MATH
# ═══════════════════════════════════════════════

def invert_pose(T):
    """T_cam_marker → T_world_cam."""
    R, t = T[:3, :3], T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv

def opencv_to_opengl(T_cv):
    """Flip OpenCV (Y-down Z-fwd) → OpenGL (Y-up Z-back)."""
    return T_cv @ np.diag([1.0, -1.0, -1.0, 1.0])

def cam_marker_to_ngp(T_cam_marker):
    """Full chain: T_cam_marker → T_world_cam in OpenGL for Instant-NGP."""
    return opencv_to_opengl(invert_pose(T_cam_marker))


# ═══════════════════════════════════════════════
#  FISHEYE UNDISTORTER
# ═══════════════════════════════════════════════

class FisheyeUndistorter:
    def __init__(self, K, D, width, height):
        D4  = D[:4].reshape(4, 1).astype(np.float64)
        K64 = K.astype(np.float64)
        # Use K itself as the target camera matrix.
        # This preserves the original focal length and principal point so the
        # undistorted image is a proper pinhole projection with the same K —
        # exactly what Instant-NGP / NeRF training expects in transforms.json.
        # Black borders appear only outside the fisheye circle; NeRF ignores them.
        self.K_new = K64.copy()
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
            K64, D4, np.eye(3), self.K_new, (width, height), cv2.CV_16SC2)
        self.width, self.height = width, height

    def undistort(self, frame):
        return cv2.remap(frame, self.map1, self.map2,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    @property
    def fx(self): return float(self.K_new[0, 0])
    @property
    def fy(self): return float(self.K_new[1, 1])
    @property
    def cx(self): return float(self.K_new[0, 2])
    @property
    def cy(self): return float(self.K_new[1, 2])


# ═══════════════════════════════════════════════
#  POSE FILTER
# ═══════════════════════════════════════════════

class PoseFilter:
    def __init__(self, min_trans=0.003, min_rot_deg=1.5,
                 max_depth=0.30, min_depth=0.015):
        self.min_t = min_trans
        self.min_r = np.radians(min_rot_deg)
        self.max_d = max_depth
        self.min_d = min_depth
        self.prev = None

    def accept(self, T_world_cam):
        pos = T_world_cam[:3, 3]
        d = np.linalg.norm(pos)
        if d < self.min_d or d > self.max_d:
            return False
        if self.prev is None:
            self.prev = T_world_cam.copy()
            return True
        dt = np.linalg.norm(pos - self.prev[:3, 3])
        R_d = self.prev[:3, :3].T @ T_world_cam[:3, :3]
        angle = np.arccos(np.clip((np.trace(R_d) - 1) / 2, -1, 1))
        if dt >= self.min_t or angle >= self.min_r:
            self.prev = T_world_cam.copy()
            return True
        return False

    def reset(self):
        self.prev = None


# ═══════════════════════════════════════════════
#  NGP DATASET WRITER
# ═══════════════════════════════════════════════

class NGPDatasetWriter:
    """Writes images + transforms.json in Instant-NGP format."""

    def __init__(self, output_dir, K_new, width, height):
        self.output_dir = output_dir
        self.img_dir = os.path.join(output_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.K = K_new.copy()
        self.w, self.h = int(width), int(height)
        self.frames = []
        self.count = 0

    def load_existing(self, tf_path: str) -> None:
        """Resume from a previously saved transforms.json, preserving existing frames."""
        with open(tf_path) as f:
            tf = json.load(f)
        self.frames = tf.get("frames", [])
        self.count  = len(self.frames)

    def add_frame(self, image_undistorted, T_world_cam_gl, marker_id=None):
        fname = f"{self.count:04d}.png"
        cv2.imwrite(os.path.join(self.img_dir, fname), image_undistorted)
        entry = {"file_path": f"images/{fname}", "transform_matrix": T_world_cam_gl.tolist()}
        if marker_id is not None:
            entry["marker_id"] = int(marker_id)
        self.frames.append(entry)
        self.count += 1
        return self.count

    def save(self):
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])

        if self.frames:
            pos = np.array([np.array(f["transform_matrix"])[:3, 3] for f in self.frames])
            span = pos.max(0) - pos.min(0)
            aabb = int(2 ** np.ceil(np.log2(max(span.max() * 4, 1))))
            aabb = max(1, min(aabb, 128))
        else:
            aabb = 4

        transforms = {
            "camera_angle_x": float(2.0 * np.arctan(self.w / (2.0 * fx))),
            "camera_angle_y": float(2.0 * np.arctan(self.h / (2.0 * fy))),
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
            "w": self.w, "h": self.h,
            "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
            "camera_model": "OPENCV", "aabb_scale": aabb,
            "frames": self.frames,
        }
        tf_path = os.path.join(self.output_dir, "transforms.json")
        with open(tf_path, "w") as f:
            json.dump(transforms, f, indent=2)
        return tf_path

    def validate(self):
        tf_path = os.path.join(self.output_dir, "transforms.json")
        if not os.path.exists(tf_path):
            return False, "transforms.json missing"
        with open(tf_path) as f:
            tf = json.load(f)
        lines = []
        lines.append(f"Frames:      {len(tf['frames'])}")
        lines.append(f"Image size:  {tf['w']} x {tf['h']}")
        lines.append(f"fl_x / fl_y: {tf['fl_x']:.2f} / {tf['fl_y']:.2f}")
        lines.append(f"AABB scale:  {tf['aabb_scale']}")
        missing = sum(1 for fr in tf["frames"]
                      if not os.path.exists(os.path.join(self.output_dir, fr["file_path"])))
        lines.append(f"Images OK:   {len(tf['frames']) - missing}/{len(tf['frames'])}")
        if tf["frames"]:
            pos = np.array([np.array(f["transform_matrix"])[:3, 3] for f in tf["frames"]])
            lines.append(f"Pose span:   {(pos.max(0) - pos.min(0)).tolist()}")
        ok = missing == 0 and len(tf["frames"]) > 0
        lines.append("ALL VALID" if ok else "ERRORS FOUND")
        return ok, "\n".join(lines)
