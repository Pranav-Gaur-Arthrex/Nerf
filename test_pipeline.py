"""
Test pipeline — generates synthetic data, runs pose estimation, validates dataset.
No camera needed.

Usage:
    python test_pipeline.py
"""

import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.aruco_pose import (ArucoDetector, FisheyeUndistorter, PoseFilter,
                               NGPDatasetWriter, cam_marker_to_ngp, invert_pose)
from utils.basler_camera import load_intrinsics


def generate_synthetic(out_dir, n=40):
    os.makedirs(out_dir, exist_ok=True)
    K = np.array([[575.44,0,1329],[0,571.42,960],[0,0,1]], dtype=np.float32)
    D = np.array([-0.047867,0.084882,-0.104261,0.033107], dtype=np.float32)
    W, H = 2592, 1944
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.cvtColor(cv2.aruco.generateImageMarker(aruco_dict, 0, 200), cv2.COLOR_GRAY2BGR)
    half = 0.02
    obj = np.array([[-half,half,0],[half,half,0],[half,-half,0],[-half,-half,0]], dtype=np.float32)
    saved = 0
    print(f"Generating {n} synthetic frames...")
    for i in range(n):
        t = i/n; theta = 2*np.pi*t*1.5; phi = 0.3*np.sin(2*np.pi*t)
        dist = 0.10 + 0.06*np.sin(2*np.pi*t*0.7)
        cp = np.array([dist*np.cos(theta)*np.cos(phi), dist*np.sin(theta)*np.cos(phi), dist*np.sin(phi)])
        fwd = -cp/(np.linalg.norm(cp)+1e-8)
        r = np.cross(fwd,[0,0,1]); r = r/(np.linalg.norm(r)+1e-8) if np.linalg.norm(r)>1e-6 else np.cross(fwd,[0,1,0])
        r /= np.linalg.norm(r); u = np.cross(r,fwd); u /= np.linalg.norm(u)
        R_wc = np.column_stack([r,-u,fwd])
        rv, _ = cv2.Rodrigues(R_wc.T); tv = (-R_wc.T@cp).reshape(3,1)
        pts, _ = cv2.fisheye.projectPoints(obj.reshape(-1,1,3), rv, tv, K, D[:4].reshape(4,1))
        pts = pts.reshape(-1,2)
        if not all(0<=p[0]<W and 0<=p[1]<H for p in pts): continue
        frame = np.full((H,W,3),180,dtype=np.uint8)
        np.random.seed(42)
        for _ in range(30):
            cv2.circle(frame,(np.random.randint(100,W-100),np.random.randint(100,H-100)),
                       np.random.randint(15,50),tuple(int(c) for c in np.random.randint(50,220,3)),-1)
        src = np.array([[0,0],[200,0],[200,200],[0,200]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
        w = cv2.warpPerspective(marker_img, M, (W,H))
        m = cv2.warpPerspective(np.ones_like(marker_img)*255, M, (W,H))
        frame[m[:,:,0]>128] = w[m[:,:,0]>128]
        cv2.imwrite(os.path.join(out_dir, f"frame_{saved:05d}.png"), frame)
        saved += 1
    print(f"  {saved} frames generated")
    return saved


def main():
    print("\n" + "#"*55)
    print("  TEST PIPELINE")
    print("#"*55)

    raw_dir = "data/test_raw"
    ds_dir = "data/test_dataset"

    generate_synthetic(raw_dir)

    K, D, w, h = load_intrinsics("configs/camera.json")
    aruco = ArucoDetector(K, D, 0.04, fisheye=True)
    und = FisheyeUndistorter(K, D, w, h)
    pf = PoseFilter(min_trans=0.005, min_rot_deg=2.0, max_depth=0.5, min_depth=0.01)
    ds = NGPDatasetWriter(ds_dir, und.K_new, w, h)

    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".png"))
    print(f"\nProcessing {len(files)} frames...")

    no_marker = 0
    for fname in files:
        frame = cv2.imread(os.path.join(raw_dir, fname))
        if frame is None: continue
        dets, _, _ = aruco.detect(frame)
        if not dets: no_marker += 1; continue
        det = dets[0]
        T_cv = invert_pose(det["T_cam_marker"])
        if not pf.accept(T_cv): continue
        T_ngp = cam_marker_to_ngp(det["T_cam_marker"])
        n = ds.add_frame(und.undistort(frame), T_ngp, marker_id=det["id"])
        pos = T_cv[:3, 3]
        print(f"  [{n:2d}] pos=[{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}]")

    tf_path = ds.save()
    ok, report = ds.validate()

    print(f"\n{'='*50}")
    print(f"  RESULT: {ds.count} frames | No marker: {no_marker}")
    print(f"  {report}")
    print(f"  transforms.json: {tf_path}")

    with open(tf_path) as f:
        tf = json.load(f)
    T0 = np.array(tf["frames"][0]["transform_matrix"])
    R0 = T0[:3,:3]
    print(f"\n  det(R) = {np.linalg.det(R0):.6f}")
    print(f"  R@R^T = I? {np.allclose(R0@R0.T, np.eye(3), atol=1e-4)}")
    all_ok = all(os.path.exists(os.path.join(ds_dir, fr["file_path"])) for fr in tf["frames"])
    print(f"  All images: {all_ok}")
    print(f"\n  {'ALL TESTS PASSED' if ok and all_ok else 'TESTS FAILED'}")


if __name__ == "__main__":
    main()
