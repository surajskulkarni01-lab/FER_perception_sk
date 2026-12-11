"""Run NVIDIA Contact-GraspNet (official pretrained weights, PyTorch port in nvcgn.py) on a grasp_mobilesam scene.npz.
Same steps as NVIDIA's inference.py: depth + K + segmap -> point clouds -> predict_scene_grasps(local_regions,
filter_grasps). Writes grasps_nv.npz (obj<id>_poses/scores/contacts/widths, camera frame) + grasps_nv.png.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvcgn  # noqa: E402

MODEL_DIR = os.path.join(HERE, "models", "contact_graspnet_nvidia")
WEIGHTS = os.path.join(MODEL_DIR, "contact_graspnet_nvidia_54054.npz")
_EST = None


def _draw(rgb, K, grasps, path, top=5):
    """Top grasps per object as Panda gripper outlines (opening = predicted width), BGR png."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1])
    for oid, g in grasps.items():
        hsv = np.uint8([[[(int(oid) * 37) % 180, 230, 255]]])             # same colours as visualization.py
        col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for r, (T, w) in enumerate(zip(g["poses"][:top], g["widths"][:top])):
            h = max(float(w), 0.01) / 2
            pts = np.array([[0, 0, 0], [0, 0, 0.066], [-h, 0, 0.066], [h, 0, 0.066], [-h, 0, 0.1034], [h, 0, 0.1034]])
            P = (T[:3, :3] @ pts.T).T + T[:3, 3]
            if np.any(P[:, 2] <= 0.01):
                continue
            uv = (K @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)
            for a, b in ((0, 1), (2, 3), (2, 4), (3, 5)):
                cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, 3 if r == 0 else 1, cv2.LINE_AA)
        if len(g["scores"]):
            c = g["contacts"][0]
            u, v = (K @ (c / c[2]))[:2].round().astype(int)
            for colr, th in (((0, 0, 0), 3), (col, 1)):
                cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, th)
    cv2.imwrite(path, img)


def _table_up(pc_full, pc_segments):
    """Table normal (pointing to the camera), only used to report the approach tilt."""
    if len(pc_full) < 3:
        return np.array([0.0, 0.0, -1.0])
    P = pc_full[np.random.default_rng(0).choice(len(pc_full), min(len(pc_full), 20000), replace=False)]
    c = np.median(P, 0)
    n = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
    return n if n @ (-c) > 0 else -n


def run(npz, z_min=0.10, z_max=0.60, forward_passes=1, local_regions=True, filter_grasps=True, device=None):
    """Returns {id: dict(poses (M,4,4) camera frame, scores, contacts, widths)} sorted best first."""
    global _EST
    if _EST is None:
        cfg = nvcgn.load_config(MODEL_DIR, batch_size=forward_passes)
        _EST = nvcgn.GraspEstimator(cfg, WEIGHTS, device)
    d = np.load(npz)
    depth, K, seg = d["depth"].astype(np.float32), d["K"].astype(np.float64), d["segmap"]
    rgb = d["rgb"] if "rgb" in d.files else None
    t0 = time.time()
    pc_full, pc_segments, _ = _EST.extract_point_clouds(depth, K, segmap=seg, rgb=rgb, z_range=[z_min, z_max])
    if len(pc_full) == 0:
        print(f"[nvcgn] no depth points between {z_min} and {z_max} m - nothing to grasp", flush=True)
        np.savez(os.path.join(os.path.dirname(os.path.abspath(npz)), "grasps_nv.npz"), K=K, segmap=seg)
        return {}
    pc_segments = {k: v for k, v in pc_segments.items() if len(v)}   # objects without depth: skipped, reported as 0
    G, S, Cp, W = _EST.predict_scene_grasps(None, pc_full, pc_segments=pc_segments, local_regions=local_regions,
                                            filter_grasps=filter_grasps, forward_passes=forward_passes)
    print(f"[nvcgn] {len(pc_full)} points, NVIDIA Contact-GraspNet, {time.time() - t0:.1f}s", flush=True)
    up = _table_up(pc_full, pc_segments)
    grasps, out = {}, {"K": K, "segmap": seg, "table_up": up}
    for i in sorted(int(k) for k in np.unique(seg) if k > 0):
        s = np.asarray(S.get(i, np.zeros(0))).reshape(-1)
        o = np.argsort(-s)
        g = dict(scores=s[o], poses=np.asarray(G.get(i, np.zeros((0, 4, 4)))).reshape(-1, 4, 4)[o],
                 contacts=np.asarray(Cp.get(i, np.zeros((0, 3)))).reshape(-1, 3)[o],
                 widths=np.asarray(W.get(i, np.zeros(0))).reshape(-1)[o])
        grasps[i] = g
        for k, v in g.items():
            out[f"obj{i}_{k}"] = v
        if len(s):
            T = g["poses"][0]
            tilt = np.degrees(np.arccos(np.clip(-T[:3, 2] @ up, -1, 1)))
            print(f"  object {i}: {len(s)} grasps, best {g['scores'][0]:.2f}, tilt {tilt:.0f} deg, width {g['widths'][0] * 100:.1f} cm, "
                  f"xyz_cam=({T[0, 3]:+.3f},{T[1, 3]:+.3f},{T[2, 3]:+.3f}) m", flush=True)
        else:
            print(f"  object {i}: 0 grasps", flush=True)
    cap = os.path.dirname(os.path.abspath(npz))
    np.savez(os.path.join(cap, "grasps_nv.npz"), **out)
    if rgb is not None:
        _draw(rgb, K, grasps, os.path.join(cap, "grasps_nv.png"))
    return grasps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=None, help="default: newest outputs/capture_*/scene.npz")
    ap.add_argument("--z_min", type=float, default=0.10)
    ap.add_argument("--z_max", type=float, default=0.60)
    ap.add_argument("--forward_passes", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.npz is None:
        found = sorted(glob.glob(os.path.join(HERE, "outputs", "capture_*", "scene.npz")))
        if not found:
            sys.exit("No outputs/capture_*/scene.npz - take a capture first.")
        a.npz = found[-1]
    print(f"[nvcgn] scene={a.npz}")
    run(a.npz, a.z_min, a.z_max, a.forward_passes, device=a.device)
    cap = os.path.dirname(os.path.abspath(a.npz))
    saved = [f for f in ("grasps_nv.npz", "grasps_nv.png") if os.path.exists(os.path.join(cap, f))]
    print(f"[nvcgn] saved {' and '.join(saved)} in {cap}")


if __name__ == "__main__":
    main()
