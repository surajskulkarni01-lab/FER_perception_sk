# Run on the Orin HOST with the container running:  bash run_new_drawing.sh
# Updates cgn2_scene.py (clearer grasp drawing, same grasps) and redraws the newest capture.
C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then run this again."; else
docker exec -it "$C" bash -ic "$(cat <<'EOF'
PKG=$HOME/ros2_ws/src/grasp_mobileSam
cd "$PKG" || { echo "ABORT: $PKG not found"; exit 1; }
cat > cgn2_scene.py.new <<'PYEOF'
"""Run cgn-pytorch (pretrained Contact-GraspNet) on a grasp_mobilesam scene.npz.
Writes grasps_cgn2.npz (obj<id>_scores/poses/contacts/widths, camera frame) + grasps_cgn2.png.
 Camera frame -> gravity-aligned (table normal = +z), centred."""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgn2_core as core


def _fill_table(depth, segmap, z_min, z_max):
    """The D405 (passive stereo) returns little depth on a plain table. Fit the table plane
    z = a*u + b*v + c to the valid background pixels (robust) and fill the background holes
    inside the convex hull of the plane inliers. Object pixels are never changed."""
    import cv2
    bg = (segmap == 0) & (depth > z_min) & (depth < z_max)
    vs, us = np.nonzero(bg)
    if len(vs) < 500:
        return depth, 0
    sel = np.random.default_rng(0).choice(len(vs), min(len(vs), 8000), replace=False)
    A = np.c_[us[sel], vs[sel], np.ones(len(sel))].astype(np.float64)
    z = depth[vs[sel], us[sel]].astype(np.float64)
    keep = np.ones(len(z), bool)
    for _ in range(5):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = np.abs(A @ coef - z)
        keep = r < max(2.5 * float(np.median(r[keep])), 0.003)
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W]
    plane = (coef[0] * uu + coef[1] * vv + coef[2]).astype(np.float32)
    inl = bg & (np.abs(depth - plane) < 0.01)
    hull = np.zeros((H, W), np.uint8)
    pts = np.c_[np.nonzero(inl)[1], np.nonzero(inl)[0]].astype(np.int32)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    fill = (segmap == 0) & (depth <= 0) & (hull > 0) & (plane > z_min) & (plane < z_max)
    out = depth.copy()
    out[fill] = plane[fill]
    return out, int(fill.sum())


def _tips(T, P_obj):
    """Fingertip positions (camera frame) for grasp T: the two sides of the object along the closing axis,
    measured from the object's points in the finger zone (fallback: fully open)."""
    G = (P_obj - T[:3, 3]) @ T[:3, :3]
    zone = (G[:, 2] > 0.0584) & (G[:, 2] < 0.12) & (np.abs(G[:, 0]) < 0.04) & (np.abs(G[:, 1]) < 0.012)
    if zone.sum() >= 5:
        x0, x1 = float(G[zone, 0].min()) - 0.005, float(G[zone, 0].max()) + 0.005
        zt = float(np.median(G[zone, 2]))
    else:
        x0, x1, zt = -0.04, 0.04, 0.1034
    return np.array([[x0, 0, zt], [x1, 0, zt]]) @ T[:3, :3].T + T[:3, 3]


def _draw(rgb, K, grasps, path, top=3):
    """Per object: the top grasps as fingertip pairs (where the fingers touch the object, joined by a line)
    plus a short arrow for the approach direction. Best grasp thick, others thin."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1])

    def px(p):
        return (int(round(K[0, 0] * p[0] / p[2] + K[0, 2])), int(round(K[1, 1] * p[1] / p[2] + K[1, 2])))

    for oid, g in grasps.items():
        hsv = np.uint8([[[(int(oid) * 37) % 180, 230, 255]]])             # same colours as visualization.py
        col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for r in reversed(range(min(top, len(g["scores"])))):
            T, tips = g["poses"][r], g["tips"][r]
            if np.any(tips[:, 2] <= 0.01):
                continue
            th = 3 if r == 0 else 1
            a, b = px(tips[0]), px(tips[1])
            mid = tips.mean(0)
            back = mid - 0.03 * T[:3, 2]                              # 3 cm back along the approach
            cv2.arrowedLine(img, px(back), px(mid), col, th, cv2.LINE_AA, tipLength=0.3)
            cv2.line(img, a, b, col, th, cv2.LINE_AA)
            for q in (a, b):
                cv2.circle(img, q, 5 if r == 0 else 3, (0, 0, 0), -1)
                cv2.circle(img, q, 4 if r == 0 else 2, col, -1)
        if len(g["scores"]):
            u, v = px(g["tips"][0].mean(0))
            for c2, t2 in (((0, 0, 0), 3), (col, 1)):
                cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c2, t2)
    cv2.imwrite(path, img)


def depth2pc(depth, K):
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], v, u


def table_frame(pc_table):
    """Rotation R (world = R @ cam) with +z = table normal pointing towards the camera."""
    rng = np.random.default_rng(0)
    P = pc_table[rng.choice(len(pc_table), min(len(pc_table), 8000), replace=False)]
    keep = np.ones(len(P), bool)
    for _ in range(5):
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c)[2][2]
        r = np.abs((P - c) @ n)
        keep = r < max(2.5 * np.median(r[keep]), 0.003)
    if n @ (-c) < 0:                       # point from the table towards the camera (origin)
        n = -n
    x = np.array([1.0, 0, 0]) - n[0] * n
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n]), c


_MODEL = None


def run(npz, thres=0.3, passes=5, z_min=0.10, z_max=0.60, fill_table=True, device=None, local_regions=True):
    """Grasps for every segment of a scene.npz. The model is loaded once per process.
    Writes grasps_cgn2.npz / grasps_cgn2.png next to scene.npz and returns {id: dict(scores, poses, contacts, widths)}.
    Poses are 4x4 in the camera (OpenCV) frame, Panda convention: z = approach, x = closing direction."""
    global _MODEL
    d = np.load(npz)
    depth, K, seg = d["depth"].astype(np.float32), d["K"].astype(np.float64), d["segmap"]
    depth[(depth < z_min) | (depth > z_max)] = 0
    if fill_table:
        depth, _ = _fill_table(depth, seg, z_min, z_max)
    pc, v, u = depth2pc(depth, K)
    lab = seg[v, u]
    R, _ = table_frame(pc[lab == 0])
    pw = pc @ R.T                                          # gravity-aligned, not yet centred

    if _MODEL is None:
        _MODEL, _ = core.load(device)
    t0 = time.time()
    res = {int(i): [] for i in np.unique(seg) if i > 0}
    # Local regions (as the original Contact-GraspNet --local_regions): one zoomed crop per object, cube side
    # 2 x object extent clipped to [0.2, 0.6] m, so small objects get many more of the 20000 input points.
    regions = [(list(res), np.ones(len(pw), bool))]       # full scene always; crops add to it
    if local_regions:
        for i in res:
            o = pw[lab == i]
            if len(o) < 20:
                continue
            lo, hi = np.percentile(o, 2, axis=0), np.percentile(o, 98, axis=0)
            c, size = (lo + hi) / 2, float(np.clip(2 * np.max(hi - lo), 0.2, 0.6))
            regions.append(([i], np.all(np.abs(pw - c) < size / 2, axis=1)))
    for objs, sel in regions:
        P, L = pw[sel], lab[sel]
        mean = P.mean(0)
        for s in range(passes):
            pts, G, conf, W, ids, fi = core.predict(_MODEL, P - mean, seed=s)
            plab = L[ids][fi]
            for i in objs:
                for j in np.nonzero((plab == i) & (conf > thres))[0]:
                    Tc = np.eye(4)
                    Tc[:3, :3] = R.T @ G[j][:3, :3]
                    Tc[:3, 3] = R.T @ (G[j][:3, 3] + mean)
                    res[i].append((conf[j], Tc, R.T @ (pts[j] + mean), W[j]))
    print(f"[cgn2] {len(pc)} points, {'full scene + local regions' if local_regions else 'full scene'}, {passes} passes, "
          f"{time.time() - t0:.1f}s, threshold {thres}", flush=True)
    up = R.T @ np.array([0, 0, 1.0])                      # table normal in the camera frame
    grasps, out = {}, {"K": K, "segmap": seg, "table_up": up}
    for i, lst in res.items():
        lst.sort(key=lambda r: -r[0])
        g = dict(scores=np.array([r[0] for r in lst]), poses=np.array([r[1] for r in lst]).reshape(-1, 4, 4),
                 contacts=np.array([r[2] for r in lst]).reshape(-1, 3), widths=np.array([r[3] for r in lst]))
        grasps[i] = g
        for k, val in g.items():
            out[f"obj{i}_{k}"] = val
        if len(lst):
            T = g["poses"][0]
            tilt = np.degrees(np.arccos(np.clip(-T[:3, 2] @ up, -1, 1)))
            print(f"  object {i}: {len(lst)} grasps, best {g['scores'][0]:.2f}, tilt {tilt:.0f} deg, "
                  f"xyz_cam=({T[0, 3]:+.3f},{T[1, 3]:+.3f},{T[2, 3]:+.3f}) m", flush=True)
        else:
            print(f"  object {i}: 0 grasps", flush=True)
    cap = os.path.dirname(os.path.abspath(npz))
    np.savez(os.path.join(cap, "grasps_cgn2.npz"), **out)
    if "rgb" in d.files:
        vis = {i: dict(g, tips=[_tips(T, pc[lab == i]) for T in g["poses"][:3]]) for i, g in grasps.items()}
        _draw(d["rgb"], K, vis, os.path.join(cap, "grasps_cgn2.png"))
    return grasps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=None, help="default: newest outputs/capture_*/scene.npz")
    ap.add_argument("--thres", type=float, default=0.3)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--z_min", type=float, default=0.10)
    ap.add_argument("--z_max", type=float, default=0.60)
    ap.add_argument("--no_fill_table", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--full_scene", action="store_true", help="whole scene only (no per-object crops): faster, fewer grasps")
    a = ap.parse_args()
    if a.npz is None:
        import glob
        found = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "capture_*", "scene.npz")))
        if not found:
            sys.exit("No outputs/capture_*/scene.npz - take a capture first.")
        a.npz = found[-1]
    print(f"[cgn2] scene={a.npz}")
    run(a.npz, a.thres, a.passes, a.z_min, a.z_max, not a.no_fill_table, a.device, not a.full_scene)
    print(f"[cgn2] saved grasps_cgn2.npz and grasps_cgn2.png in {os.path.dirname(os.path.abspath(a.npz))}")


if __name__ == "__main__":
    main()
PYEOF
python3 -c "import ast; ast.parse(open('cgn2_scene.py.new').read())" || { rm cgn2_scene.py.new; echo "ABORT: new file broken, nothing changed"; exit 1; }
if [ -f cgn2_scene.py ] && cmp -s cgn2_scene.py cgn2_scene.py.new; then rm cgn2_scene.py.new; echo "cgn2_scene.py unchanged"
else [ -f cgn2_scene.py ] && cp cgn2_scene.py cgn2_scene.py.bak_draw; mv cgn2_scene.py.new cgn2_scene.py; echo "cgn2_scene.py updated (old version: cgn2_scene.py.bak_draw)"; fi
python3 cgn2_scene.py 2>&1 | grep -E "^\[cgn2\]|  object|Error"
EOF
)"
fi
