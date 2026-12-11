C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then paste this again."; else
echo "Using container $C ($(docker ps --format '{{.Names}}' | head -n1))"
docker exec -it "$C" bash -ic "$(cat <<'EOF'
set -u
PKG=$HOME/ros2_ws/src/grasp_mobileSam
[ -d "$PKG" ] || { echo "ABORT: $PKG not found"; exit 1; }
if [ -d "$HOME/data" ] && [ -w "$HOME/data" ]; then DEPS=$HOME/data/cgn2/_deps; else DEPS=$HOME/cgn2/_deps; fi
export CGN2_DEPS=$DEPS
echo "[1/5] python check"
python3 -c "import torch, numpy, scipy, yaml, PIL, cv2; print('      torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__)" || { echo "ABORT: a base module is missing (see the error above)"; exit 1; }
echo "[2/5] pretrained cgn-pytorch 0.4.3 + deps -> $DEPS"
mkdir -p "$DEPS"
HAVE=$(python3 -c "import sys, importlib.util as u; sys.path.insert(0, '$DEPS'); print(' '.join(m for m in ('cgn_pytorch', 'torch_geometric') if u.find_spec(m)))")
case " $HAVE " in *" cgn_pytorch "*) ;; *) python3 -m pip install -q --no-deps --target "$DEPS" "cgn-pytorch==0.4.3" || { echo "ABORT: pip install cgn-pytorch failed (network?)"; exit 1; } ;; esac
case " $HAVE " in *" torch_geometric "*) ;; *) python3 -m pip install -q --no-deps --target "$DEPS" "torch_geometric==2.8.1" || { echo "ABORT: pip install torch_geometric failed"; exit 1; } ;; esac
MISSING=$(python3 -c "import sys, importlib.util as u; sys.path.insert(0, '$DEPS'); print(' '.join(m for m in ('xxhash', 'tqdm', 'trimesh', 'importlib_resources') if u.find_spec(m) is None))")
if [ -n "$MISSING" ]; then echo "      installing: $MISSING"; python3 -m pip install -q --no-deps --target "$DEPS" $MISSING || { echo "ABORT: pip install $MISSING failed"; exit 1; }; else echo "      deps present"; fi
echo "[3/5] grasp code -> $PKG/cgn2_core.py, cgn2_scene.py"
put() { if [ -f "$1" ] && cmp -s "$1" "$1.new"; then rm "$1.new"; echo "      $(basename "$1") unchanged"; else [ -f "$1" ] && cp "$1" "$1.bak"; mv "$1.new" "$1"; echo "      $(basename "$1") written"; fi; }
cat > "$PKG/cgn2_core.py.new" <<'PYEOF1'
"""cgn-pytorch (sebbyjp) without pyg-lib / torch-cluster: pure-torch fps / radius / knn_interpolate."""
import os
import sys
import types

import numpy as np

DEPS = os.environ.get("CGN2_DEPS", os.path.expanduser("~/data/cgn2/_deps"))
if os.path.isdir(DEPS) and DEPS not in sys.path:
    sys.path.insert(0, DEPS)

import torch


def _fps(pos, batch=None, ratio=0.5, random_start=True, **_):
    batch = torch.zeros(len(pos), dtype=torch.long, device=pos.device) if batch is None else batch
    out = []
    for b in torch.unique(batch):
        ids = torch.nonzero(batch == b).flatten()
        p = pos[ids]
        n = len(p)
        m = max(1, int(np.ceil(float(ratio) * n)))
        sel = torch.empty(m, dtype=torch.long, device=pos.device)
        sel[0] = torch.randint(n, (1,)).item() if random_start else 0
        d = torch.full((n,), float("inf"), device=pos.device)
        for i in range(1, m):
            d = torch.minimum(d, ((p - p[sel[i - 1]]) ** 2).sum(1))
            sel[i] = torch.argmax(d)
        out.append(ids[sel])
    return torch.cat(out)


def _radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32, **_):
    """Same rule as torch-cluster's CUDA kernel (radius_cuda.cu): for each y point, the x points with
    squared distance < r*r, scanned in index order, at most max_num_neighbors."""
    rows, cols = [], []
    bx = torch.zeros(len(x), dtype=torch.long, device=x.device) if batch_x is None else batch_x
    by = torch.zeros(len(y), dtype=torch.long, device=y.device) if batch_y is None else batch_y
    for s in range(0, len(y), 256):
        yy = y[s:s + 256]
        d2 = ((x[None, :, :] - yy[:, None, :]) ** 2).sum(-1)
        ok = (d2 < r * r) & (by[s:s + 256, None] == bx[None, :])
        ok &= torch.cumsum(ok.int(), 1) <= max_num_neighbors
        rr, cc = torch.nonzero(ok, as_tuple=True)
        rows.append(rr + s)
        cols.append(cc)
    return torch.cat(rows), torch.cat(cols)


def _knn_interpolate(x, pos_x, pos_y, batch_x=None, batch_y=None, k=3, **_):
    bx = torch.zeros(len(pos_x), dtype=torch.long, device=x.device) if batch_x is None else batch_x
    by = torch.zeros(len(pos_y), dtype=torch.long, device=x.device) if batch_y is None else batch_y
    out = []
    for s in range(0, len(pos_y), 512):
        d2 = ((pos_y[s:s + 512, None, :] - pos_x[None, :, :]) ** 2).sum(-1)
        d2 = d2.masked_fill(by[s:s + 512, None] != bx[None, :], float("inf"))
        kk = min(k, len(pos_x))
        dist, idx = torch.topk(d2, kk, dim=1, largest=False)
        w = 1.0 / dist.clamp(min=1e-16)
        out.append((x[idx] * w[..., None]).sum(1) / w.sum(1, keepdim=True))
    return torch.cat(out)


def _build_6d_grasps(self, contact_pts, z1, z2, w, gripper_depth=0.1034, width_labels=None):
    """Vectorised copy of CGN.build_6d_grasps (same maths, no per-point Python loop)."""
    base = z1 / torch.linalg.norm(z1, dim=1, keepdim=True)
    inner = torch.sum(base * z2, dim=1, keepdim=True)
    appr = (z2 - inner * base) / torch.linalg.norm(z2, dim=1, keepdim=True)
    x = base / torch.linalg.norm(base, dim=1, keepdim=True)
    z = appr / torch.linalg.norm(appr, dim=1, keepdim=True)
    y = torch.linalg.cross(z, x, dim=1)
    y = y / torch.linalg.norm(y, dim=1, keepdim=True)
    G = torch.eye(4, device=contact_pts.device, dtype=contact_pts.dtype).repeat(len(contact_pts), 1, 1)
    G[:, :3, 0], G[:, :3, 1], G[:, :3, 2] = x, y, z
    G[:, :3, 3] = contact_pts - gripper_depth * z + (w.reshape(len(contact_pts), -1)[:, :1] / 2) * x
    return G.to(self.device)


def load(device=None, fast=True):
    for name in ("meshcat", "meshcat.geometry", "meshcat.transformations"):   # visualiser only
        sys.modules.setdefault(name, types.ModuleType(name))
    import torch_geometric.nn as tgnn
    tgnn.fps, tgnn.radius, tgnn.knn_interpolate = _fps, _radius, _knn_interpolate
    from cgn_pytorch.contact_graspnet import CGN
    if fast:
        CGN.build_6d_grasps = _build_6d_grasps
    from cgn_pytorch.util import config_utils
    import cgn_pytorch
    root = os.path.dirname(cgn_pytorch.__file__)
    cfg = config_utils.load_config()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = CGN(cfg, dev).to(dev)
    ck = torch.load(os.path.join(root, "checkpoints", "current.pth"), map_location=dev, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict(model, pcd, n_in=20000, n_fps=2048, seed=0):
    """pcd: Nx3, gravity-aligned (z up), mean-centred. Returns points (M,3), grasps (M,4,4), conf (M), widths (M)."""
    g = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ids = g.choice(len(pcd), min(n_in, len(pcd)), replace=False)
    p = torch.as_tensor(pcd[ids], dtype=torch.float32, device=model.device)
    batch = torch.zeros(len(p), dtype=torch.long, device=model.device)
    fps_idx = _fps(p, batch, n_fps / len(p))
    pts, grasps, conf, widths, _, _ = model(p[:, 3:], pcd_poses=p[:, :3], batch=batch, idxs=fps_idx,
                                            gripper_depth=0.1034, gripper_width=0.08)
    conf = torch.sigmoid(conf).reshape(-1).cpu().numpy()
    grasps = torch.flatten(grasps, 0, 1).cpu().numpy()
    widths = torch.flatten(widths, 0, 1).cpu().numpy().reshape(-1)
    pts = torch.flatten(pts, 0, 1).cpu().numpy()
    return pts, grasps, conf, widths, ids, fps_idx.cpu().numpy()
PYEOF1
put "$PKG/cgn2_core.py"
cat > "$PKG/cgn2_scene.py.new" <<'PYEOF2'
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


def _draw(rgb, K, grasps, path, top=5):
    """Project the top grasps of each object as Panda gripper outlines onto the image (BGR png)."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1])
    for oid, g in grasps.items():
        hsv = np.uint8([[[(int(oid) * 37) % 180, 230, 255]]])             # same colours as visualization.py
        col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for r, (T, w) in enumerate(zip(g["poses"][:top], g["widths"][:top])):
            h = max(float(w), 0.01) / 2
            pts = np.array([[0, 0, 0], [0, 0, 0.066], [-h, 0, 0.066], [h, 0, 0.066],
                            [-h, 0, 0.1034], [h, 0, 0.1034]])
            P = (T[:3, :3] @ pts.T).T + T[:3, 3]
            if np.any(P[:, 2] <= 0.01):
                continue
            uv = (K @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)
            th = 3 if r == 0 else 1
            for a, b in ((0, 1), (2, 3), (2, 4), (3, 5)):
                cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, th, cv2.LINE_AA)
        if len(g["poses"]):
            c = g["contacts"][0]
            u, v = (K @ (c / c[2]))[:2].round().astype(int)
            cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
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
        vis = {i: dict(g, widths=np.full(len(g["scores"]), 0.08)) for i, g in grasps.items()}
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
PYEOF2
put "$PKG/cgn2_scene.py"
echo "[4/5] hook grasps into main.py (after every capture) + GRASP_* in config.py"
cat > /tmp/patch_grasp_hook.py <<'PYEOF3'
"""Add the Contact-GraspNet hook to grasp_mobilesam (main.py + config.py). Idempotent, keeps .bak_grasp copies,
every anchor must match exactly once or nothing is written."""
import shutil
import sys
from pathlib import Path

PKG = Path(sys.argv[1])
main_py, cfg_py = PKG / "main.py", PKG / "config.py"
main_s, cfg_s = main_py.read_text(), cfg_py.read_text()

CFG_ADD = '''
# ---- Grasp prediction (pretrained Contact-GraspNet: cgn-pytorch) ----
GRASP_ENABLE = True               # run grasp prediction after every capture
GRASP_THRES = 0.3                 # min confidence of a grasp (0..1)
GRASP_PASSES = 5                  # forward passes (more = more grasp candidates, slower)
GRASP_LOCAL_REGIONS = True        # also one zoomed crop per object (more/better grasps on small objects, slower)
'''

HELPER = '''def _grasps(npz):
    """Pretrained Contact-GraspNet (cgn-pytorch) on the capture just saved. Never breaks segmentation."""
    try:
        import sys
        if str(C.ROOT) not in sys.path:
            sys.path.insert(0, str(C.ROOT))
        import cgn2_scene
        print("[cgn2] predicting grasps...", flush=True)
        cgn2_scene.run(str(npz), C.GRASP_THRES, C.GRASP_PASSES, C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M,\n                        local_regions=getattr(C, "GRASP_LOCAL_REGIONS", True))
    except Exception:
        print("[cgn2] grasp prediction failed (segmentation results are saved):")
        traceback.print_exc()


def save_results(frame, depth, objs, layer, dbg, K=None):
'''

A1 = "def save_results(frame, depth, objs, layer, dbg, K=None):\n"
A2 = "                 segmap=instance_map.astype(np.int32))\n    return out_dir\n"
B2 = ("                 segmap=instance_map.astype(np.int32))\n"
      "    if getattr(C, \"GRASP_ENABLE\", False) and (out_dir / \"scene.npz\").exists():\n"
      "        _grasps(out_dir / \"scene.npz\")\n"
      "    return out_dir\n")

changed = False
OLD_CALL = "cgn2_scene.run(str(npz), C.GRASP_THRES, C.GRASP_PASSES, C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M)\n"
NEW_CALL = ("cgn2_scene.run(str(npz), C.GRASP_THRES, C.GRASP_PASSES, C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M,\n"
            "                        local_regions=getattr(C, \"GRASP_LOCAL_REGIONS\", True))\n")
if "def _grasps(" in main_s and main_s.count(OLD_CALL) == 1:
    main_s = main_s.replace(OLD_CALL, NEW_CALL)               # upgrade the first version of the hook
    changed = True
elif "def _grasps(" in main_s:
    print("      main.py: hook already present")
else:
    for name, a in (("save_results def line", A1), ("end of save_results", A2)):
        n = main_s.count(a)
        if n != 1:
            sys.exit(f"ABORT: main.py anchor '{name}' found {n} times (expected 1). Nothing changed.")
    if "import traceback\n" not in main_s:
        sys.exit("ABORT: main.py has no 'import traceback'. Nothing changed.")
    main_s = main_s.replace(A1, HELPER).replace(A2, B2)
    changed = True

if "GRASP_LOCAL_REGIONS" in cfg_s:
    print("      config.py: GRASP_* already present")
    cfg_new = None
elif "GRASP_ENABLE" in cfg_s:
    cfg_new = cfg_s.rstrip("\n") + "\nGRASP_LOCAL_REGIONS = True        # also one zoomed crop per object (more/better grasps on small objects, slower)\n"
else:
    cfg_new = cfg_s.rstrip("\n") + "\n" + CFG_ADD

if changed:
    if not main_py.with_suffix(".py.bak_grasp").exists():          # keep the very first original
        shutil.copy2(main_py, main_py.with_suffix(".py.bak_grasp"))
    main_py.write_text(main_s)
    print("      main.py: hook added/updated (backup main.py.bak_grasp)")
if cfg_new is not None:
    if not cfg_py.with_suffix(".py.bak_grasp").exists():          # keep the very first original
        shutil.copy2(cfg_py, cfg_py.with_suffix(".py.bak_grasp"))
    cfg_py.write_text(cfg_new)
    print("      config.py: GRASP_* added/updated (backup config.py.bak_grasp)")
PYEOF3
python3 /tmp/patch_grasp_hook.py "$PKG" || exit 1
echo "[5/5] check: grasps on the newest existing capture"
if ls "$PKG"/outputs/capture_*/scene.npz >/dev/null 2>&1; then
  cd "$PKG" && python3 cgn2_scene.py 2>&1 | grep -vE "Warning|warnings.warn|torch.cross|linalg.cross|Cross.cpp|grasp_y = |Initializing net|net initialized"
else echo "      no capture yet - skipped"; fi
echo "DONE. Launch the app as usual; every click now also writes grasps_cgn2.npz/png into the capture folder."
EOF
)"
fi
