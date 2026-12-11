# Run on the Orin HOST with the container running:  bash run_speedup.sh
# Installs the batched grasp code (same results, fewer GPU steps; also the clearer grasp drawing),
# then measures old way (--batch 1) vs new (--batch 10) on the newest capture and checks the results match.
C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then run this again."; else
docker exec -it "$C" bash -ic "$(cat <<'EOF'
PKG=$HOME/ros2_ws/src/grasp_mobileSam
cd "$PKG" || { echo "ABORT: $PKG not found"; exit 1; }
cat > cgn2_core.py.new <<'PYEOF1'
"""cgn-pytorch (sebbyjp) without pyg-lib / torch-cluster: pure-torch fps / radius / knn_interpolate."""
import os
import sys
import types

import numpy as np

DEPS = os.environ.get("CGN2_DEPS", os.path.expanduser("~/data/cgn2/_deps"))
if os.path.isdir(DEPS) and DEPS not in sys.path:
    sys.path.insert(0, DEPS)

import torch


_GENS = None          # per-batch torch.Generator list during predict_batch (same random starts as separate runs)


def _seg(batch, B):
    """Start offsets of each batch segment (PyG batches are sorted)."""
    counts = torch.bincount(batch, minlength=B)
    return [0] + torch.cumsum(counts, 0).tolist()


def _fps(pos, batch=None, ratio=0.5, random_start=True, **_):
    """Same rule as torch_cluster.fps, all batch members in parallel (one loop for the whole batch)."""
    batch = torch.zeros(len(pos), dtype=torch.long, device=pos.device) if batch is None else batch
    B = int(batch.max()) + 1 if len(batch) else 1
    off = _seg(batch, B)
    n = [off[b + 1] - off[b] for b in range(B)]
    ratios = list(ratio) if isinstance(ratio, (list, tuple)) else [ratio] * B
    m = [max(1, int(np.ceil(float(r) * k))) for r, k in zip(ratios, n)]
    starts = []
    for b in range(B):                               # random draws in the same order as before
        if not random_start:
            starts.append(0)
        elif _GENS is not None:
            starts.append(int(torch.randint(n[b], (1,), generator=_GENS[b]).item()))
        else:
            starts.append(int(torch.randint(n[b], (1,)).item()))
    N, M = max(n), max(m)
    P = torch.zeros(B, N, pos.shape[1], dtype=pos.dtype, device=pos.device)
    d = torch.full((B, N), float("inf"), dtype=pos.dtype, device=pos.device)
    for b in range(B):
        P[b, :n[b]] = pos[off[b]:off[b + 1]]
        d[b, n[b]:] = float("-inf")                  # padding never wins the argmax
    sel = torch.empty(B, M, dtype=torch.long, device=pos.device)
    cur = torch.tensor(starts, dtype=torch.long, device=pos.device)
    sel[:, 0] = cur
    ar = torch.arange(B, device=pos.device)
    for i in range(1, M):
        d = torch.minimum(d, ((P - P[ar, cur][:, None, :]) ** 2).sum(2))
        cur = torch.argmax(d, dim=1)
        sel[:, i] = cur
    return torch.cat([sel[b, :m[b]] + off[b] for b in range(B)])


def _radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32, **_):
    """Same rule as torch-cluster's CUDA kernel (radius_cuda.cu): for each y point, the x points of the same
    batch member with squared distance < r*r, scanned in index order, at most max_num_neighbors."""
    bx = torch.zeros(len(x), dtype=torch.long, device=x.device) if batch_x is None else batch_x
    by = torch.zeros(len(y), dtype=torch.long, device=y.device) if batch_y is None else batch_y
    B = int(max(bx.max(), by.max())) + 1
    ox, oy = _seg(bx, B), _seg(by, B)
    rows, cols = [], []
    for b in range(B):
        xs, ys = x[ox[b]:ox[b + 1]], y[oy[b]:oy[b + 1]]
        for s in range(0, len(ys), 256):
            yy = ys[s:s + 256]
            d2 = ((xs[None, :, :] - yy[:, None, :]) ** 2).sum(-1)
            ok = d2 < r * r
            ok &= torch.cumsum(ok.int(), 1) <= max_num_neighbors
            rr, cc = torch.nonzero(ok, as_tuple=True)
            rows.append(rr + s + oy[b])
            cols.append(cc + ox[b])
    return torch.cat(rows), torch.cat(cols)


def _knn_interpolate(x, pos_x, pos_y, batch_x=None, batch_y=None, k=3, **_):
    bx = torch.zeros(len(pos_x), dtype=torch.long, device=x.device) if batch_x is None else batch_x
    by = torch.zeros(len(pos_y), dtype=torch.long, device=x.device) if batch_y is None else batch_y
    B = int(max(bx.max(), by.max())) + 1
    ox, oy = _seg(bx, B), _seg(by, B)
    out = []
    for b in range(B):
        px_, xx = pos_x[ox[b]:ox[b + 1]], x[ox[b]:ox[b + 1]]
        py_ = pos_y[oy[b]:oy[b + 1]]
        for s in range(0, len(py_), 512):
            d2 = ((py_[s:s + 512, None, :] - px_[None, :, :]) ** 2).sum(-1)
            kk = min(k, len(px_))
            dist, idx = torch.topk(d2, kk, dim=1, largest=False)
            w = 1.0 / dist.clamp(min=1e-16)
            out.append((xx[idx] * w[..., None]).sum(1) / w.sum(1, keepdim=True))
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


def _sa_forward(self, x, pos, batch, sample=True, idx=None):
    """cgn_pytorch SAModule.forward, batch-safe. PyG's PointNetConv adds 'self loops' by INDEX (edge k->k for
    k < min(#sources, #targets)) after removing edges whose source index equals the target index. In a batch
    those indices cross batch members. Here the same rule is applied inside each batch member, so every
    member gets exactly the edges it gets when run alone (identical to the original for a single cloud)."""
    import cgn_pytorch.pointnet2 as pn
    if sample:
        idx = pn.fps(pos, batch, ratio=self.ratio)
    bdst = batch[idx]
    row, col = pn.radius(pos, pos[idx], self.r, batch, bdst, max_num_neighbors=64)
    B = int(batch.max()) + 1
    ox = torch.tensor(_seg(batch, B), device=pos.device)
    oy = torch.tensor(_seg(bdst, B), device=pos.device)
    keep = (col - ox[batch[col]]) != (row - oy[bdst[row]])           # = remove_self_loops, per member
    cols, rows = [col[keep]], [row[keep]]
    for b in range(B):                                                # = add_self_loops, per member
        k = torch.arange(int(min(ox[b + 1] - ox[b], oy[b + 1] - oy[b])), device=pos.device)
        cols.append(ox[b] + k)
        rows.append(oy[b] + k)
    edge_index = torch.stack([torch.cat(cols), torch.cat(rows)], dim=0)
    self.conv.add_self_loops = False
    x = self.conv(x, (pos, pos[idx]), edge_index)
    return x, pos[idx], bdst, idx


def load(device=None, fast=True):
    for name in ("meshcat", "meshcat.geometry", "meshcat.transformations"):   # visualiser only
        sys.modules.setdefault(name, types.ModuleType(name))
    import torch_geometric.nn as tgnn
    tgnn.fps, tgnn.radius, tgnn.knn_interpolate = _fps, _radius, _knn_interpolate
    from cgn_pytorch.contact_graspnet import CGN
    import cgn_pytorch.pointnet2 as pn
    pn.SAModule.forward = _sa_forward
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


@torch.no_grad()
def predict_batch(model, jobs, n_in=20000, n_fps=2048):
    """Several predict() runs in one forward pass. jobs: list of (pcd, seed).
    Gives the same samples and random starts as calling predict(model, pcd, seed=seed) for each job."""
    global _GENS
    ps, idss, gens = [], [], []
    for pcd, seed in jobs:
        ids = np.random.default_rng(seed).choice(len(pcd), min(n_in, len(pcd)), replace=False)
        idss.append(ids)
        ps.append(torch.as_tensor(pcd[ids], dtype=torch.float32, device=model.device))
        gens.append(torch.Generator().manual_seed(seed))
    p = torch.cat(ps)
    batch = torch.cat([torch.full((len(q),), b, dtype=torch.long, device=model.device) for b, q in enumerate(ps)])
    _GENS = gens
    try:
        fps_idx = _fps(p, batch, [n_fps / len(q) for q in ps])
        pts, grasps, conf, widths, _, _ = model(p[:, 3:], pcd_poses=p[:, :3], batch=batch, idxs=fps_idx,
                                                gripper_depth=0.1034, gripper_width=0.08)
    finally:
        _GENS = None
    conf = torch.sigmoid(conf)
    off = np.cumsum([0] + [len(q) for q in ps])
    fi = fps_idx.view(len(jobs), -1).cpu().numpy() - off[:-1, None]
    out = []
    for b in range(len(jobs)):
        out.append((pts[b].reshape(-1, 3).cpu().numpy(), grasps[b].reshape(-1, 4, 4).cpu().numpy(),
                    conf[b].reshape(-1).cpu().numpy(), widths[b].reshape(-1).cpu().numpy(), idss[b], fi[b]))
    return out
PYEOF1
cat > cgn2_scene.py.new <<'PYEOF2'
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


def run(npz, thres=0.3, passes=5, z_min=0.10, z_max=0.60, fill_table=True, device=None, local_regions=True, batch=10):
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
    # every (region, pass) is one model run; up to `batch` runs go through the GPU together (same results)
    jobs = []
    for objs, sel in regions:
        P, L = pw[sel], lab[sel]
        mean = P.mean(0)
        for s in range(passes):
            jobs.append((objs, P - mean, L, mean, s))
    for k in range(0, len(jobs), max(1, batch)):
        chunk = jobs[k:k + max(1, batch)]
        outs = core.predict_batch(_MODEL, [(Pc, s) for _, Pc, _, _, s in chunk])
        for (objs, _, L, mean, _), (pts, G, conf, W, ids, fi) in zip(chunk, outs):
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
    ap.add_argument("--batch", type=int, default=10, help="model runs per GPU batch (1 = one at a time, as before)")
    a = ap.parse_args()
    if a.npz is None:
        import glob
        found = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "capture_*", "scene.npz")))
        if not found:
            sys.exit("No outputs/capture_*/scene.npz - take a capture first.")
        a.npz = found[-1]
    print(f"[cgn2] scene={a.npz}")
    run(a.npz, a.thres, a.passes, a.z_min, a.z_max, not a.no_fill_table, a.device, not a.full_scene, a.batch)
    print(f"[cgn2] saved grasps_cgn2.npz and grasps_cgn2.png in {os.path.dirname(os.path.abspath(a.npz))}")


if __name__ == "__main__":
    main()
PYEOF2
for f in cgn2_core.py cgn2_scene.py; do
  python3 -c "import ast; ast.parse(open('$f.new').read())" || { rm -f cgn2_core.py.new cgn2_scene.py.new; echo "ABORT: new $f broken, nothing changed"; exit 1; }
done
for f in cgn2_core.py cgn2_scene.py; do
  if [ -f "$f" ] && cmp -s "$f" "$f.new"; then rm "$f.new"; echo "$f unchanged"
  else [ -f "$f" ] && [ ! -f "$f.bak_speed" ] && cp "$f" "$f.bak_speed"; mv "$f.new" "$f"; echo "$f updated (previous version: $f.bak_speed)"; fi
done
CAP=$(ls -d outputs/capture_*/ 2>/dev/null | tail -n1)
[ -n "$CAP" ] && [ -f "$CAP/scene.npz" ] || { echo "No capture yet - installed only."; exit 0; }
echo "--- old way (one model run at a time) ---"
python3 cgn2_scene.py "$CAP/scene.npz" --batch 1 2>&1 | grep -E "^\[cgn2\] [0-9]|Error"
cp "$CAP/grasps_cgn2.npz" /tmp/grasps_batch1.npz
echo "--- new way (10 model runs per GPU batch) ---"
python3 cgn2_scene.py "$CAP/scene.npz" --batch 10 2>&1 | grep -E "^\[cgn2\] [0-9]|Error"
python3 - "$CAP/grasps_cgn2.npz" <<'PY'
import sys, numpy as np
a, b = np.load("/tmp/grasps_batch1.npz"), np.load(sys.argv[1])
bad = [k[:-7] for k in a.files if k.endswith("_scores") and (len(a[k]) != len(b[k]) or
       (len(a[k]) and (np.abs(a[k] - b[k]).max() > 1e-4 or np.abs(a[k[:-7] + "_poses"] - b[k[:-7] + "_poses"]).max() > 1e-4)))]
print("RESULTS IDENTICAL (old way == new way)" if not bad else "RESULTS DIFFER for: " + ", ".join(bad))
PY
EOF
)"
fi
