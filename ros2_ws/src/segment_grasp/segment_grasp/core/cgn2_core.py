"""cgn-pytorch (sebbyjp) without pyg-lib / torch-cluster: pure-torch fps / radius / knn_interpolate."""
import os
import sys
import types

import numpy as np

DEPS = os.environ.get("CGN2_DEPS", os.path.expanduser("~/data/segment_grasp/models/cgn2_deps"))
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
