"""cgn-pytorch (sebbyjp) without pyg-lib / torch-cluster: pure-torch fps / radius / knn_interpolate."""
import os
import sys
import types

import numpy as np

DEPS = os.environ.get("CGN2_DEPS", os.path.expanduser("~/data/segment_grasp/models/cgn2_deps"))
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
