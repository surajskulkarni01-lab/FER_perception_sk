"""PyTorch re-implementation of NVIDIA Contact-GraspNet (NVlabs/contact_graspnet, contact_graspnet.get_model,
asymmetric_model=True, input_normals=False, bin_offsets=True) for NVIDIA's pretrained weights converted to .npz.

Layer-for-layer copy of the TensorFlow graph (pointnet2/utils/pointnet_util.py + tf_util.py):
  conv = 1x1 conv + bias -> batch norm (eps 1e-3, moving stats) -> ReLU ; dropout = identity at test time.
Custom ops follow the CUDA/C++ kernels in pointnet2/tf_ops:
  farthest_point_sample : start at index 0, next = argmax of min squared distance
  query_ball_point      : first nsample points (index order) with sqrt(d2) < radius, padded with the first hit
  three_nn              : 3 nearest by squared distance, ties -> lower index
Weights: NVIDIA Source Code License (non-commercial research use).
"""
import numpy as np
import torch
import torch.nn.functional as F

EPS_BN = 1e-3


# ------------------------------------------------------------------ custom ops (pure torch)
def fps(xyz, m):
    """xyz (B,N,3) -> idx (B,m) long. Same rule as farthestpointsamplingKernel."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    temp = torch.full((B, N), 1e38, device=xyz.device)
    old = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for j in range(1, m):
        p = xyz[ar, old]                                            # (B,3)
        d = ((xyz[..., 0] - p[:, 0:1]) ** 2 + (xyz[..., 1] - p[:, 1:2]) ** 2) + (xyz[..., 2] - p[:, 2:3]) ** 2
        temp = torch.minimum(temp, d)
        old = torch.argmax(temp, dim=1)
        idx[:, j] = old
    return idx


def ball_query(radius, nsample, xyz, new_xyz, chunk=256):
    """-> idx (B,M,nsample). Same rule as query_ball_point_gpu."""
    B, N, _ = xyz.shape
    M = new_xyz.shape[1]
    out = torch.zeros(B, M, nsample, dtype=torch.long, device=xyz.device)
    for b in range(B):
        x = xyz[b]
        for s in range(0, M, chunk):
            c = new_xyz[b, s:s + chunk]
            d2 = ((c[:, None, 0] - x[None, :, 0]) ** 2 + (c[:, None, 1] - x[None, :, 1]) ** 2) + (c[:, None, 2] - x[None, :, 2]) ** 2
            ok = torch.clamp(torch.sqrt(d2), min=1e-20) < radius
            cnt = torch.cumsum(ok.int(), 1)
            sel = ok & (cnt <= nsample)
            first = torch.argmax(ok.int(), 1)                       # first hit (always exists: centre is in xyz)
            idx = first[:, None].repeat(1, nsample)
            r, k = torch.nonzero(sel, as_tuple=True)
            idx[r, cnt[r, k] - 1] = k
            out[b, s:s + chunk] = idx
    return out


def three_nn(xyz1, xyz2):
    """xyz1 (B,n,3), xyz2 (B,m,3) -> squared dist (B,n,3), idx (B,n,3). Same rule as threenn_cpu."""
    B, n, _ = xyz1.shape
    m = xyz2.shape[1]
    d2 = ((xyz1[:, :, None, 0] - xyz2[:, None, :, 0]) ** 2 + (xyz1[:, :, None, 1] - xyz2[:, None, :, 1]) ** 2) \
        + (xyz1[:, :, None, 2] - xyz2[:, None, :, 2]) ** 2
    k = min(3, m)
    order = torch.sort(d2, dim=2, stable=True).indices[:, :, :k]
    dist = torch.gather(d2, 2, order)
    if k < 3:                                                       # kernel: unused slots keep 1e40 (inf in float) and index 0
        pad = 3 - k
        dist = torch.cat([dist, torch.full((B, n, pad), float("inf"), device=xyz1.device)], 2)
        order = torch.cat([order, torch.zeros(B, n, pad, dtype=torch.long, device=xyz1.device)], 2)
    return dist, order


def gather(points, idx):
    """points (B,N,C), idx (B,...) -> (B,...,C)"""
    B = points.shape[0]
    flat = idx.reshape(B, -1)
    g = torch.gather(points, 1, flat[..., None].expand(-1, -1, points.shape[-1]))
    return g.reshape(*idx.shape, points.shape[-1])


# ------------------------------------------------------------------ network
class NVContactGraspNet(torch.nn.Module):
    def __init__(self, weights, cfg):
        super().__init__()
        self.cfg = cfg
        for k, v in weights.items():
            self.register_buffer(k.replace("/", "__"), torch.as_tensor(np.asarray(v, dtype=np.float32)))

    def _p(self, name):
        return getattr(self, name.replace("/", "__"))

    def conv(self, x, scope, bn=True, relu=True):
        W = self._p(scope + "/weights")
        W = W.reshape(-1, W.shape[-2], W.shape[-1])[0]                # (cin, cout)
        y = x @ W + self._p(scope + "/biases")
        if bn:
            y = (y - self._p(scope + "/bn/moving_mean")) / torch.sqrt(self._p(scope + "/bn/moving_variance") + EPS_BN) \
                * self._p(scope + "/bn/gamma") + self._p(scope + "/bn/beta")
        return F.relu(y) if relu else y

    def sa_msg(self, xyz, points, cfg, scope):
        new_xyz = gather(xyz, fps(xyz, cfg["npoint"]))
        outs = []
        for i, (r, ns, mlp) in enumerate(zip(cfg["radius_list"], cfg["nsample_list"], cfg["mlp_list"])):
            idx = ball_query(r, ns, xyz, new_xyz)
            g = gather(xyz, idx) - new_xyz[:, :, None, :]
            if points is not None:
                g = torch.cat([gather(points, idx), g], -1)            # features first, then xyz (as TF msg)
            for j in range(len(mlp)):
                g = self.conv(g, f"{scope}/conv{i}_{j}")
            outs.append(g.max(dim=2).values)
        return new_xyz, torch.cat(outs, -1)

    def sa_all(self, xyz, points, mlp, scope):
        g = torch.cat([xyz, points], -1)                              # xyz first (as TF group_all), not centred
        for i in range(len(mlp)):
            g = self.conv(g, f"{scope}/conv{i}")
        return torch.zeros(xyz.shape[0], 1, 3, device=xyz.device), g.max(dim=1, keepdim=True).values

    def fp(self, xyz1, xyz2, points1, points2, mlp, scope):
        dist, idx = three_nn(xyz1, xyz2)
        dist = torch.clamp(dist, min=1e-10)
        inv = 1.0 / dist
        w = inv / inv.sum(2, keepdim=True)
        interp = (gather(points2, idx) * w[..., None]).sum(2)
        x = torch.cat([interp, points1], -1) if points1 is not None else interp
        for i in range(len(mlp)):
            x = self.conv(x, f"{scope}/conv_{i}")
        return x

    @staticmethod
    def l2n(x):
        return x / torch.sqrt(torch.clamp((x * x).sum(-1, keepdim=True), min=1e-12))

    @torch.no_grad()
    def forward(self, pc):
        """pc (B,N,3) internal coords, centred. Returns dict like end_points of get_model."""
        m = self.cfg["MODEL"]
        sa = m["pointnet_sa_modules_msg"]
        fpm = m["pointnet_fp_modules"]
        l0 = pc.to(torch.float32)                                     # TF placeholder is float32
        l1_xyz, l1 = self.sa_msg(l0, None, sa[0], "layer1")
        l2_xyz, l2 = self.sa_msg(l1_xyz, l1, sa[1], "layer2")
        l3_xyz, l3 = self.sa_msg(l2_xyz, l2, sa[2], "layer3")
        l4_xyz, l4 = self.sa_all(l3_xyz, l3, m["pointnet_sa_module"]["mlp"], "layer4")
        l3 = self.fp(l3_xyz, l4_xyz, l3, l4, fpm[0]["mlp"], "fa_layer1")
        l2 = self.fp(l2_xyz, l3_xyz, l2, l3, fpm[1]["mlp"], "fa_layer2")
        l1 = self.fp(l1_xyz, l2_xyz, l1, l2, fpm[2]["mlp"], "fa_layer3")
        feat = l1
        gdir = self.l2n(self.conv(self.conv(feat, "fc1"), "fc3", bn=False, relu=False))
        app = self.conv(self.conv(feat, "fc1_app"), "fc3_app", bn=False, relu=False)
        app = self.l2n(app - (gdir * app).sum(-1, keepdim=True) * gdir)
        off = self.conv(self.conv(feat, "fc1_off"), "fc2_off", bn=False, relu=False)
        seg = self.conv(self.conv(feat, "fc1_seg"), "fc2_seg", bn=False, relu=False)
        return dict(grasp_dir_head=gdir, approach_dir_head=app, grasp_offset_head=off,
                    binary_seg_head=seg, binary_seg_pred=torch.sigmoid(seg), pred_points=l1_xyz)


def load(npz_path, cfg, device=None):
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    w = dict(np.load(npz_path, allow_pickle=False))
    return NVContactGraspNet(w, cfg).to(dev).eval(), dev
