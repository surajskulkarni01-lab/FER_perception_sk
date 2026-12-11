import os, glob, json, numpy as np, cv2, torch
exec(open(os.path.expanduser('~/data/ucn_live/ucn_tune.py')).read().split('caps = ')[0])
S['thr'] = 0.8; S['seeds'] = 100; cfg.TRAIN.EMBEDDING_ALPHA = 0.02
def cnt(x): return len(np.unique(x.squeeze().cpu().numpy())) - 1
for cap in sorted(glob.glob(os.path.expanduser('~/data/ucn_captures/*/'))):
    name = os.path.basename(cap.rstrip('/'))
    bgr = cv2.imread(cap + 'color.png'); dep = cv2.imread(cap + 'depth_mm.png', cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
    K = json.load(open(cap + 'summary.json'))['intrinsics']; H, W = dep.shape
    idx = util_.build_matrix_of_indices(H, W)
    xyz = np.stack([(idx[..., 1] - K['cx']) * dep / K['fx'], (idx[..., 0] - K['cy']) * dep / K['fy'], dep], axis=-1)
    t = torch.from_numpy(bgr) / 255.0; t -= PM
    sample = {'image_color': t.permute(2, 0, 1).unsqueeze(0), 'depth': torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0)}
    np.random.seed(0)
    with torch.no_grad():
        o1, _ = td.test_sample(sample, net, None)
        np.random.seed(0)
        o2, r2 = td.test_sample(sample, net, net_crop)
    n1 = cnt(o1); n2 = cnt(r2 if r2 is not None else o2)
    print('%s  stage1_only=%d  after_refine=%d' % (name, n1, n2), flush=True)
    if n1 > 0:
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        ov = np.ascontiguousarray(util_.visualize_segmentation(rgb, o1.squeeze().cpu().numpy().astype(np.uint8), return_rgb=True)).astype(np.uint8)
        cv2.imwrite('%s/%s_stage1_n%d.png' % (OUT, name, n1), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
