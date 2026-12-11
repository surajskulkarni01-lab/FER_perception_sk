import os, sys, glob, json, itertools, numpy as np, cv2, torch
import torch.backends.cudnn as cudnn
ROOT = os.path.expanduser('~/data/UnseenObjectClustering')
OUT = os.path.expanduser('~/data/ucn_tune'); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'lib')); os.chdir(ROOT)
from fcn.config import cfg, cfg_from_file
import fcn.test_dataset as td
import networks
from utils import mask as util_
cfg_from_file('experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml')
cfg.TEST.VISUALIZE = False
if len(cfg.TEST.CLASSES) == 0: cfg.TEST.CLASSES = cfg.TRAIN.CLASSES
cfg.gpu_id = 0; cfg.device = torch.device('cuda:0'); cfg.instance_id = 0; cfg.MODE = 'TEST'
CK = 'data/checkpoints/seg_resnet34_8s_embedding_cosine_rgbd_add'
def load(p):
    d = torch.load(p)
    n = networks.__dict__['seg_resnet34_8s_embedding'](2, cfg.TRAIN.NUM_UNITS, d).cuda(device=cfg.device)
    n = torch.nn.DataParallel(n, device_ids=[0]).cuda(device=cfg.device); n.eval(); return n
cudnn.benchmark = True
net = load(CK + '_sampling_epoch_16.checkpoint.pth'); net_crop = load(CK + '_crop_sampling_epoch_16.checkpoint.pth')
PM = torch.tensor(cfg.PIXEL_MEANS / 255.0).float()
S = {'seeds': 100, 'thr': 0.8}
orig_cf, orig_ff = td.clustering_features, td.filter_labels_depth
td.clustering_features = lambda f, num_seeds=100: orig_cf(f, num_seeds=S['seeds'])
td.filter_labels_depth = lambda l, d, t: orig_ff(l, d, S['thr'])
caps = sorted(glob.glob(os.path.expanduser('~/data/ucn_captures/*/')))
print('captures found:', len(caps), flush=True)
for cap in caps:
    name = os.path.basename(cap.rstrip('/'))
    bgr = cv2.imread(cap + 'color.png'); dep = cv2.imread(cap + 'depth_mm.png', cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
    K = json.load(open(cap + 'summary.json'))['intrinsics']; H, W = dep.shape
    idx = util_.build_matrix_of_indices(H, W)
    xyz = np.stack([(idx[..., 1] - K['cx']) * dep / K['fx'], (idx[..., 0] - K['cy']) * dep / K['fy'], dep], axis=-1)
    t = torch.from_numpy(bgr) / 255.0; t -= PM
    sample = {'image_color': t.permute(2, 0, 1).unsqueeze(0), 'depth': torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0)}
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    for thr, seeds, alpha in itertools.product([0.8, 0.5, 0.0], [100, 300], [0.02, 0.01]):
        S['thr'] = thr; S['seeds'] = seeds; cfg.TRAIN.EMBEDDING_ALPHA = alpha; np.random.seed(0)
        with torch.no_grad(): out, ref = td.test_sample(sample, net, net_crop)
        lab = (ref if ref is not None else out).squeeze().cpu().numpy().astype(np.uint8)
        n = len(np.unique(lab)) - 1
        ov = np.ascontiguousarray(util_.visualize_segmentation(rgb, lab, return_rgb=True)).astype(np.uint8)
        cv2.imwrite('%s/%s_thr%.1f_seeds%d_alpha%.2f_n%d.png' % (OUT, name, thr, seeds, alpha, n), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        print('%s  filter=%.1f seeds=%3d alpha=%.2f -> %d objects' % (name, thr, seeds, alpha, n), flush=True)
