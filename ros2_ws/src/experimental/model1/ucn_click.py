#!/usr/bin/env python3
import os, sys, time, json, threading
import numpy as np, cv2, torch
import torch.backends.cudnn as cudnn
ROOT = os.path.expanduser('~/data/UnseenObjectClustering')
CAP = os.path.expanduser('~/data/ucn_captures')
sys.path.insert(0, os.path.join(ROOT, 'lib')); os.chdir(ROOT)
from fcn.config import cfg, cfg_from_file
from fcn.test_dataset import test_sample
import networks
from utils import mask as util_
import rclpy, message_filters
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo

cfg_from_file('experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml')
cfg.TEST.VISUALIZE = False
if len(cfg.TEST.CLASSES) == 0: cfg.TEST.CLASSES = cfg.TRAIN.CLASSES
np.random.seed(cfg.RNG_SEED)
cfg.gpu_id = 0; cfg.device = torch.device('cuda:0'); cfg.instance_id = 0; cfg.MODE = 'TEST'
CK = 'data/checkpoints/seg_resnet34_8s_embedding_cosine_rgbd_add'
def load(p):
    d = torch.load(p)
    n = networks.__dict__['seg_resnet34_8s_embedding'](2, cfg.TRAIN.NUM_UNITS, d).cuda(device=cfg.device)
    n = torch.nn.DataParallel(n, device_ids=[0]).cuda(device=cfg.device); n.eval(); return n
cudnn.benchmark = True
print('loading UCN...', flush=True)
net = load(CK + '_sampling_epoch_16.checkpoint.pth')
net_crop = load(CK + '_crop_sampling_epoch_16.checkpoint.pth')
PIXEL_MEAN = torch.tensor(cfg.PIXEL_MEANS / 255.0).float()

def to_np(m):
    if m.encoding in ('rgb8', 'bgr8'):
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    if m.encoding == '16UC1':
        return np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)
    raise RuntimeError('unsupported encoding ' + m.encoding)

def color_bgr(m):
    a = to_np(m)
    return np.ascontiguousarray(a if m.encoding == 'bgr8' else a[:, :, ::-1])

rclpy.init()
probe = Node('ucn_probe'); t0 = time.time(); depth_topic = None
while time.time() - t0 < 60 and depth_topic is None:
    if '/camera/d405/color/image_raw' in dict(probe.get_topic_names_and_types()):
        time.sleep(3); names = dict(probe.get_topic_names_and_types())
        for t in ('/camera/d405/aligned_depth_to_color/image_raw', '/camera/d405/depth/image_rect_raw'):
            if t in names: depth_topic = t; break
    rclpy.spin_once(probe, timeout_sec=0.5)
probe.destroy_node()
if depth_topic is None: sys.exit('camera topics not found, see ~/data/ucn_live/camera.log')
print('depth topic:', depth_topic, flush=True)

class N(Node):
    def __init__(self):
        super().__init__('ucn_click')
        self.lock = threading.Lock(); self.latest = None; self.K = None
        self.create_subscription(CameraInfo, '/camera/d405/color/camera_info', self.on_info, qos_profile_sensor_data)
        cs = message_filters.Subscriber(self, Image, '/camera/d405/color/image_raw', qos_profile=qos_profile_sensor_data)
        ds = message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], 5, 0.05)
        self.sync.registerCallback(self.on_pair)
    def on_info(self, m): self.K = list(m.k)
    def on_pair(self, c, d):
        with self.lock: self.latest = (c, d)

node = N()
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

def process(c, d):
    t1 = time.time()
    bgr = color_bgr(c); rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    dep_mm = to_np(d).copy(); dep = dep_mm.astype(np.float32) / 1000.0
    H, W = dep.shape; K = node.K
    fx, fy, px, py = K[0], K[4], K[2], K[5]
    idx = util_.build_matrix_of_indices(H, W)
    xyz = np.stack([(idx[..., 1] - px) * dep / fx, (idx[..., 0] - py) * dep / fy, dep], axis=-1)
    t = torch.from_numpy(bgr) / 255.0; t -= PIXEL_MEAN
    sample = {'image_color': t.permute(2, 0, 1).unsqueeze(0),
              'depth': torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0)}
    with torch.no_grad():
        out, ref = test_sample(sample, net, net_crop)
    lab = (ref if ref is not None else out).squeeze().cpu().numpy().astype(np.uint8)
    ov = np.ascontiguousarray(util_.visualize_segmentation(rgb, lab, return_rgb=True)).astype(np.uint8)
    ov_bgr = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
    ids = [int(i) for i in np.unique(lab) if i != 0]
    lab_col = cv2.applyColorMap((lab.astype(np.float32) * (255.0 / max(1, lab.max()))).astype(np.uint8), cv2.COLORMAP_JET)
    lab_col[lab == 0] = 0
    out_dir = os.path.join(CAP, time.strftime('%Y%m%d_%H%M%S')); os.makedirs(out_dir + '/masks', exist_ok=True)
    cv2.imwrite(out_dir + '/color.png', bgr)
    cv2.imwrite(out_dir + '/depth_mm.png', dep_mm)
    cv2.imwrite(out_dir + '/label.png', lab)
    cv2.imwrite(out_dir + '/label_color.png', lab_col)
    cv2.imwrite(out_dir + '/overlay.png', ov_bgr)
    objs = []
    for k in ids:
        m = (lab == k)
        cv2.imwrite(out_dir + '/masks/obj_%02d.png' % k, m.astype(np.uint8) * 255)
        ys, xs = np.nonzero(m); dv = dep[m]; dv = dv[dv > 0]
        objs.append({'id': k, 'area_px': int(m.sum()), 'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                     'median_depth_m': float(np.median(dv)) if dv.size else None})
    json.dump({'num_objects': len(ids), 'objects': objs, 'intrinsics': {'fx': fx, 'fy': fy, 'cx': px, 'cy': py},
               'width': W, 'height': H}, open(out_dir + '/summary.json', 'w'), indent=2)
    cv2.imshow('UCN result', ov_bgr); cv2.waitKey(1)
    print('saved %d objects in %.1fs -> %s' % (len(ids), time.time() - t1, out_dir), flush=True)

state = {'click': False}
def on_mouse(ev, x, y, flags, param):
    if ev == cv2.EVENT_LBUTTONDOWN: state['click'] = True
WIN = 'D405 live - click to segment, q to quit'
cv2.namedWindow(WIN); cv2.setMouseCallback(WIN, on_mouse)
print('live feed running. Click on the window to capture + segment. q or Esc to quit.', flush=True)
while rclpy.ok():
    with node.lock: pair = node.latest
    if pair is None or node.K is None:
        time.sleep(0.05); continue
    c, d = pair
    disp = color_bgr(c).copy()
    cv2.putText(disp, 'click = segment   q = quit', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow(WIN, disp)
    k = cv2.waitKey(30) & 0xFF
    if k in (ord('q'), 27): break
    if state['click']:
        state['click'] = False
        cv2.putText(disp, 'processing...', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow(WIN, disp); cv2.waitKey(1)
        try: process(c, d)
        except Exception as e: print('segmentation failed:', repr(e), flush=True)
        state['click'] = False
cv2.destroyAllWindows(); rclpy.shutdown()
