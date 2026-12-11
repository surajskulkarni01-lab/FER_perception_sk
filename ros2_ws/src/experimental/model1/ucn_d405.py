#!/usr/bin/env python3
import os, sys, time, threading
import numpy as np, cv2, torch
import torch.backends.cudnn as cudnn
ROOT = os.path.expanduser('~/data/UnseenObjectClustering')
OUT = os.path.expanduser('~/data/ucn_live')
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

def to_msg(a, enc, header):
    m = Image(); m.header = header; m.height, m.width = a.shape[:2]; m.encoding = enc
    m.is_bigendian = 0; m.step = a.shape[1] * (a.shape[2] if a.ndim == 3 else 1)
    m.data = np.ascontiguousarray(a).tobytes(); return m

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
        super().__init__('ucn_d405')
        self.lock = threading.Lock(); self.latest = None; self.K = None
        self.create_subscription(CameraInfo, '/camera/d405/color/camera_info', self.on_info, qos_profile_sensor_data)
        cs = message_filters.Subscriber(self, Image, '/camera/d405/color/image_raw', qos_profile=qos_profile_sensor_data)
        ds = message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], 5, 0.05)
        self.sync.registerCallback(self.on_pair)
        self.p_ov = self.create_publisher(Image, '/ucn/overlay', 1)
        self.p_lb = self.create_publisher(Image, '/ucn/label', 1)
    def on_info(self, m): self.K = list(m.k)
    def on_pair(self, c, d):
        with self.lock: self.latest = (c, d)

node = N()
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
print('running. Ctrl-C to stop. View: rviz2 -> Image display on /ucn/overlay, or ~/data/ucn_live/overlay.png', flush=True)
try:
    while rclpy.ok():
        with node.lock: pair = node.latest; node.latest = None
        if pair is None or node.K is None: time.sleep(0.01); continue
        c, d = pair; t1 = time.time()
        a = to_np(c)
        bgr = np.ascontiguousarray(a if c.encoding == 'bgr8' else a[:, :, ::-1])
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        dep = to_np(d).astype(np.float32) / 1000.0
        H, W = dep.shape
        fx, fy, px, py = node.K[0], node.K[4], node.K[2], node.K[5]
        idx = util_.build_matrix_of_indices(H, W)
        xyz = np.stack([(idx[..., 1] - px) * dep / fx, (idx[..., 0] - py) * dep / fy, dep], axis=-1)
        t = torch.from_numpy(bgr) / 255.0; t -= PIXEL_MEAN
        sample = {'image_color': t.permute(2, 0, 1).unsqueeze(0),
                  'depth': torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0)}
        with torch.no_grad():
            out, ref = test_sample(sample, net, net_crop)
        lab = (ref if ref is not None else out).squeeze().cpu().numpy().astype(np.uint8)
        ov = np.ascontiguousarray(util_.visualize_segmentation(rgb, lab, return_rgb=True)).astype(np.uint8)
        node.p_ov.publish(to_msg(ov, 'rgb8', c.header)); node.p_lb.publish(to_msg(lab, 'mono8', c.header))
        cv2.imwrite(OUT + '/overlay.png', cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        print('objects: %d   %.2fs/frame' % (len(np.unique(lab)) - 1, time.time() - t1), flush=True)
except KeyboardInterrupt:
    pass
rclpy.shutdown()
