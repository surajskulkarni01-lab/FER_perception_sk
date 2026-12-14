#!/usr/bin/env python3
"""Click-to-segment UCN node for a RealSense D405.

Subscribes to color, aligned depth and camera info. On a mouse click in the live
window, or a call of the /ucn/segment service, the newest frame pair is segmented
with Unseen Object Clustering and the result is saved and published.
"""
import json
import os
import sys
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

CFG = 'experiments/cfgs/seg_resnet34_8s_embedding_cosine_rgbd_add_tabletop.yml'
CKPT = 'seg_resnet34_8s_embedding_cosine_rgbd_add'  # file prefix inside checkpoint_dir


def to_np(m):
    if m.encoding in ('rgb8', 'bgr8'):
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    if m.encoding == '16UC1':
        return np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)
    raise RuntimeError('unsupported image encoding ' + m.encoding)


def color_bgr(m):
    a = to_np(m)
    return np.ascontiguousarray(a if m.encoding == 'bgr8' else a[:, :, ::-1])


def to_msg(a, enc, header):
    m = Image()
    m.header = header
    m.height, m.width = a.shape[:2]
    m.encoding = enc
    m.is_bigendian = 0
    m.step = a.shape[1] * (a.shape[2] if a.ndim == 3 else 1)
    m.data = np.ascontiguousarray(a).tobytes()
    return m


class UcnNode(Node):
    def __init__(self):
        super().__init__('ucn_node')
        self.declare_parameter('ucn_root', '~/ros2_ws/src/deps/UnseenObjectClustering')  # UCN code
        self.declare_parameter('checkpoint_dir', '~/data/ucn/checkpoints')  # UCN weights
        self.declare_parameter('output_dir', '~/data/ucn/captures')
        self.declare_parameter('color_topic', '/camera/d405/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/d405/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/d405/color/camera_info')
        self.declare_parameter('show_window', False)
        root = os.path.expanduser(self.get_parameter('ucn_root').value)
        self.out_root = os.path.expanduser(self.get_parameter('output_dir').value)
        self.show_window = bool(self.get_parameter('show_window').value)

        self.lock = threading.Lock()
        self.proc_lock = threading.Lock()
        self.latest = None
        self.K = None
        self.click = False
        self.ckpt_dir = os.path.expanduser(self.get_parameter('checkpoint_dir').value)
        self._load_model(root)

        qos = qos_profile_sensor_data
        self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value, self._on_info, qos)
        cs = message_filters.Subscriber(
            self, Image, self.get_parameter('color_topic').value, qos_profile=qos)
        ds = message_filters.Subscriber(
            self, Image, self.get_parameter('depth_topic').value, qos_profile=qos)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], 5, 0.05)
        self.sync.registerCallback(self._on_pair)
        self.p_ov = self.create_publisher(Image, '/ucn/overlay', 1)
        self.p_lb = self.create_publisher(Image, '/ucn/label', 1)
        self.create_service(Trigger, '/ucn/segment', self._on_service)
        self.create_timer(5.0, self._warn_no_frames)
        self.get_logger().info('ready: click the window or call /ucn/segment')

    def _load_model(self, root):
        if not os.path.isdir(root):
            raise RuntimeError('ucn_root not found: ' + root)
        sys.path.insert(0, os.path.join(root, 'lib'))
        os.chdir(root)  # UCN uses paths relative to its repo
        import torch
        import torch.backends.cudnn as cudnn
        from fcn.config import cfg, cfg_from_file
        from fcn.test_dataset import test_sample
        import networks
        from utils import mask as util_
        self.torch, self.cfg, self.test_sample, self.util_ = torch, cfg, test_sample, util_
        self.get_logger().info('loading UCN from %s ...' % root)
        cfg_from_file(CFG)
        cfg.TEST.VISUALIZE = False
        if len(cfg.TEST.CLASSES) == 0:
            cfg.TEST.CLASSES = cfg.TRAIN.CLASSES
        np.random.seed(cfg.RNG_SEED)
        cfg.gpu_id = 0
        cfg.device = torch.device('cuda:0')
        cfg.instance_id = 0
        cfg.MODE = 'TEST'
        cudnn.benchmark = True

        def load(p):
            d = torch.load(p)
            n = networks.__dict__['seg_resnet34_8s_embedding'](2, cfg.TRAIN.NUM_UNITS, d)
            n = n.cuda(device=cfg.device)
            n = torch.nn.DataParallel(n, device_ids=[0]).cuda(device=cfg.device)
            n.eval()
            return n

        ck = os.path.join(self.ckpt_dir, CKPT)
        self.net = load(ck + '_sampling_epoch_16.checkpoint.pth')
        self.net_crop = load(ck + '_crop_sampling_epoch_16.checkpoint.pth')
        self.pixel_mean = torch.tensor(cfg.PIXEL_MEANS / 255.0).float()

    def _on_info(self, m):
        self.K = list(m.k)

    def _on_pair(self, c, d):
        with self.lock:
            self.latest = (c, d)

    def _warn_no_frames(self):
        if self.latest is None or self.K is None:
            self.get_logger().warn(
                'no camera frames yet; check the camera and the topic names (ros2 topic list)')

    def _on_service(self, req, res):
        res.success, res.message = self.segment()
        return res

    def segment(self):
        with self.lock:
            pair, K = self.latest, self.K
        if pair is None or K is None:
            return False, 'no camera frames yet'
        if not self.proc_lock.acquire(blocking=False):
            return False, 'busy'
        try:
            return True, self._process(pair[0], pair[1], K)
        except Exception as e:  # keep the node alive
            self.get_logger().error('segmentation failed: %r' % (e,))
            return False, repr(e)
        finally:
            self.proc_lock.release()

    def _process(self, c, d, K):
        torch, util_ = self.torch, self.util_
        t1 = time.time()
        bgr = color_bgr(c)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        dep_mm = to_np(d).copy()
        dep = dep_mm.astype(np.float32) / 1000.0
        H, W = dep.shape
        fx, fy, px, py = K[0], K[4], K[2], K[5]
        idx = util_.build_matrix_of_indices(H, W)
        xyz = np.stack([(idx[..., 1] - px) * dep / fx, (idx[..., 0] - py) * dep / fy, dep], axis=-1)
        t = torch.from_numpy(bgr) / 255.0
        t -= self.pixel_mean
        sample = {'image_color': t.permute(2, 0, 1).unsqueeze(0),
                  'depth': torch.from_numpy(xyz).permute(2, 0, 1).unsqueeze(0)}
        with torch.no_grad():
            out, ref = self.test_sample(sample, self.net, self.net_crop)
        lab = (ref if ref is not None else out).squeeze().cpu().numpy().astype(np.uint8)
        ov = np.ascontiguousarray(
            util_.visualize_segmentation(rgb, lab, return_rgb=True)).astype(np.uint8)
        ov_bgr = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
        ids = [int(i) for i in np.unique(lab) if i != 0]
        lab_col = cv2.applyColorMap(
            (lab.astype(np.float32) * (255.0 / max(1, lab.max()))).astype(np.uint8),
            cv2.COLORMAP_JET)
        lab_col[lab == 0] = 0

        out_dir = os.path.join(self.out_root, time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)
        cv2.imwrite(out_dir + '/color.png', bgr)
        cv2.imwrite(out_dir + '/depth_mm.png', dep_mm)
        cv2.imwrite(out_dir + '/label.png', lab)
        cv2.imwrite(out_dir + '/label_color.png', lab_col)
        cv2.imwrite(out_dir + '/overlay.png', ov_bgr)
        objs = []
        for k in ids:
            m = lab == k
            cv2.imwrite(out_dir + '/masks/obj_%02d.png' % k, m.astype(np.uint8) * 255)
            ys, xs = np.nonzero(m)
            dv = dep[m]
            dv = dv[dv > 0]
            objs.append({'id': k, 'area_px': int(m.sum()),
                         'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                         'median_depth_m': float(np.median(dv)) if dv.size else None})
        with open(out_dir + '/summary.json', 'w') as f:
            json.dump({'num_objects': len(ids), 'objects': objs,
                       'intrinsics': {'fx': fx, 'fy': fy, 'cx': px, 'cy': py},
                       'width': W, 'height': H}, f, indent=2)
        self.p_ov.publish(to_msg(ov, 'rgb8', c.header))
        self.p_lb.publish(to_msg(lab, 'mono8', c.header))
        if self.show_window:
            cv2.imshow('UCN result', ov_bgr)
            cv2.waitKey(1)
        msg = 'saved %d objects in %.1fs -> %s' % (len(ids), time.time() - t1, out_dir)
        self.get_logger().info(msg)
        return msg

    def _on_mouse(self, ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.click = True

    def window_loop(self):
        win = 'D405 live - click to segment, q to quit'
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, self._on_mouse)
        while rclpy.ok():
            with self.lock:
                pair = self.latest
            if pair is None:
                disp = np.zeros((480, 848, 3), np.uint8)
                cv2.putText(disp, 'waiting for camera...', (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            else:
                disp = color_bgr(pair[0]).copy()
                cv2.putText(disp, 'click = segment   q = quit', (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(win, disp)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord('q'), 27):
                break
            if self.click:
                self.click = False
                cv2.putText(disp, 'processing...', (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow(win, disp)
                cv2.waitKey(1)
                ok, msg = self.segment()
                if not ok:
                    self.get_logger().warn('click ignored: ' + msg)
                self.click = False
        cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = UcnNode()
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    def _spin():
        try:
            ex.spin()
        except rclpy.executors.ExternalShutdownException:
            pass

    threading.Thread(target=_spin, daemon=True).start()
    try:
        if node.show_window:
            node.window_loop()
        else:
            while rclpy.ok():
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
