#!/usr/bin/env python3
"""Click-to-segment UOIS-Net-3D node for a RealSense D405 (from data/uois/run_live.py).

Subscribes to the D405 color, depth and camera info. Left-click the "live feed" window to
segment the current frame; q / Esc quits. Each result is saved to output_dir/<timestamp>/
(rgb, depth, labels, overlay, masks/object_NN.png).

UOIS code: uois_root (default ~/ros2_ws/src/deps/uois, upstream https://github.com/chrisdxie/uois).
UOIS weights: checkpoint_dir (default ~/data/uois/checkpoints; see README, "Local data and weights").
"""
import datetime
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

DSN_CFG = dict(feature_dim=64, max_GMS_iters=10, epsilon=0.05, sigma=0.02, num_seeds=200,
               subsample_factor=5, min_pixels_thresh=500, tau=15.)
RRN_CFG = dict(feature_dim=64, img_H=224, img_W=224, use_coordconv=False)
UOIS_CFG = dict(padding_percentage=0.25, use_open_close_morphology=True,
                open_close_morphology_ksize=9, use_largest_connected_component=True,
                final_close_morphology=False)


class UoisNode(Node):
    def __init__(self):
        super().__init__('uois_node')
        self.root = os.path.expanduser(self.declare_parameter('uois_root', '~/ros2_ws/src/deps/uois').value)
        self.ckpt_dir = os.path.expanduser(self.declare_parameter('checkpoint_dir', '~/data/uois/checkpoints').value)
        self.out = os.path.expanduser(self.declare_parameter('output_dir', '~/data/uois/captures').value)
        self.rgb = self.depth = self.info = None
        q = qos_profile_sensor_data
        self.create_subscription(Image, '/camera/d405/color/image_raw', lambda m: setattr(self, 'rgb', m), q)
        self.create_subscription(Image, '/camera/d405/depth/image_rect_raw', lambda m: setattr(self, 'depth', m), q)
        self.create_subscription(CameraInfo, '/camera/d405/color/camera_info', lambda m: setattr(self, 'info', m), q)

        if not os.path.isdir(os.path.join(self.root, 'src')):
            raise FileNotFoundError(f'UOIS code not found in {self.root} (expected {self.root}/src)')
        os.chdir(self.root)
        sys.path.insert(0, self.root)
        import src.data_augmentation as da
        import src.segmentation as segmentation
        self.da = da
        ck = self.ckpt_dir.rstrip('/') + '/'
        self.get_logger().info('Loading UOIS...')
        self.net = segmentation.UOISNet3D(UOIS_CFG, ck + 'DepthSeedingNetwork_3D_TOD_checkpoint.pth', DSN_CFG,
                                          ck + 'RRN_OID_checkpoint.pth', RRN_CFG)
        self.get_logger().info('UOIS ready')

    def get_frame(self):
        """Returns rgb (HxWx3 uint8, RGB order), depth in metres (HxW), xyz (HxWx3)."""
        rgb = np.frombuffer(self.rgb.data, np.uint8).reshape(self.rgb.height, self.rgb.width, 3)
        if self.rgb.encoding == 'bgr8':
            rgb = rgb[..., ::-1]
        rgb = np.ascontiguousarray(rgb)
        depth = np.frombuffer(self.depth.data, np.uint16).reshape(
            self.depth.height, self.depth.width).astype(np.float32) / 1000.0
        H, W = rgb.shape[:2]
        if depth.shape != (H, W):
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        fx, fy, cx, cy = self.info.k[0], self.info.k[4], self.info.k[2], self.info.k[5]
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        xyz = np.stack([(u - cx) * depth / fx, (v - cy) * depth / fy, depth], -1).astype(np.float32)
        xyz[np.isnan(xyz)] = 0
        return rgb, depth, xyz

    def segment(self, rgb, xyz):
        batch = {'rgb': self.da.array_to_tensor(self.da.standardize_image(rgb)[None]),
                 'xyz': self.da.array_to_tensor(xyz[None])}
        t = time.time()
        _fg, _centers, _init, seg = self.net.run_on_batch(batch)
        print('inference: %.2fs' % (time.time() - t))
        return seg.cpu().numpy()[0] if torch.is_tensor(seg) else seg[0]

    def save_all(self, rgb, depth, seg):
        d = os.path.join(self.out, datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(d + '/masks', exist_ok=True)
        ids = [int(i) for i in np.unique(seg) if i != 0]
        lab = np.zeros(seg.shape, np.uint16)
        rng = np.random.RandomState(0)
        color = np.zeros_like(rgb)
        overlay = rgb.copy()
        for k, i in enumerate(ids):
            m = seg == i
            lab[m] = k + 1
            c = rng.randint(50, 255, 3)
            color[m] = c
            overlay[m] = (0.4 * overlay[m] + 0.6 * c).astype(np.uint8)
            cv2.imwrite('%s/masks/object_%02d.png' % (d, k + 1), m.astype(np.uint8) * 255)

        def bgr(x):
            return np.ascontiguousarray(x[..., ::-1])
        cv2.imwrite(d + '/rgb.png', bgr(rgb))
        cv2.imwrite(d + '/depth.png', (np.nan_to_num(depth) * 1000).astype(np.uint16))
        cv2.imwrite(d + '/labels.png', lab)
        cv2.imwrite(d + '/labels_color.png', bgr(color))
        cv2.imwrite(d + '/overlay.png', bgr(overlay))
        side = np.hstack([rgb, overlay])
        cv2.imwrite(d + '/side_by_side.png', bgr(side))
        print('objects found: %d  -> saved to %s' % (len(ids), d))
        return side


def main():
    rclpy.init()
    g = UoisNode()
    clicked = [False]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0] = True

    cv2.namedWindow('live feed')
    cv2.setMouseCallback('live feed', on_mouse)
    print('Waiting for camera...')
    print('Left-click the "live feed" window to capture + segment. q / Esc to quit.')
    try:
        while rclpy.ok():
            rclpy.spin_once(g, timeout_sec=0.01)
            if g.rgb is None:
                cv2.waitKey(30)
                continue
            img = np.frombuffer(g.rgb.data, np.uint8).reshape(g.rgb.height, g.rgb.width, 3)
            show = img.copy() if g.rgb.encoding == 'bgr8' else np.ascontiguousarray(img[..., ::-1])
            cv2.putText(show, 'Click to capture | q to quit', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('live feed', show)
            if clicked[0]:
                clicked[0] = False
                if g.depth is None or g.info is None:
                    print('No depth/camera_info yet, try again')
                    continue
                cv2.putText(show, 'Segmenting...', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow('live feed', show)
                cv2.waitKey(1)
                rgb, depth, xyz = g.get_frame()
                seg = g.segment(rgb, xyz)
                side = g.save_all(rgb, depth, seg)
                cv2.imshow('segmentation (left: RGB, right: masks)', np.ascontiguousarray(side[..., ::-1]))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        g.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
