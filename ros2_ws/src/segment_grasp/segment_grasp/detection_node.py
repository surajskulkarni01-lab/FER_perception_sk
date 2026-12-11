"""detection_node: perception only (no arm motion). Action /segment_grasp/detect_objects (DetectObjects).

On each goal: take one fresh RGB-D frame, run the existing MobileSAM pipeline, back-project every mask with the
depth image and the intrinsics, transform the points into base_frame with tf2 and return SceneData."""
import glob
import os
import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Vector3
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from segment_grasp_interfaces.action import DetectObjects
from segment_grasp_interfaces.msg import DetectedObject, SceneData

from . import ros_conv as rc


class DetectionNode(Node):
    def __init__(self):
        super().__init__("detection_node", namespace="segment_grasp")
        p = self.declare_parameter
        self.mode = p("input_mode", "topics").value                 # topics | realsense | npz
        self.rgb_topic = p("rgb_topic", "/camera/camera/color/image_raw").value
        self.depth_topic = p("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw").value
        self.info_topic = p("camera_info_topic", "/camera/camera/color/camera_info").value
        self.camera_frame = p("camera_frame", "camera_color_optical_frame").value
        self.base_frame = p("base_frame", "fer_link0").value
        self.z_min = p("depth_min_m", 0.10).value
        self.z_max = p("depth_max_m", 0.60).value
        self.sync_slop = p("sync_slop_s", 0.05).value
        self.capture_timeout = p("capture_timeout_s", 5.0).value
        self.tf_timeout = p("tf_timeout_s", 1.0).value
        self.tf_latest_fallback = p("tf_latest_fallback", True).value
        self.min_conf = p("min_confidence", 0.0).value
        self.min_points = p("min_object_points", 20).value
        self.below_table_tol = p("below_table_tol_m", 0.02).value     # object this far below the table plane -> dropped
        self.scene_stride = p("scene_cloud_stride", 4).value
        self.npz_path = p("npz_path", "").value
        self.npz_use_segmap = p("npz_use_segmap", True).value
        self.core_dir = p("core_dir", "").value
        self.extra_paths = list(p("extra_python_paths", ["~/data/pylibs"]).value)
        self.class_name = p("class_name", "object").value
        self.publish_debug = p("publish_debug", True).value
        self.save_dir = os.path.expanduser(p("save_dir", "~/data/segment_grasp/captures").value)
        self.live_width = p("live_image_width", 640).value          # ~/live_image for the live window (0 = off)
        self.live_hz = p("live_image_hz", 15.0).value

        self.cb = ReentrantCallbackGroup()
        self.busy = threading.Lock()
        self.latest = None                                           # (rgb_msg, depth_msg, info_msg, recv_time)
        self.latest_lock = threading.Lock()

        from tf2_ros import Buffer, TransformListener
        self.tf_buffer = Buffer(cache_time=Duration(seconds=60.0))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)

        if self.publish_debug:
            self.pub_img = self.create_publisher(Image, "~/debug_image", 1)
            self.pub_cloud = self.create_publisher(PointCloud2, "~/objects_cloud", 1)
            self.pub_markers = self.create_publisher(MarkerArray, "~/markers", 1)

        self.pub_live = self.create_publisher(Image, "~/live_image", 1) if self.live_width > 0 else None
        self._last_live = 0.0
        self.detector = None
        self.cam = None
        self.running = True
        import collections
        self.depth_avg = max(1, int(self.declare_parameter("depth_avg_frames", 8).value))  # median of N depth frames
        self.depth_buf = collections.deque(maxlen=self.depth_avg)
        if self.mode == "topics":
            import message_filters
            from rclpy.qos import qos_profile_sensor_data           # best effort: works with any camera QoS
            kw = dict(qos_profile=qos_profile_sensor_data, callback_group=self.cb)
            subs = [message_filters.Subscriber(self, Image, self.rgb_topic, **kw),
                    message_filters.Subscriber(self, Image, self.depth_topic, **kw),
                    message_filters.Subscriber(self, CameraInfo, self.info_topic, **kw)]
            self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=10, slop=self.sync_slop)
            self.sync.registerCallback(self._on_frames)
            self.get_logger().info(f"input: topics {self.rgb_topic} | {self.depth_topic} | {self.info_topic}")
        elif self.mode == "realsense":
            from . import legacy
            legacy.setup(self.core_dir, self.extra_paths)
            from realsense_camera import RealSenseCamera            # core/realsense_camera.py (pyrealsense2 wrapper)
            self.cam = RealSenseCamera()
            self.rs_thread = threading.Thread(target=self._rs_loop, daemon=True)
            self.rs_thread.start()
            self.get_logger().info("input: RealSense D405 via the existing realsense_camera.py (pyrealsense2)")
        elif self.mode == "npz":
            self.get_logger().info(f"input: saved scene.npz ({self.npz_path or 'newest capture'}), "
                                   f"{'segmap from file' if self.npz_use_segmap else 'MobileSAM'}")
            if self.pub_live is not None:
                self.create_timer(0.5, self._npz_live, callback_group=self.cb)
        else:
            raise ValueError(f"input_mode must be topics, realsense or npz, got '{self.mode}'")

        if not (self.mode == "npz" and self.npz_use_segmap):
            from .detector import Detector
            self.get_logger().info("loading MobileSAM (core/ segmentation pipeline)...")
            self.detector = Detector(self.core_dir, self.extra_paths, self.class_name)

        self.server = ActionServer(self, DetectObjects, "detect_objects", execute_callback=self._execute,
                                   goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=self.cb)
        self.get_logger().info(f"ready: action /segment_grasp/detect_objects, base_frame={self.base_frame}")

    # ------------------------------------------------------------------ input
    def _on_frames(self, rgb, depth, info):
        with self.latest_lock:
            self.latest = (rgb, depth, info, time.monotonic())
        if self.pub_live is not None and time.monotonic() - self._last_live > 1.0 / self.live_hz:
            self._publish_live(rc.image_to_bgr(rgb), rgb.header)

    def _publish_live(self, bgr, header):
        """Small preview for the live window (the camera itself is owned by this node)."""
        import cv2
        self._last_live = time.monotonic()
        h, w = bgr.shape[:2]
        if w > self.live_width:
            bgr = cv2.resize(bgr, (self.live_width, int(round(h * self.live_width / w))), interpolation=cv2.INTER_AREA)
        self.pub_live.publish(rc.bgr_to_image(bgr, header))

    def _rs_loop(self):
        """realsense mode: read the camera continuously (newest frame kept, preview published)."""
        while self.running and rclpy.ok():
            try:
                b, d = self.cam.read()
            except Exception as e:
                self.get_logger().warn(f"camera read failed: {e}")
                time.sleep(0.2)
                continue
            if b is None:
                continue
            with self.latest_lock:
                self.latest = (b, d, None, time.monotonic())
                self.depth_buf.append((time.monotonic(), d))
            if self.pub_live is not None and time.monotonic() - self._last_live > 1.0 / self.live_hz:
                try:
                    self._publish_live(b, Header(stamp=self.get_clock().now().to_msg(), frame_id=self.camera_frame))
                except Exception:
                    if not rclpy.ok():
                        break                              # shutting down (Ctrl+C)
                    raise

    def _npz_live(self):
        try:
            f = os.path.expanduser(self.npz_path) if self.npz_path else self._newest_npz()
            self._publish_live(np.ascontiguousarray(np.load(f)["rgb"][..., ::-1]),
                               Header(stamp=self.get_clock().now().to_msg(), frame_id=self.camera_frame))
        except Exception:
            pass

    def _on_goal(self, _goal):
        if self.busy.locked():
            self.get_logger().warn("goal rejected: a detection is already running")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _capture(self, goal_handle):
        """-> bgr, depth_m, K, header (stamp + camera frame), rgb_msg, depth_msg, info_msg, segmap_or_None."""
        if self.mode == "topics":
            t0 = time.monotonic()
            while time.monotonic() - t0 < self.capture_timeout:
                if goal_handle.is_cancel_requested:
                    return None
                with self.latest_lock:
                    lt = self.latest
                if lt is not None and lt[3] > t0:                      # a frame set received after the goal
                    rgb, depth, info, _ = lt
                    hdr = Header(stamp=rgb.header.stamp, frame_id=info.header.frame_id or self.camera_frame)
                    return (rc.image_to_bgr(rgb), rc.depth_to_m(depth, self.z_min, self.z_max), rc.K_from_info(info),
                            hdr, rgb, depth, info, None)
                time.sleep(0.01)
            raise TimeoutError(f"no synchronized RGB + depth + camera_info within {self.capture_timeout:.1f} s "
                               f"(topics {self.rgb_topic}, {self.depth_topic}, {self.info_topic})")
        hdr = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.camera_frame)
        seg = None
        if self.mode == "realsense":
            t0, bgr = time.monotonic(), None
            while time.monotonic() - t0 < self.capture_timeout:        # a frame read after the goal (fresh)
                with self.latest_lock:
                    lt = self.latest
                if lt is not None and lt[3] > t0:
                    bgr, depth = lt[0].copy(), self._avg_depth(t0, lt[1])
                    break
                time.sleep(0.01)
            if bgr is None:
                raise TimeoutError(f"RealSense returned no frame within {self.capture_timeout:.1f} s")
            hdr = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.camera_frame)
            K = self.cam.K
        else:
            f = os.path.expanduser(self.npz_path) if self.npz_path else self._newest_npz()
            d = np.load(f)
            bgr = np.ascontiguousarray(d["rgb"][..., ::-1])
            depth, K = d["depth"].astype(np.float32), d["K"].astype(np.float64)
            seg = d["segmap"] if self.npz_use_segmap else None
            self.get_logger().info(f"scene file: {f}")
        depth = np.where(np.isfinite(depth) & (depth >= self.z_min) & (depth <= self.z_max), depth, 0).astype(np.float32)
        info = CameraInfo(header=hdr, height=bgr.shape[0], width=bgr.shape[1], distortion_model="plumb_bob",
                          d=[0.0] * 5, k=K.reshape(-1).tolist(), r=np.eye(3).reshape(-1).tolist(),
                          p=np.c_[K, np.zeros(3)].reshape(-1).tolist())
        return bgr, depth, K, hdr, rc.bgr_to_image(bgr, hdr), rc.depth_m_to_image(depth, hdr), info, seg

    def _avg_depth(self, t0, fallback):
        """Per-pixel median of the next depth_avg_frames frames read after t0 (zeros ignored; a pixel needs
        depth in at least half of the frames)."""
        if self.depth_avg <= 1:
            return fallback.copy()
        t_end = time.monotonic() + max(2.0, self.depth_avg / 5.0)
        while time.monotonic() < t_end:
            with self.latest_lock:
                fr = [d for t, d in list(self.depth_buf) if t > t0]
            if len(fr) >= self.depth_avg:
                break
            time.sleep(0.01)
        if len(fr) < 2:
            return fallback.copy()
        D = np.stack(fr).astype(np.float32)
        n = (D > 0).sum(0)
        D[D <= 0] = np.nan
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(D, axis=0)
        out = np.where(n * 2 >= len(fr), med, 0).astype(np.float32)
        self.get_logger().info(f"depth: median of {len(fr)} frames, valid {int((out > 0).mean() * 100)}% "
                               f"(single frame {int((fallback > 0).mean() * 100)}%)")
        return out

    def _newest_npz(self):
        found = sorted(glob.glob(os.path.join(self.save_dir, "capture_*", "scene.npz")))
        if not found:
            raise FileNotFoundError(f"no {self.save_dir}/capture_*/scene.npz yet (set npz_path)")
        return found[-1]

    def _table_plane(self, depth, K, dets):
        """Robust plane fit on the background depth (camera frame) -> (normal towards camera, point) or None."""
        bg = depth > 0
        for d in dets:
            bg &= ~d["mask"]
        P = rc.backproject(depth, bg, K)
        if len(P) < 500:
            return None
        P = P[np.random.default_rng(0).choice(len(P), min(len(P), 8000), replace=False)]
        keep = np.ones(len(P), bool)
        for _ in range(5):
            c = P[keep].mean(0)
            n = np.linalg.svd(P[keep] - c, full_matrices=False)[2][2]
            r = np.abs((P - c) @ n)
            keep = r < max(2.5 * float(np.median(r[keep])), 0.003)
        return (n if n @ (-c) > 0 else -n), c

    def _lookup(self, cam_frame, stamp):
        if cam_frame == self.base_frame:
            return np.eye(4)
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, cam_frame, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=self.tf_timeout))
        except Exception as e:
            if not self.tf_latest_fallback:
                raise
            self.get_logger().warn(f"TF at image time failed ({type(e).__name__}), using the latest transform")
            tf = self.tf_buffer.lookup_transform(self.base_frame, cam_frame, Time(),
                                                 timeout=Duration(seconds=self.tf_timeout))
        return rc.tf_to_T(tf)

    # ------------------------------------------------------------------ action
    def _execute(self, goal_handle):
        with self.busy:
            res = DetectObjects.Result()
            fb = DetectObjects.Feedback()

            def status(s):
                fb.status = s
                goal_handle.publish_feedback(fb)
                self.get_logger().info(s)
            try:
                t0 = time.time()
                status("capturing frame")
                cap = self._capture(goal_handle)
                if cap is None:
                    goal_handle.canceled()
                    res.message = "canceled"
                    return res
                bgr, depth, K, hdr, rgb_msg, depth_msg, info_msg, seg = cap
                if depth.shape != bgr.shape[:2]:
                    raise ValueError(f"depth {depth.shape} and RGB {bgr.shape[:2]} differ: use depth aligned to colour")
                status(f"segmenting ({int((depth > 0).mean() * 100)}% valid depth)")
                if self.detector is not None:
                    dets, _ = self.detector.detect(bgr, depth)
                else:
                    from .detector import SegmapDetector
                    dets, _ = SegmapDetector(seg, self.class_name).detect(bgr, depth)
                want = set(goal_handle.request.target_classes)
                dets = [d for d in dets if d["confidence"] >= self.min_conf and (not want or d["class_name"] in want)]

                status(f"{len(dets)} object(s), projecting to {self.base_frame}")
                T = self._lookup(hdr.frame_id, hdr.stamp)
                base_hdr = Header(stamp=hdr.stamp, frame_id=self.base_frame)
                scene = SceneData(header=base_hdr, rgb_image=rgb_msg, depth_image=depth_msg, camera_info=info_msg)
                if goal_handle.request.include_scene_cloud:
                    s = max(1, int(self.scene_stride))
                    sub = np.zeros_like(depth, bool)
                    sub[::s, ::s] = True
                    P = rc.backproject(depth, sub, K) @ T[:3, :3].T + T[:3, 3]
                    scene.scene_cloud = rc.xyz_to_cloud(P, base_hdr)
                all_pts, skipped, segmap = [], [], np.zeros(depth.shape, np.int32)
                plane, off_table = self._table_plane(depth, K, dets), []
                for d in dets:
                    P = rc.backproject(depth, d["mask"], K)
                    if len(P) < self.min_points:
                        skipped.append(d["id"])
                        continue
                    if plane is not None and float(np.median((P - plane[1]) @ plane[0])) < -self.below_table_tol:
                        off_table.append(d["id"])
                        continue
                    P = P @ T[:3, :3].T + T[:3, 3]
                    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
                    c = P.mean(0)
                    scene.objects.append(DetectedObject(
                        object_id=d["id"], class_name=d["class_name"], confidence=float(d["confidence"]),
                        mask=rc.mask_to_image(d["mask"], rgb_msg.header), point_cloud=rc.xyz_to_cloud(P, base_hdr),
                        centroid=Point(x=float(c[0]), y=float(c[1]), z=float(c[2])),
                        bbox_size=Vector3(x=float(hi[0] - lo[0]), y=float(hi[1] - lo[1]), z=float(hi[2] - lo[2]))))
                    all_pts.append(P)
                    segmap[d["mask"]] = d["id"]
                if self.publish_debug:
                    self._debug(bgr, dets, all_pts, scene, base_hdr)
                if self.save_dir:
                    self._save(bgr, depth, K, segmap, T, hdr.frame_id)
                ids = [o.object_id for o in scene.objects]
                res.success, res.scene = True, scene
                res.message = (f"{len(ids)} object(s) {ids} in {self.base_frame}, {time.time() - t0:.1f}s"
                               + (f"; skipped (fewer than {self.min_points} depth points): {skipped}" if skipped else "")
                               + (f"; skipped (not on the table): {off_table}" if off_table else ""))
                status(res.message)
                goal_handle.succeed()
            except Exception as e:
                self.get_logger().error(f"detection failed: {type(e).__name__}: {e}")
                res.success, res.message = False, f"{type(e).__name__}: {e}"
                goal_handle.abort()
            return res

    def _debug(self, bgr, dets, all_pts, scene, hdr):
        try:
            img = self.detector.overlay(bgr, dets) if self.detector is not None else bgr
            self.pub_img.publish(rc.bgr_to_image(img, scene.rgb_image.header))
            self.pub_cloud.publish(rc.xyz_to_cloud(np.concatenate(all_pts) if all_pts else np.zeros((0, 3)), hdr))
            ma = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
            for o in scene.objects:
                for kind in (Marker.CUBE, Marker.TEXT_VIEW_FACING):
                    m = Marker(header=hdr, ns="objects", id=int(o.object_id) * 2 + (kind == Marker.TEXT_VIEW_FACING),
                               type=kind, action=Marker.ADD)
                    m.pose.position = Point(x=o.centroid.x, y=o.centroid.y, z=o.centroid.z)
                    m.pose.orientation.w = 1.0
                    if kind == Marker.CUBE:
                        m.scale = Vector3(x=max(o.bbox_size.x, 0.005), y=max(o.bbox_size.y, 0.005),
                                          z=max(o.bbox_size.z, 0.005))
                        m.color.r, m.color.g, m.color.a = 0.1, 0.9, 0.35
                    else:
                        m.pose.position.z += 0.05
                        m.scale.z = 0.03
                        m.text = f"{o.object_id} {o.class_name}"
                        m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                    ma.markers.append(m)
            self.pub_markers.publish(ma)
        except Exception as e:
            self.get_logger().warn(f"debug publish failed: {e}")

    def _save(self, bgr, depth, K, segmap, T, cam_frame):
        """Same scene.npz format as grasp_mobileSam (+ T_base_cam) for evaluation and offline grasp tests."""
        try:
            d = os.path.join(self.save_dir, datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f"))
            os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, "scene.npz"), rgb=np.ascontiguousarray(bgr[..., ::-1]), depth=depth.astype(np.float32),
                     K=K, segmap=segmap, T_base_cam=T, base_frame=self.base_frame, camera_frame=cam_frame)
        except Exception as e:
            self.get_logger().warn(f"could not save capture: {e}")

    def destroy_node(self):
        self.running = False
        if self.cam is not None:
            time.sleep(0.3)
            self.cam.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
