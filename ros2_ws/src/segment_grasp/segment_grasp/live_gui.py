"""live_gui: live camera window. Left click = one full run through the two actions:
DetectObjects -> show segmentation -> GenerateGrasps -> show grasps + print the result in the terminal.
The live window is ready again as soon as a run is finished. Q or ESC quits.

The window only uses the action interfaces (the same ones the behavior tree will use); it never moves the arm."""
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image

from segment_grasp_interfaces.action import DetectObjects, GenerateGrasps

from . import ros_conv as rc

LIVE, RESULT = "segment_grasp LIVE (click = capture, Q/ESC = quit)", "segment_grasp RESULT"


def _color(i):                                   # same colours as grasp_mobileSam visualization.py
    hsv = np.uint8([[[(int(i) * 37) % 180, 230, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _text(img, s, org, color=(255, 255, 255), scale=0.6):
    (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)  # dark band behind the text
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + b + 2), (0, 0, 0), -1)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class LiveGui(Node):
    def __init__(self):
        super().__init__("live_gui", namespace="segment_grasp")
        self.live_topic = self.declare_parameter("live_topic", "/segment_grasp/detection_node/live_image").value
        self.top = self.declare_parameter("grasps_shown_per_object", 3).value
        self.results_dir = os.path.expanduser(self.declare_parameter("results_dir", "~/data/segment_grasp/results").value)
        self.cb = ReentrantCallbackGroup()
        self.frame = None
        self.lock = threading.Lock()
        self.create_subscription(Image, self.live_topic, self._on_live, qos_profile_sensor_data, callback_group=self.cb)
        self.det = ActionClient(self, DetectObjects, "/segment_grasp/detect_objects", callback_group=self.cb)
        self.grs = ActionClient(self, GenerateGrasps, "/segment_grasp/generate_grasps", callback_group=self.cb)
        from tf2_ros import Buffer, TransformListener
        self.tf_buffer = Buffer(cache_time=Duration(seconds=120.0))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.status = "waiting for the action servers..."
        self.busy = False

    def _on_live(self, msg):
        with self.lock:
            self.frame = rc.image_to_bgr(msg)

    # ------------------------------------------------------------------ one run (worker thread)
    def _wait(self, fut, timeout):
        t0 = time.time()
        while not fut.done():
            if time.time() - t0 > timeout:
                raise TimeoutError("no answer in time")
            time.sleep(0.05)
        return fut.result()

    def _call(self, client, goal, timeout, label):
        if not client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"{label} action server not available")

        def fb(f):
            self.status = f"{label}: {f.feedback.status}"
        gh = self._wait(client.send_goal_async(goal, feedback_callback=fb), 30.0)
        if not gh.accepted:
            raise RuntimeError(f"{label} goal rejected (busy)")
        return self._wait(gh.get_result_async(), timeout).result

    def run_once(self, show):
        """show(img) puts an image into the RESULT window (called from this worker thread, drawn by the GUI loop)."""
        t0 = time.time()
        try:
            self.status = "detecting..."
            r = self._call(self.det, DetectObjects.Goal(target_classes=[], include_scene_cloud=False), 120.0, "detect")
            if not r.success:
                raise RuntimeError(f"detection failed: {r.message}")
            s = r.scene
            bgr = rc.image_to_bgr(s.rgb_image)
            seg = bgr.copy()
            masks = {o.object_id: rc.image_to_mask(o.mask) for o in s.objects}
            for oid, m in masks.items():
                seg[m] = (0.5 * seg[m] + 0.5 * np.array(_color(oid))).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(seg, cnts, -1, _color(oid), 2)
                ys, xs = np.nonzero(m)
                _text(seg, str(oid), (int(xs.mean()) - 8, int(ys.mean()) + 5))
            img = seg.copy()
            _text(img, f"Segmentation: {len(masks)} object(s) - computing grasps...", (10, 25), (0, 255, 255))
            show(img)
            run_dir = os.path.join(self.results_dir, time.strftime("run_%Y%m%d_%H%M%S"))
            os.makedirs(run_dir, exist_ok=True)
            cv2.imwrite(os.path.join(run_dir, "original.png"), bgr)
            cv2.imwrite(os.path.join(run_dir, "segmentation.png"), seg)
            self._print_scene(r)
            if not s.objects:
                self.status = "no objects found"
                return
            self.status = "computing grasps..."
            g = self._call(self.grs, GenerateGrasps.Goal(scene=s, target_object_ids=[]), 600.0, "grasps")
            self._print_grasps(g)
            img = self._draw_grasps(seg, s, g.grasps)
            _text(img, f"{len(masks)} object(s), {len(g.grasps)} grasp(s), {time.time() - t0:.1f}s"
                       + ("" if g.success else "  (no grasp above threshold)"), (10, 25), (0, 255, 0))
            show(img)
            cv2.imwrite(os.path.join(run_dir, "grasps.png"), img)
            print(f"[segment_grasp] images saved: {run_dir}/original.png, segmentation.png, grasps.png", flush=True)
            self.status = f"done in {time.time() - t0:.1f}s - left-click for the next capture"
        except Exception as e:
            self.status = f"ERROR: {e}"
            print(f"\n[segment_grasp] ERROR: {e}", flush=True)
        finally:
            self.busy = False

    def _draw_grasps(self, img, scene, grasps):
        img = img.copy()
        K = rc.K_from_info(scene.camera_info)
        cam = scene.camera_info.header.frame_id
        T_cb = np.eye(4)                                       # base -> camera, to draw the poses in the image
        if grasps and grasps[0].pose.header.frame_id != cam:
            try:
                T_cb = rc.tf_to_T(self.tf_buffer.lookup_transform(cam, grasps[0].pose.header.frame_id, Time(),
                                                                  timeout=Duration(seconds=1.0)))
            except Exception as e:
                print(f"[segment_grasp] cannot draw grasps (TF {cam} <- base missing: {e})", flush=True)
                return img

        def px(p):
            return int(round(K[0, 0] * p[0] / p[2] + K[0, 2])), int(round(K[1, 1] * p[1] / p[2] + K[1, 2]))
        order = {}
        for gp in grasps:
            order.setdefault(gp.object_id, []).append(gp)
        for oid, lst in order.items():
            for r, gp in reversed(list(enumerate(lst[:self.top]))):
                p, q = gp.pose.pose.position, gp.pose.pose.orientation
                T = np.eye(4)
                T[:3, :3] = rc.quat_to_R(q.x, q.y, q.z, q.w)
                T[:3, 3] = [p.x, p.y, p.z]
                T = T_cb @ T
                h = gp.width / 2
                tips = np.array([[-h, 0, 0.1034], [h, 0, 0.1034]]) @ T[:3, :3].T + T[:3, 3]
                mid = tips.mean(0)
                back = mid - 0.03 * T[:3, 2]
                if np.any(np.r_[tips[:, 2], back[2]] <= 0.01):
                    continue
                th, col = (3 if r == 0 else 1), _color(oid)
                cv2.arrowedLine(img, px(back), px(mid), col, th, cv2.LINE_AA, tipLength=0.3)
                cv2.line(img, px(tips[0]), px(tips[1]), col, th, cv2.LINE_AA)
                for t in tips:
                    cv2.circle(img, px(t), 5 if r == 0 else 3, (0, 0, 0), -1)
                    cv2.circle(img, px(t), 4 if r == 0 else 2, col, -1)
                if r == 0:
                    u, v = px(mid)
                    _text(img, f"{oid}:{gp.score:.2f}", (u + 8, v - 8), col, 0.55)
        return img

    @staticmethod
    def _print_scene(r):
        s = r.scene
        print("\n" + "=" * 100, flush=True)
        print(f"DetectObjects: success={r.success}  {r.message}", flush=True)
        print(f"  frame={s.header.frame_id}  camera_frame={s.camera_info.header.frame_id}  "
              f"image={s.rgb_image.width}x{s.rgb_image.height}", flush=True)
        for o in s.objects:
            print(f"  object {o.object_id} '{o.class_name}': {o.point_cloud.width} pts, "
                  f"centroid=({o.centroid.x:+.3f},{o.centroid.y:+.3f},{o.centroid.z:+.3f}) m, "
                  f"size=({o.bbox_size.x:.3f},{o.bbox_size.y:.3f},{o.bbox_size.z:.3f}) m", flush=True)

    def _print_grasps(self, r):
        print(f"GenerateGrasps: success={r.success}  {r.message}", flush=True)
        by_obj = {}                                   # grouped per object, objects in order of their best grasp
        for g in r.grasps:
            by_obj.setdefault(g.object_id, []).append(g)
        for oid, lst in by_obj.items():
            for n, g in enumerate(lst[:self.top], 1):
                p, q = g.pose.pose.position, g.pose.pose.orientation
                print(f"  object {oid} #{n}: score {g.score:.2f}  width {g.width:.3f} m  "
                      f"xyz=({p.x:+.3f},{p.y:+.3f},{p.z:+.3f}) m  quat(xyzw)=({q.x:+.3f},{q.y:+.3f},{q.z:+.3f},{q.w:+.3f})"
                      f"  [{g.pose.header.frame_id}]", flush=True)
        print("=" * 100 + "\nready for the next click", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = LiveGui()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    state = {"click": False}
    result = {"img": None, "new": False}

    def show(img):
        result["img"], result["new"] = img, True

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = True

    cv2.namedWindow(LIVE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(LIVE, 960, 540)
    cv2.moveWindow(LIVE, 0, 0)
    cv2.setMouseCallback(LIVE, on_mouse)
    blank = np.zeros((540, 960, 3), np.uint8)
    try:
        while rclpy.ok():
            if node.status.startswith("waiting") and node.det.server_is_ready() and node.grs.server_is_ready():
                node.status = "ready - left-click to capture"
            with node.lock:
                f = node.frame
            view = (f if f is not None else blank).copy()
            if view.shape[1] != 960:                              # draw the text at display size (sharp)
                view = cv2.resize(view, (960, int(round(view.shape[0] * 960 / view.shape[1]))))
            if f is None:
                _text(view, f"waiting for live image on {node.live_topic}", (10, 60), (0, 200, 255))
            _text(view, ("BUSY - " if node.busy else "LIVE - ") + node.status, (10, 25),
                  (0, 255, 255) if node.busy else (0, 255, 0))
            cv2.imshow(LIVE, view)
            if result["new"]:
                result["new"] = False
                cv2.namedWindow(RESULT, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(RESULT, 960, 540)
                cv2.moveWindow(RESULT, 980, 0)                   # next to the live window
                cv2.imshow(RESULT, result["img"])
            if state["click"]:
                state["click"] = False
                if node.busy:
                    print("[segment_grasp] still working, click ignored", flush=True)
                elif not node.status.startswith("waiting"):
                    node.busy = True
                    threading.Thread(target=node.run_once, args=(show,), daemon=True).start()
            k = cv2.waitKey(30) & 0xFF
            if k in (27, ord("q")):
                print(f"[live_gui] window closed: key {k}", flush=True)
                break
        else:
            print("[live_gui] window closed: ROS shut down", flush=True)
    except KeyboardInterrupt:
        print("[live_gui] window closed: Ctrl+C", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
