"""grasp_node: action /segment_grasp/generate_grasps (GenerateGrasps).

Input SceneData (from detection_node) -> depth + intrinsics + per-object masks -> the existing pretrained
Contact-GraspNet (cgn-pytorch) -> 6-DoF grasp poses, transformed from the camera optical frame into
SceneData.header.frame_id (base_frame) with tf2, normalised quaternions, best first. Order = network score lowered for
grasps far from the object centre and for tilted approaches (GraspPose.score stays the network score)."""
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time

from segment_grasp_interfaces.action import GenerateGrasps
from segment_grasp_interfaces.msg import GraspPose

from . import ros_conv as rc


class GraspNode(Node):
    def __init__(self):
        super().__init__("grasp_node", namespace="segment_grasp")
        p = self.declare_parameter
        self.base_frame = p("base_frame", "fer_link0").value
        self.thres = p("grasp_threshold", 0.3).value
        self.fallback = p("fallback_threshold", 0.15).value      # used only for objects with no grasp >= grasp_threshold
        self.max_tilt = p("max_tilt_deg", 65.0).value             # approach more than this from straight down -> rejected
        self.contact_tol = p("contact_tol_m", 0.01).value         # contact point must be this close to the object
        self.erode_px = p("mask_erode_px", 4).value               # shrink masks: drops noisy depth at object edges
        self.width_margin = p("width_margin_m", 0.01).value        # measured object width + this = gripper opening
        self.topdown = p("topdown_fallback", True).value           # add a top-down grasp for objects without a good one
        self.topdown_score = p("topdown_score", 0.05).value        # score given to that grasp (marks it as heuristic)
        self.hand_max = p("hand_max_width_m", 0.08).value          # Franka hand fully open
        self.min_play = p("min_play_m", 0.004).value               # object must be this much narrower than the open hand
        self.tight_play = p("tight_play_m", 0.01).value            # less play than this -> reported as TIGHT
        self.low_h = p("low_object_height_m", 0.04).value          # objects lower than this ...
        self.low_tilt = p("low_object_max_tilt_deg", 30.0).value   # ... only get grasps within this tilt
        self.tip_clear = p("fingertip_clearance_m", 0.003).value   # each fingertip at least this high above the table
        self.min_grip_w = p("min_grip_width_m", 0.005).value       # less object than this between the fingers -> rejected
        self.min_grip_pts = p("min_grip_points", 20).value         # fewer object points between the fingers -> rejected
        self.rank_centre = p("rank_centre_weight", 0.5).value      # order: penalty for grasping far from the object centre
        self.rank_tilt = p("rank_tilt_weight", 0.3).value          # order: penalty for a tilted (not top-down) approach
        self.passes = p("forward_passes", 5).value
        self.local_regions = p("local_regions", True).value
        self.fill_table = p("fill_table", True).value
        self.z_min = p("depth_min_m", 0.10).value
        self.z_max = p("depth_max_m", 0.60).value
        self.max_per_obj = p("max_grasps_per_object", 20).value
        self.default_width = p("default_width_m", 0.08).value
        self.min_width = p("min_valid_width_m", 0.005).value
        self.tf_timeout = p("tf_timeout_s", 2.0).value
        self.tf_latest_fallback = p("tf_latest_fallback", True).value
        self.publish_debug = p("publish_debug", True).value
        core_dir = p("core_dir", "").value
        extra = list(p("extra_python_paths", ["~/data/pylibs"]).value)
        device = p("device", "").value
        work_dir = p("work_dir", "~/data/segment_grasp/grasp_runs").value

        self.cb = ReentrantCallbackGroup()
        self.busy = threading.Lock()
        from tf2_ros import Buffer, TransformListener
        self.tf_buffer = Buffer(cache_time=Duration(seconds=float(p("tf_cache_s", 120.0).value)))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        if self.publish_debug:
            self.pub_poses = self.create_publisher(PoseArray, "~/grasps", 1)

        from .grasp_estimator import GraspEstimator
        self.get_logger().info("loading Contact-GraspNet (cgn-pytorch, core/cgn2_*)...")
        self.net = GraspEstimator(core_dir, extra, device, work_dir)
        self.server = ActionServer(self, GenerateGrasps, "generate_grasps", execute_callback=self._execute,
                                   goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=self.cb)
        self.get_logger().info("ready: action /segment_grasp/generate_grasps")

    def _on_goal(self, _goal):
        if self.busy.locked():
            self.get_logger().warn("goal rejected: grasp generation already running")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _grip(self, T, pts):
        """(number of object points between the fingers, object width there) at grasp T. Gripper frame: x = closing,
        z = approach; finger zone 0.058-0.12 m along z, |y| < 1.2 cm. Width = 2 * max |x| (no margin), None if < 5 points."""
        if pts is None or not len(pts):
            return 0, None
        G = (pts - T[:3, 3]) @ T[:3, :3]
        zone = (G[:, 2] > 0.0584) & (G[:, 2] < 0.12) & (np.abs(G[:, 0]) < 0.06) & (np.abs(G[:, 1]) < 0.012)
        n = int(zone.sum())
        return n, (float(2 * np.abs(G[zone, 0]).max()) if n >= 5 else None)

    def _raw_width(self, T, pts):
        """Object width the hand must open to at grasp T (no margin). None if unknown."""
        return self._grip(T, pts)[1]

    def _footprint(self, pts, plane):
        """Object centre and radius on the table plane (for ordering). None if unknown."""
        if plane is None or pts is None or len(pts) < 10:
            return None
        up, p0 = plane
        flat = pts - np.outer((pts - p0) @ up, up)
        c = flat.mean(0)
        return c, max(float(np.percentile(np.linalg.norm(flat - c, axis=1), 90)), 0.01)

    def _rank(self, T, s, fp, plane):
        """Order key, higher = better: network score x centre factor x tilt factor."""
        r = float(s)
        if fp is None or plane is None:
            return r
        up, p0 = plane
        c, rad = fp
        a = T[:3, 2]
        mid = T[:3, 3] + 0.1034 * a                                     # between the fingertips
        mid = mid - ((mid - p0) @ up) * up
        d = min(float(np.linalg.norm(mid - c)) / rad, 1.0)
        tilt = min(float(np.degrees(np.arccos(np.clip(-a @ up, -1, 1)))), 90.0)
        return r * (1 - self.rank_centre * d) * (1 - self.rank_tilt * tilt / 90.0)

    def _width(self, T, pts):
        """Gripper opening = measured object width + margin, at most the fully open hand."""
        raw = self._raw_width(T, pts)
        if raw is None:
            return float(self.default_width)
        return float(np.clip(raw + self.width_margin, 0.01, self.hand_max))

    def _topdown(self, pts, plane):
        """Straight-down grasp at the object centre, closing across its narrowest side (PCA on the table plane).
        Fingertips at half the object height (at least 1 cm above the table). None if it does not fit the hand."""
        if pts is None or len(pts) < 30:
            return None
        up, p0 = plane
        h = (pts - p0) @ up
        top = float(np.percentile(h, 95))
        if top < 0.005:
            return None
        flat = pts - np.outer(h, up)                                  # points projected onto the table
        c = flat.mean(0)
        _, _, Vt = np.linalg.svd(flat - c, full_matrices=False)
        x = Vt[1] - (Vt[1] @ up) * up                                 # minor in-plane axis = narrowest side
        x /= np.linalg.norm(x)
        span = np.percentile((flat - c) @ x, 98) - np.percentile((flat - c) @ x, 2)
        if span > self.hand_max - self.min_play:
            return None                                               # wider than the open Franka hand
        w = float(min(span + self.width_margin, self.hand_max))
        z = -up
        y = np.cross(z, x)
        tip = c + up * max(0.01, top / 2)
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
        T[:3, 3] = tip - 0.1034 * z
        return T, float(np.clip(w, 0.01, 0.08))

    def _plane(self, depth, segmap, K):
        """Robust plane fit on the background depth -> (normal pointing to the camera, point) or None."""
        P = rc.backproject(depth, (segmap == 0) & (depth > 0), K)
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

    def _valid(self, T, contact, pts, plane):
        """Camera-frame grasp T: approach not steeper than max_tilt from straight down, gripper base and fingertips
        not below the table, contact point on the object (within contact_tol of its points)."""
        a, base, xax = T[:3, 2], T[:3, 3], T[:3, 0]
        has_pts = pts is not None and len(pts) > 0
        raw = None
        if has_pts:
            n_in, raw = self._grip(T, pts)
            if raw is None or n_in < self.min_grip_pts or raw < self.min_grip_w:
                return False                                           # (almost) nothing of the object between the fingers
        if raw is not None and raw > self.hand_max - self.min_play:
            return False                                               # object wider than the open hand here
        if plane is not None:
            up, p0 = plane
            max_tilt = self.max_tilt
            if has_pts and float(np.percentile((pts - p0) @ up, 95)) < self.low_h:
                max_tilt = min(max_tilt, self.low_tilt)                  # low object: only steep-from-above grasps
            if np.degrees(np.arccos(np.clip(-a @ up, -1, 1))) > max_tilt:
                return False
            if (base - p0) @ up < 0:
                return False
            half = (min(raw + self.width_margin, self.hand_max) if raw is not None else self.default_width) / 2
            tip = base + 0.1034 * a
            for s in (-1.0, 1.0):                                       # each fingertip above the table
                if (tip + s * half * xax - p0) @ up < self.tip_clear:
                    return False
        if pts is not None and len(pts):
            if np.min(np.sum((pts - np.asarray(contact)) ** 2, 1)) > self.contact_tol ** 2:
                return False
        return True

    def _lookup(self, target, source, stamp):
        if target == source:
            return np.eye(4)
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time.from_msg(stamp),
                                                 timeout=Duration(seconds=self.tf_timeout))
        except Exception as e:
            if not self.tf_latest_fallback:
                raise
            self.get_logger().warn(f"TF at scene time failed ({type(e).__name__}), using the latest transform")
            tf = self.tf_buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=self.tf_timeout))
        return rc.tf_to_T(tf)

    def _execute(self, goal_handle):
        with self.busy:
            res = GenerateGrasps.Result()
            fb = GenerateGrasps.Feedback()

            def status(s):
                fb.status = s
                goal_handle.publish_feedback(fb)
                self.get_logger().info(s)
            try:
                t0 = time.time()
                scene = goal_handle.request.scene
                # ---- validate
                info, dimg = scene.camera_info, scene.depth_image
                if dimg.width * dimg.height == 0 or len(dimg.data) == 0:
                    raise ValueError("scene.depth_image is empty")
                K = rc.K_from_info(info)
                if K[0, 0] <= 0 or K[1, 1] <= 0:
                    raise ValueError("scene.camera_info has no intrinsics (K)")
                if not scene.objects:
                    raise ValueError("scene has no objects")
                ids = [o.object_id for o in scene.objects]
                want = list(goal_handle.request.target_object_ids)
                missing = [i for i in want if i not in ids]
                if missing:
                    raise ValueError(f"target_object_ids {missing} not in scene (objects: {ids})")
                objs = [o for o in scene.objects if not want or o.object_id in want]
                depth = rc.depth_to_m(dimg, self.z_min, self.z_max)
                import cv2
                segmap = np.zeros(depth.shape, np.int32)
                kern = np.ones((2 * self.erode_px + 1,) * 2, np.uint8) if self.erode_px > 0 else None
                obj_pts = {}
                for o in objs:
                    m = rc.image_to_mask(o.mask)
                    if m.shape != depth.shape:
                        raise ValueError(f"object {o.object_id}: mask {m.shape} != depth {depth.shape}")
                    if kern is not None:
                        me = cv2.erode(m.astype(np.uint8), kern) > 0
                        if (me & (depth > 0)).sum() >= 50:              # keep tiny objects un-eroded
                            m = me
                    segmap[m] = o.object_id
                    P = rc.backproject(depth, m, K)
                    obj_pts[o.object_id] = P[np.random.default_rng(0).choice(len(P), min(len(P), 4000), replace=False)] if len(P) else P
                plane = self._plane(depth, segmap, K)                 # table: (up normal, point), camera frame
                if scene.rgb_image.width * scene.rgb_image.height:
                    rgb = np.ascontiguousarray(rc.image_to_bgr(scene.rgb_image)[..., ::-1])
                else:
                    rgb = np.zeros(depth.shape + (3,), np.uint8)
                base = scene.header.frame_id or self.base_frame
                cam = info.header.frame_id or dimg.header.frame_id
                if not cam:
                    raise ValueError("scene.camera_info.header.frame_id (camera optical frame) is empty")
                # TF first: the network takes ~30 s and the arm may move (wrist camera)
                T_bc = self._lookup(base, cam, scene.header.stamp)

                # ---- inference (camera frame)
                status(f"running Contact-GraspNet on {len(objs)} object(s) {[o.object_id for o in objs]}")
                out, run_dir = self.net.estimate(rgb, depth, K, segmap, min(self.thres, self.fallback), self.passes, self.z_min,
                                                 self.z_max, self.fill_table, self.local_regions)
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    res.message = "canceled"
                    return res

                # ---- to base_frame, filter, sort
                names = {o.object_id: o.class_name for o in objs}
                grasps, ranks, counts, low, rejected = [], [], {}, [], {}
                tight = {}
                for oid, g in out.items():
                    n = 0
                    ok = np.array([self._valid(T, c, obj_pts.get(int(oid)), plane)
                                   for T, c in zip(g["poses"], g["contacts"])], bool)
                    rejected[int(oid)] = int((~ok).sum())
                    sc = np.asarray(g["scores"])
                    thr = self.thres
                    if not np.any(ok & (sc >= self.thres)) and np.any(ok):
                        thr = self.fallback
                        low.append(int(oid))
                    fp = self._footprint(obj_pts.get(int(oid)), plane)
                    rk = np.array([self._rank(T, s, fp, plane) for T, s in zip(g["poses"], sc)])
                    for i in np.argsort(-rk, kind="stable"):                 # best order first
                        T, s, good = g["poses"][i], sc[i], ok[i]
                        if not good:
                            continue
                        if self.max_per_obj > 0 and n >= self.max_per_obj:
                            break
                        Tb = T_bc @ T
                        if not (np.all(np.isfinite(Tb)) and np.isfinite(s)) or s < thr:
                            continue
                        w = self._width(T, obj_pts.get(int(oid)))
                        rw = self._raw_width(T, obj_pts.get(int(oid)))
                        if rw is not None and rw > self.hand_max - self.tight_play:
                            tight[int(oid)] = tight.get(int(oid), 0) + 1
                        ps = PoseStamped(header=scene.header, pose=rc.T_to_pose(Tb))
                        ps.header.frame_id = base
                        grasps.append(GraspPose(object_id=int(oid), class_name=names.get(int(oid), ""), pose=ps,
                                                score=float(s), width=w))
                        ranks.append(float(rk[i]))
                        n += 1
                    counts[int(oid)] = n
                heur = []
                if self.topdown and plane is not None:
                    for o in objs:
                        if any(g.object_id == o.object_id and g.score >= self.thres for g in grasps):
                            continue
                        r = self._topdown(obj_pts.get(o.object_id), plane)
                        if r is None:
                            continue
                        Tt, wt = r
                        ps = PoseStamped(header=scene.header, pose=rc.T_to_pose(T_bc @ Tt))
                        ps.header.frame_id = base
                        grasps.append(GraspPose(object_id=int(o.object_id), class_name=names.get(int(o.object_id), ""),
                                                pose=ps, score=float(self.topdown_score), width=wt))
                        ranks.append(float(self.topdown_score))
                        counts[int(o.object_id)] = counts.get(int(o.object_id), 0) + 1
                        heur.append(int(o.object_id))
                grasps = [grasps[i] for i in np.argsort(-np.asarray(ranks), kind="stable")]
                res.grasps = grasps
                res.success = len(grasps) > 0
                res.message = (f"{len(grasps)} grasp(s) in {base}, per object {counts}, "
                               f"{time.time() - t0:.1f}s, debug files in {run_dir}"
                               + (f"; LOW confidence (< {self.thres}) for objects {low}" if low else "")
                               + f"; rejected (tilt > {self.max_tilt:.0f} deg, below table, off the object or < {self.min_grip_w * 1000:.0f} mm of object between the fingers): {rejected}"
                               + (f"; TOP-DOWN fallback grasp (score {self.topdown_score}) added for objects {heur}" if heur else "")
                               + (f"; TIGHT fit (< {self.tight_play * 1000:.0f} mm play, grasps per object): {tight}" if tight else ""))
                if not res.success:
                    res.message = "no grasp above threshold; " + res.message
                if self.publish_debug:
                    pa = PoseArray(header=scene.header, poses=[g.pose.pose for g in grasps])
                    pa.header.frame_id = base
                    self.pub_poses.publish(pa)
                status(res.message)
                if res.success:
                    goal_handle.succeed()
                else:
                    goal_handle.abort()
            except Exception as e:
                self.get_logger().error(f"grasp generation failed: {type(e).__name__}: {e}")
                res.success, res.message = False, f"{type(e).__name__}: {e}"
                goal_handle.abort()
            return res


def main(args=None):
    rclpy.init(args=args)
    node = GraspNode()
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
