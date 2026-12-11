"""Test client that prints short summaries (the full result holds whole images, too big for a terminal).

  ros2 run segment_grasp test_client detect                 # DetectObjects only
  ros2 run segment_grasp test_client grasps [scene.npz]     # GenerateGrasps only, scene built from a saved scene.npz
  ros2 run segment_grasp test_client both [ids...]          # detect, then grasps for all (or the given) object ids
Options for 'grasps': --base_frame fer_link0 --camera_frame camera_color_optical_frame"""
import argparse
import glob
import os
import sys

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Header

from segment_grasp_interfaces.action import DetectObjects, GenerateGrasps
from segment_grasp_interfaces.msg import DetectedObject, SceneData

from . import ros_conv as rc


def _call(node, action_type, name, goal, timeout):
    cli = ActionClient(node, action_type, name)
    if not cli.wait_for_server(timeout_sec=10.0):
        sys.exit(f"action server {name} not available (is the launch file running?)")
    fut = cli.send_goal_async(goal, feedback_callback=lambda f: print(f"  [feedback] {f.feedback.status}", flush=True))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=30.0)
    gh = fut.result()
    if gh is None or not gh.accepted:
        sys.exit(f"goal to {name} was rejected (busy?)")
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf, timeout_sec=timeout)
    if rf.result() is None:
        sys.exit(f"no result from {name} within {timeout:.0f} s")
    return rf.result().result


def _print_scene(r):
    print(f"DetectObjects: success={r.success}  message='{r.message}'")
    s = r.scene
    print(f"  frame={s.header.frame_id}  camera_frame={s.camera_info.header.frame_id}  "
          f"rgb={s.rgb_image.width}x{s.rgb_image.height} {s.rgb_image.encoding}  depth={s.depth_image.encoding}  "
          f"scene_cloud={s.scene_cloud.width} pts")
    for o in s.objects:
        print(f"  object {o.object_id} '{o.class_name}' conf {o.confidence:.2f}: {o.point_cloud.width} pts, "
              f"centroid=({o.centroid.x:+.3f},{o.centroid.y:+.3f},{o.centroid.z:+.3f}) m, "
              f"size=({o.bbox_size.x:.3f},{o.bbox_size.y:.3f},{o.bbox_size.z:.3f}) m")


def _print_grasps(r, top=3):
    print(f"GenerateGrasps: success={r.success}  message='{r.message}'")
    shown = {}
    for g in r.grasps:
        if shown.get(g.object_id, 0) >= top:
            continue
        shown[g.object_id] = shown.get(g.object_id, 0) + 1
        p, q = g.pose.pose.position, g.pose.pose.orientation
        print(f"  object {g.object_id}: score {g.score:.2f} width {g.width:.3f} m  frame {g.pose.header.frame_id}  "
              f"xyz=({p.x:+.3f},{p.y:+.3f},{p.z:+.3f})  quat=({q.x:+.3f},{q.y:+.3f},{q.z:+.3f},{q.w:+.3f}) "
              f"|q|={np.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2):.6f}")


def _scene_from_npz(path, base_frame, camera_frame, node):
    d = np.load(path)
    stamp = node.get_clock().now().to_msg()
    ch = Header(stamp=stamp, frame_id=camera_frame)
    K, depth, seg = d["K"].astype(np.float64), d["depth"].astype(np.float32), d["segmap"]
    from sensor_msgs.msg import CameraInfo
    info = CameraInfo(header=ch, height=depth.shape[0], width=depth.shape[1], k=K.reshape(-1).tolist())
    scene = SceneData(header=Header(stamp=stamp, frame_id=base_frame), camera_info=info,
                      rgb_image=rc.bgr_to_image(np.ascontiguousarray(d["rgb"][..., ::-1]), ch),
                      depth_image=rc.depth_m_to_image(depth, ch))
    for i in np.unique(seg):
        if i > 0:
            scene.objects.append(DetectedObject(object_id=int(i), class_name="object", confidence=1.0,
                                                mask=rc.mask_to_image(seg == i, ch)))
    return scene


def main(args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["detect", "grasps", "both"])
    ap.add_argument("rest", nargs="*", help="grasps: scene.npz path; both: object ids")
    ap.add_argument("--base_frame", default="camera_color_optical_frame")
    ap.add_argument("--camera_frame", default="camera_color_optical_frame")
    ap.add_argument("--scene_cloud", action="store_true")
    a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init(args=args)
    node = Node("segment_grasp_test_client")
    try:
        if a.mode in ("detect", "both"):
            g = DetectObjects.Goal(target_classes=[], include_scene_cloud=a.scene_cloud)
            r = _call(node, DetectObjects, "/segment_grasp/detect_objects", g, 120.0)
            _print_scene(r)
            if not r.success:
                sys.exit(1)
            scene = r.scene
        if a.mode == "grasps":
            path = a.rest[0] if a.rest else None
            if path is None:
                found = sorted(glob.glob(os.path.expanduser("~/data/segment_grasp/captures/capture_*/scene.npz")))
                if not found:
                    sys.exit("no scene.npz given and none in ~/data/segment_grasp/captures/")
                path = found[-1]
            print(f"scene file: {path}")
            scene = _scene_from_npz(path, a.base_frame, a.camera_frame, node)
        if a.mode in ("grasps", "both"):
            ids = [int(x) for x in a.rest] if a.mode == "both" else []
            g = GenerateGrasps.Goal(scene=scene, target_object_ids=ids)
            _print_grasps(_call(node, GenerateGrasps, "/segment_grasp/generate_grasps", g, 600.0))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
