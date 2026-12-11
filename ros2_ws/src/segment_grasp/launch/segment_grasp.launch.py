"""Both action servers with config/segment_grasp.yaml.

  ros2 launch segment_grasp segment_grasp.launch.py                          # live window + both nodes
  ros2 launch segment_grasp segment_grasp.launch.py gui:=false               # only the action servers (behavior tree)
  ros2 launch segment_grasp segment_grasp.launch.py input_mode:=npz static_tf:=true     # offline test
Hand-eye calibration (later; until then results are in the camera frame):
  static_tf:=true tf_parent:=fer_link8 tf_child:=camera_link tf_xyz:="x y z" tf_quat:="qx qy qz qw"
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    cfg = LaunchConfiguration("config").perform(context)
    over = {}
    for k in ("input_mode", "npz_path", "base_frame"):
        v = LaunchConfiguration(k).perform(context)
        if v:
            over[k] = v
    grasp_over = {"base_frame": over["base_frame"]} if "base_frame" in over else {}
    out = []
    if LaunchConfiguration("static_tf").perform(context).lower() in ("true", "1", "yes"):
        x, y, z = LaunchConfiguration("tf_xyz").perform(context).split()
        qx, qy, qz, qw = LaunchConfiguration("tf_quat").perform(context).split()
        out.append(Node(package="tf2_ros", executable="static_transform_publisher", name="segment_grasp_static_tf",
                        arguments=["--x", x, "--y", y, "--z", z, "--qx", qx, "--qy", qy, "--qz", qz, "--qw", qw,
                                   "--frame-id", LaunchConfiguration("tf_parent").perform(context),
                                   "--child-frame-id", LaunchConfiguration("tf_child").perform(context)]))
    return out + [
        Node(package="segment_grasp", executable="detection_node", namespace="segment_grasp", name="detection_node",
             parameters=[cfg, over], output="screen", emulate_tty=True),
        Node(package="segment_grasp", executable="grasp_node", namespace="segment_grasp", name="grasp_node",
             parameters=[cfg, grasp_over], output="screen", emulate_tty=True),
    ] + ([Node(package="segment_grasp", executable="live_gui", namespace="segment_grasp", name="live_gui",
               parameters=[cfg], output="screen", emulate_tty=True)]
         if LaunchConfiguration("gui").perform(context).lower() in ("true", "1", "yes") else [])


def generate_launch_description():
    share = get_package_share_directory("segment_grasp")
    pylibs = LaunchConfiguration("pylibs")
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=os.path.join(share, "config", "segment_grasp.yaml")),
        DeclareLaunchArgument("input_mode", default_value="", description="topics | realsense | npz (empty = yaml)"),
        DeclareLaunchArgument("npz_path", default_value="", description="npz mode: scene.npz (empty = yaml/newest)"),
        DeclareLaunchArgument("base_frame", default_value="", description="empty = yaml"),
        DeclareLaunchArgument("pylibs", default_value=os.path.expanduser("~/data/pylibs"),
                              description="pip --target folder with ultralytics and pyrealsense2"),
        DeclareLaunchArgument("gui", default_value="true", description="live window: click = detect + grasps"),
        DeclareLaunchArgument("static_tf", default_value="false"),
        DeclareLaunchArgument("tf_parent", default_value="fer_link8"),
        DeclareLaunchArgument("tf_child", default_value="camera_color_optical_frame"),
        DeclareLaunchArgument("tf_xyz", default_value="0 0 0"),
        DeclareLaunchArgument("tf_quat", default_value="0 0 0 1", description="qx qy qz qw"),
        SetEnvironmentVariable("PYTHONPATH", [pylibs, ":", EnvironmentVariable("PYTHONPATH", default_value="")]),
        OpaqueFunction(function=_nodes),
    ])
