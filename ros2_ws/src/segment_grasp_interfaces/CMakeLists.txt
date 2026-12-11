cmake_minimum_required(VERSION 3.10)
project(segment_grasp_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/DetectedObject.msg"
  "msg/SceneData.msg"
  "msg/GraspPose.msg"
  "action/DetectObjects.action"
  "action/GenerateGrasps.action"
  DEPENDENCIES std_msgs sensor_msgs geometry_msgs action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
