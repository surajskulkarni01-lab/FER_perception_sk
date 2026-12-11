std_msgs/Header header                  # frame_id = base_frame, stamp = image stamp
sensor_msgs/Image rgb_image
sensor_msgs/Image depth_image
sensor_msgs/CameraInfo camera_info      # header.frame_id = camera optical frame
sensor_msgs/PointCloud2 scene_cloud     # optional, base_frame (empty unless requested)
DetectedObject[] objects
