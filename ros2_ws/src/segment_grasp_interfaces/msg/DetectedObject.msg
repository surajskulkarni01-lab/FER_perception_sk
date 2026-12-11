# One segmented object. 3D data is in the scene's base_frame (SceneData.header.frame_id).
uint32 object_id
string class_name                       # MobileSAM is class-agnostic: "object"
float32 confidence
sensor_msgs/Image mask                  # mono8, 255 = object, same size/frame as the source RGB image
sensor_msgs/PointCloud2 point_cloud     # object points (x, y, z float32) in base_frame
geometry_msgs/Point centroid            # in base_frame
geometry_msgs/Vector3 bbox_size         # axis-aligned extent in base_frame (2-98 percentile), metres
