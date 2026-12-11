uint32 object_id
string class_name
geometry_msgs/PoseStamped pose          # gripper (hand) pose in base_frame: z = approach, x = closing direction,
                                        # fingertips 0.1034 m along z (Franka hand, Contact-GraspNet convention)
float32 score                           # network confidence 0..1
float32 width                           # gripper opening in metres
