# How to build and run each model separately

Every model can be built and launched on its own, for example to test it on a different Orin.

## Once per Orin (HOST)

On a new Orin, first copy the repository and the whole `data/` folder, then:

```bash
cd ~/Projects/fer_perception
bash scripts/setup_local_assets.sh
./docker/build_image.sh
./docker/run_container.sh
```

At every login (HOST):

```bash
DISPLAY=:1 xhost +local:          # lets the container open windows
docker exec -it fer_perception bash
```

## Before every model (inside the container)

```bash
source /opt/ros/jazzy/setup.bash && cd ~/ros2_ws
```

## 1) MobileSAM app (grasp_mobileSam)

Needs `data/mobilesam/models`, `data/segment_grasp/models/cgn2_deps` and `data/pylibs`.

```bash
colcon build --symlink-install --merge-install --packages-select grasp_mobilesam && source install/setup.bash
ros2 launch grasp_mobilesam segment.launch.py
```

## 2) UCN

Needs `src/deps/UnseenObjectClustering` and `data/ucn/checkpoints`.
The first start in a new container downloads ResNet-34 weights, so it needs internet then.

```bash
colcon build --symlink-install --merge-install --packages-select ucn_segmentation && source install/setup.bash
ros2 launch ucn_segmentation ucn_live.launch.py
```

## 3) UOIS

Needs `src/deps/uois` and `data/uois/checkpoints`.

```bash
colcon build --symlink-install --merge-install --packages-select uois_segmentation && source install/setup.bash
ros2 launch uois_segmentation uois_live.launch.py
```

## 4) segment_grasp (MobileSAM + Contact-GraspNet)

Needs `data/segment_grasp/models/cgn2_deps` and `data/pylibs`.

```bash
colcon build --symlink-install --merge-install --packages-select segment_grasp_interfaces segment_grasp && source install/setup.bash
ros2 launch segment_grasp segment_grasp.launch.py                              # live, with window
ros2 launch segment_grasp segment_grasp.launch.py gui:=false                   # no window (behavior-tree mode)
ros2 launch segment_grasp segment_grasp.launch.py input_mode:=npz gui:=false   # offline, no camera
```

Test the actions from a second terminal in the container:

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && ros2 run segment_grasp test_client both
```

## All models together (menu: pick which one to run)

1. Build all packages once (inside the container):

   ```bash
   source /opt/ros/jazzy/setup.bash && cd ~/ros2_ws
   colcon build --symlink-install --merge-install
   ```

2. Run the menu (on the HOST, from the repository folder, container running):

   ```bash
   cd ~/Projects/fer_perception
   ./scripts/test_model.sh
   ```

   ```
   Which model do you want to test (live D405)?
     1) MobileSAM segmentation      (grasp_mobileSam app; also runs grasps on the capture)
     2) UCN  segmentation           (Unseen Object Clustering, ucn_segmentation)
     3) UOIS segmentation           (UOIS-Net-3D, uois_segmentation)
     4) Contact-GraspNet pipeline   (segment_grasp: MobileSAM objects + grasp poses)
   Select 1-4:
   ```

   Or skip the menu with the number: `./scripts/test_model.sh 3`.
   The script checks that the D405 is on USB and the container is running, stops a model left running from
   before (only one program can use the camera), then launches the chosen one. Q / Esc (or Ctrl+C) stops it;
   run the script again to pick the next model.

## Notes

- Always build with `--merge-install`: the existing install uses it, and mixing both styles breaks `install/`.
- Only one model can use the camera at a time on the same Orin.
- In every window: left-click = capture + run the model, Q or Esc = quit.
- Results are saved in `data/<model>/...` (see the main README).
