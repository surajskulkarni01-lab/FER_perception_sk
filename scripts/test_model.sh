#!/bin/bash
# Pick one model and run it live on the RealSense D405, inside the running fer_perception container.
#
#   Terminal 1:  ./docker/run_container.sh          (leave it open)
#   Terminal 2:  ./scripts/test_model.sh            (menu)   or   ./scripts/test_model.sh 3
#
# Every model opens a window: left-click to capture + run the model, q / Esc (or Ctrl+C here) to stop.
# Results are saved under data/ (folder printed by each model).
set -euo pipefail

CONTAINER=fer_perception
NAMES=(
  ""
  "MobileSAM segmentation      (grasp_mobileSam app; also runs grasps on the capture)"
  "UCN  segmentation           (Unseen Object Clustering, ucn_segmentation)"
  "UOIS segmentation           (UOIS-Net-3D, uois_segmentation)"
  "Contact-GraspNet pipeline   (segment_grasp: MobileSAM objects + grasp poses)"
)
CMDS=(
  ""
  "ros2 launch grasp_mobilesam segment.launch.py"
  "ros2 launch ucn_segmentation ucn_live.launch.py"
  "ros2 launch uois_segmentation uois_live.launch.py"
  "ros2 launch segment_grasp segment_grasp.launch.py input_mode:=realsense gui:=true"
)

choice="${1:-}"
if [ -z "$choice" ]; then
  echo "Which model do you want to test (live D405)?"
  for i in 1 2 3 4; do echo "  $i) ${NAMES[$i]}"; done
  read -rp "Select 1-4: " choice
fi
[[ "$choice" =~ ^[1-4]$ ]] || { echo "Invalid choice: '$choice' (use 1-4)"; exit 1; }

# Camera on USB? (Intel vendor id 8086; D405 = 8086:0b5b)
if ! lsusb | grep -qi '8086:0b5b'; then
  echo "ERROR: RealSense D405 not found on USB. Plug it into a USB 3 port and try again."
  exit 1
fi

# Container running?
if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "ERROR: container '$CONTAINER' is not running."
  echo "Start it in another terminal from the repository root:  ./docker/run_container.sh"
  exit 1
fi

# Only one program can own the camera: stop camera users left over from an earlier test.
docker exec "$CONTAINER" bash -c \
  "pkill -f realsense2_camera_node; pkill -f 'grasp_mobilesam/segment'; pkill -f 'lib/segment_grasp/'; pkill -f ucn_node; pkill -f uois_node" \
  >/dev/null 2>&1 || true

echo "== ${NAMES[$choice]}"
echo "== ${CMDS[$choice]}"
exec docker exec -it "$CONTAINER" bash -ic "source ~/ros2_ws/install/setup.bash && ${CMDS[$choice]}"
