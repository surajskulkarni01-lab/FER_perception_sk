#!/bin/bash
# Puts the network weights from data/models/ where the packages expect them.
# Run on the HOST from the repository root, after a fresh clone and after data/ is in place:
#     bash scripts/setup_local_assets.sh
# Then build the image (./docker/build_image.sh) or rebuild in the container.
# The weights are not in git (see README, "Local data and weights").
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M="$ROOT/data/models"
SRC="$ROOT/ros2_ws/src"

check() {  # file sha256
    [ -f "$1" ] || { echo "MISSING: $1"; exit 1; }
    echo "$2  $1" | sha256sum -c --quiet - || { echo "CHECKSUM MISMATCH: $1"; exit 1; }
}
check "$M/mobile_sam.pt"                   6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f
check "$M/contact_graspnet_nvidia_54054.npz" 301ad20e57045afc8610ada6bd54d40add2a99ed0d57a2f58530917b9c9ae30d

# segment_grasp: a real copy (setup.py installs core/models/*.pt as package data)
mkdir -p "$SRC/segment_grasp/segment_grasp/core/models"
cp -u "$M/mobile_sam.pt" "$SRC/segment_grasp/segment_grasp/core/models/mobile_sam.pt"

# grasp_mobileSam: MobileSAM as a link to the container path, NVIDIA Contact-GraspNet as a copy
ln -sfn /home/fer_perception/data/models/mobile_sam.pt "$SRC/grasp_mobileSam/models/mobile_sam.pt"
mkdir -p "$SRC/grasp_mobileSam/models/contact_graspnet_nvidia"
cp -u "$M/contact_graspnet_nvidia_54054.npz" "$SRC/grasp_mobileSam/models/contact_graspnet_nvidia/"

# experimental/mobile_sam: link to the container path
mkdir -p "$SRC/experimental/mobile_sam/models"
ln -sfn /home/fer_perception/data/models/mobile_sam.pt "$SRC/experimental/mobile_sam/models/mobile_sam.pt"

echo "weights in place."
for d in pylibs cgn2/_deps/cgn_pytorch UnseenObjectClustering; do
    [ -e "$ROOT/data/$d" ] || echo "NOTE: data/$d is missing (needed at runtime, see README)"
done
