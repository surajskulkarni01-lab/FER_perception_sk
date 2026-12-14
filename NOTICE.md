# Notices

RealSense D405 perception stack for the FER. Copyright 2026 Georgios Katranis.
Licensed under the Apache License 2.0 (`LICENSE`), except where a package states otherwise.

## Derived work in this repository

- `docker/`: derived from internal tooling of Proximity Robotics & Automation GmbH
  (Copyright 2025), Apache-2.0, by way of fer_ros2. Each file carries its modification notice.

## Third-party models and code used by the packages

Weights and libraries are not in this repository; they live in the local `data/` folder (see
README, "Local data and weights"). Some of them are licensed for non-commercial research use only.

| Component | License | Source | Used in |
|---|---|---|---|
| MobileSAM (model and weights) | Apache-2.0 | https://github.com/ChaoningZhang/MobileSAM | `segment_grasp`, `grasp_mobileSam` |
| Contact-GraspNet (NVlabs) and its pretrained weights | NVIDIA Source Code License, non-commercial research use | https://github.com/NVlabs/contact_graspnet | `grasp_mobileSam/nvcgn_net.py` is a PyTorch re-implementation of its network for the original weights |
| cgn-pytorch 0.4.3 (Contact-GraspNet in PyTorch, by sebbyjp) | MIT (package metadata) | https://pypi.org/project/cgn-pytorch/ | `segment_grasp/core/cgn2_core.py`, `grasp_mobileSam/cgn2_*.py` |
| contact_graspnet_pytorch (elchun) | see upstream | https://github.com/elchun/contact_graspnet_pytorch | `grasp_mobileSam/cgn_infer.py` |
| UnseenObjectClustering (NVlabs) | NVIDIA Source Code License, non-commercial research use | https://github.com/NVlabs/UnseenObjectClustering | `ucn_segmentation`; code in `ros2_ws/src/deps/UnseenObjectClustering`, weights in `data/ucn/checkpoints` |
| UOIS-Net-3D (Christopher Xie et al.) and its checkpoints | MIT | https://github.com/chrisdxie/uois | `uois_segmentation` (node adapted from a local run_live.py); code in `ros2_ws/src/deps/uois`, weights in `data/uois/checkpoints` |

## Upstream code in `ros2_ws/src/deps`

| Folder | Upstream | Commit | License | Copied |
|---|---|---|---|---|
| `deps/UnseenObjectClustering` (`lib`, `experiments`, `tools`) | https://github.com/NVlabs/UnseenObjectClustering | `f5a00c78f61eff70a2477ab77475c12ef821d739` | NVIDIA Source Code License (`LICENSE.md`), non-commercial research use | `lib`, `experiments`, `tools`, `LICENSE.md`, `README.md` |
| `deps/uois` (`src`) | https://github.com/chrisdxie/uois | `c9d09c0735eea80770b403807dc7af1d814d69b4` | MIT (`LICENSE`) | `src`, `LICENSE`, `README.md` |

Local changes in `deps/UnseenObjectClustering` (made during porting and tuning; originals in `data/ucn/UnseenObjectClustering/_edit_backups/`):

- `lib/fcn/config.py`: `yaml.load(f)` -> `yaml.load(f, Loader=yaml.FullLoader)` (PyYAML 6).
- `lib/fcn/test_common.py`: matplotlib `Agg` backend; `plt.show()` -> save the figure to `~/data/ucn/out/<ms>.png`.
- `lib/fcn/test_dataset.py`: depth filter threshold in `filter_labels_depth` 0.8 -> 0.5.
- `lib/networks/resnet_dilated.py`, `lib/utils/evaluation.py`: `np.float`/`np.int`/`np.bool` -> `float`/`int`/`bool` (NumPy 2).
- `lib/utils/mean_shift.py`: tensors moved to CPU before boolean indexing; `index_select` -> plain indexing (CUDA tensor indexing).

`deps/uois` is unchanged.

## External components

Not part of this repository; `docker/Dockerfile.<arch>` downloads them when the image is built.

| Component | License | Source |
|---|---|---|
| ROS 2 Jazzy (`ros:jazzy-ros-base`), RViz | Apache-2.0, BSD-3-Clause | https://github.com/ros2 |
| librealsense2 | Apache-2.0 | https://github.com/realsenseai/librealsense |
| realsense-ros (`realsense2_camera`, `realsense2_description`) | Apache-2.0 | https://github.com/realsenseai/realsense-ros |
| vision_msgs | Apache-2.0 | https://github.com/ros-perception/vision_msgs |
| fer_interfaces (fer_ros2) | Apache-2.0 | https://github.com/GKnerd/fer_ros2 |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| torchvision | BSD-3-Clause | https://github.com/pytorch/vision |
| NVIDIA CUDA runtime libraries (dependencies of the PyTorch wheels) | NVIDIA Software License Agreement | https://pypi.org/user/nvidia/ |
