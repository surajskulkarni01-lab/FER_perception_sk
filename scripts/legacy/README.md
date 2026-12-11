# Legacy one-time scripts — do not re-run

These scripts were used once, during development, to install or patch code inside the
running container. Most of them write Python files into `ros2_ws/src/...` (`cat > ...`), and
`install_segment_grasp.sh` carries an embedded copy of an early `segment_grasp`.

**Running one now would overwrite the committed source with an older version.** They are kept
only as a record of how the runtime dependencies in `data/` (cgn-pytorch in
`data/cgn2/_deps`, the NVIDIA Contact-GraspNet port, etc.) were set up.

| Script | What it did |
|---|---|
| `install_segment_grasp.sh` | Installed `segment_grasp` + `segment_grasp_interfaces` into the container and copied `mobile_sam.pt` into `core/models/` |
| `run_cgn.sh`, `run_cgn2.sh`, `diag_cgn.sh` | Contact-GraspNet (PyTorch ports) setup, inference and diagnostics for `grasp_mobileSam` |
| `run_nvidia.sh` | NVIDIA Contact-GraspNet port (`nvcgn*.py`); expected `contact_graspnet_nvidia_54054.npz` next to itself |
| `run_final.sh`, `run_speedup.sh`, `run_new_drawing.sh` | Later patches to the grasp code (batching, drawing) |
| `run_check_grasp.sh`, `run_verify.sh` | Added `check_grasp.py` / `verify_grasps.py` |

For a fresh clone use `scripts/setup_local_assets.sh` instead.
