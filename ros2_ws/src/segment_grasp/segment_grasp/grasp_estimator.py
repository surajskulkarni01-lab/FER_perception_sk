"""Grasp network wrapper: pretrained Contact-GraspNet (cgn-pytorch, "cgn2").

cgn2_core / cgn2_scene are in core/ (copied from grasp_mobileSam). The model is loaded ONCE in __init__.
estimate() runs the same inference as the existing app (table fill, gravity alignment, full scene + per-object
local regions, several passes) and returns grasps in the CAMERA optical frame."""
import os
import tempfile
import time

import numpy as np

from . import legacy


class GraspEstimator:
    def __init__(self, core_dir, extra_paths=(), device="", work_dir="/tmp/segment_grasp"):
        legacy.setup(core_dir, extra_paths)
        import cgn2_core
        import cgn2_scene
        self.scene = cgn2_scene
        cgn2_scene._MODEL, _ = cgn2_core.load(device or None)      # weights load once, at node start-up
        self.work_dir = os.path.expanduser(work_dir)
        os.makedirs(self.work_dir, exist_ok=True)

    def estimate(self, rgb, depth_m, K, segmap, thres=0.3, passes=5, z_min=0.10, z_max=0.60,
                 fill_table=True, local_regions=True):
        """rgb uint8 (H,W,3) RGB order, depth metres (0 = invalid), K 3x3, segmap int32 (0 = background, id > 0).
        Returns {id: dict(poses (M,4,4) camera frame, scores (M), contacts (M,3), widths (M))}, best first.
        Also writes grasps_cgn2.npz/.png into a temporary folder under work_dir (kept for debugging)."""
        import shutil
        old = sorted(x for x in os.listdir(self.work_dir) if x.startswith("grasp_"))
        for x in old[:-19]:                                          # keep the newest 20 runs
            shutil.rmtree(os.path.join(self.work_dir, x), ignore_errors=True)
        d = tempfile.mkdtemp(prefix=time.strftime("grasp_%Y%m%d_%H%M%S_"), dir=self.work_dir)
        npz = os.path.join(d, "scene.npz")
        np.savez(npz, rgb=rgb, depth=depth_m.astype(np.float32), K=K.astype(np.float64),
                 segmap=segmap.astype(np.int32))
        res = self.scene.run(npz, thres=thres, passes=passes, z_min=z_min, z_max=z_max, fill_table=fill_table,
                             local_regions=local_regions)
        return res, d
