"""Detection wrapper around the MobileSAM pipeline in core/ (copied from grasp_mobileSam).

Same steps as one click in the grasp_mobileSam app: MobileSAMSegmenter.generate -> segment.process
(select_objects, split_mask, refine, clean_mask, assign_ids). MobileSAM is class-agnostic."""
import numpy as np

from . import legacy


class Detector:
    def __init__(self, core_dir, extra_paths=(), class_name="object"):
        legacy.setup(core_dir, extra_paths)
        import config as C                       # core/config.py (weights path, filter params)
        from segment import process              # per-capture segmentation steps (copied from main.py)
        from mobile_sam import MobileSAMSegmenter
        self.C = C
        self._process = process
        self.class_name = class_name
        self.sam = MobileSAMSegmenter()          # loads weights once + warm-up

    def detect(self, bgr, depth_m):
        """bgr uint8 (H,W,3), depth metres (H,W), 0 = invalid ->
        list of dict(id, mask bool (H,W), class_name, confidence), debug image (or None)."""
        masks = self.sam.generate(bgr)
        objs, dbg = self._process(bgr, depth_m, masks, self.sam)
        # MobileSAM gives no class and no per-object score after the filter/refine steps: confidence = 1.0
        return [dict(id=int(o["id"]), mask=o["mask"].astype(bool), class_name=self.class_name, confidence=1.0)
                for o in objs], dbg

    def overlay(self, bgr, dets):
        from visualization import draw, make_layer
        objs = [{"mask": d["mask"], "id": d["id"]} for d in dets]
        return draw(bgr, make_layer(bgr.shape, objs))


class SegmapDetector:
    """Test mode: the objects are read from a saved scene.npz segmap (no MobileSAM)."""

    def __init__(self, segmap, class_name="object"):
        self.segmap = segmap
        self.class_name = class_name

    def detect(self, bgr, depth_m):
        return [dict(id=int(i), mask=self.segmap == i, class_name=self.class_name, confidence=1.0)
                for i in np.unique(self.segmap) if i > 0], None

    def overlay(self, bgr, dets):
        out = bgr.copy()
        for d in dets:
            c = np.array([(d["id"] * 67) % 256, (d["id"] * 137) % 256, 255 - (d["id"] * 41) % 256], np.uint8)
            out[d["mask"]] = (0.5 * out[d["mask"]] + 0.5 * c).astype(np.uint8)
        return out
