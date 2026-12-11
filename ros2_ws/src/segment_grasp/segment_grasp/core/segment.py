"""Per-capture segmentation steps, copied from grasp_mobileSam/main.py (process, _desc)."""
import numpy as np

import config as C
from mask_filter import assign_ids, clean_mask, select_objects, split_mask
from visualization import draw_debug


def _desc(masks):
    """Short description (centroid + area) of each mask, for the stage log."""
    out = []
    for m in masks:
        ys, xs = np.nonzero(m)
        out.append(f"({int(xs.mean())},{int(ys.mean())}) a={len(ys)}" if len(ys) else "(empty)")
    return out


def process(frame, depth, masks, sam):
    chosen, reasons = select_objects(frame, masks, depth)
    dbg = draw_debug(frame, masks, reasons) if C.SAVE_DEBUG else None
    print(f"[stage 1: selected+merged] {len(chosen)}: {_desc(chosen)}")

    # split masks made of far-apart pieces so nothing is lost in clean_mask
    parts = [p for m in chosen for p in split_mask(m)]
    print(f"[stage 2: after split]     {len(parts)}: {_desc(parts)}")

    refined = list(sam.refine(frame, np.stack(parts))) if parts else []
    print(f"[stage 3: after refine]    {len(refined)}: {_desc(refined)}")

    final = [m for m in map(clean_mask, refined) if m.sum() >= C.MIN_AREA_FRAC * m.size]
    print(f"[stage 4: after clean]     {len(final)}: {_desc(final)}")

    objs = [{"mask": m} for m in final]
    assign_ids(objs, [], 1)
    return objs, dbg
