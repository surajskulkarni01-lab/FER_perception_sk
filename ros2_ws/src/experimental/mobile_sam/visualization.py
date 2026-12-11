import cv2
import numpy as np

import config as C


def color_for(obj_id):
    hsv = np.uint8([[[(obj_id * 37) % 180, 230, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _text(img, s, org, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(2, int(scale * 6)), cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def make_layer(shape, objs):
    h, w = shape[:2]
    color = np.zeros((h, w, 3), np.uint8)
    region = np.zeros((h, w), bool)
    items = []
    for o in sorted(objs, key=lambda o: -int(o["mask"].sum())):
        m, c = o["mask"], color_for(o["id"])
        color[m] = c
        region |= m
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ys, xs = np.nonzero(m)
        items.append((o["id"], c, cnts, (int(xs.mean()), int(ys.mean()))))
    return dict(color=color, region=region, items=items, count=len(objs))


def draw(frame, layer, status=""):
    out = frame.copy()
    count = 0
    if layer is not None:
        count = layer["count"]
        r = layer["region"]
        blend = cv2.addWeighted(layer["color"], C.MASK_ALPHA, frame, 1 - C.MASK_ALPHA, 0)
        out[r] = blend[r]
        for oid, c, cnts, (cx, cy) in layer["items"]:
            cv2.drawContours(out, cnts, -1, c, 2)
            _text(out, str(oid), (cx - 8, cy + 5), (255, 255, 255))
    _text(out, f"Objects: {count}   {status}", (10, 25), (0, 255, 0))
    return out


def draw_debug(frame, masks, reasons):
    """Every SAM candidate: green = kept by the filter, red = rejected (with the reason).
    Labels sit at each mask's centre and are staggered so they do not hide each other."""
    out = frame.copy()
    big = 0.004 * frame.shape[0] * frame.shape[1]
    for i, (m, r) in enumerate(zip(masks, reasons)):
        color = (0, 255, 0) if r == "" else (0, 0, 255)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cv2.drawContours(out, cnts, -1, color, 1)
        if m.sum() >= big:
            ys, xs = np.nonzero(m)
            x = max(2, int(xs.mean()) - 50)
            y = int(ys.mean()) + (i % 4 - 1) * 14
            _text(out, f"#{i} {r or 'kept'}", (x, y), color, 0.4)
    return out