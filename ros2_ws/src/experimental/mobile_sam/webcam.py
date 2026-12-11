import cv2

import config as C


class Webcam:
    def __init__(self):
        self.cap = cv2.VideoCapture(C.CAM_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():                      # fallback: default backend
            self.cap.release()
            self.cap = cv2.VideoCapture(C.CAM_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {C.CAM_INDEX} (change CAM_INDEX in config.py)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)
        for _ in range(5):                               # let auto-exposure settle
            self.cap.read()

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        if w != C.FRAME_WIDTH and w > 0:
            frame = cv2.resize(frame, (C.FRAME_WIDTH, max(1, round(h * C.FRAME_WIDTH / w))))
        return frame

    def release(self):
        self.cap.release()