import cv2
import numpy as np
import pyrealsense2 as rs

import config as C


class RealSenseCamera:
    """Intel RealSense D405 wrapper.

    Default mode (RS_USE_IR_ALIGNED_COLOR=False):
        depth 848x480 z16  +  color 640x480 BGR8, depth aligned to color.
    Alternative mode (RS_USE_IR_ALIGNED_COLOR=True):
        depth 848x480 z16  +  IR1 848x480 BGR8, perfectly aligned (same sensor),
        but the 'color' is IR-derived and looks gray.
    """

    def __init__(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = None

        if C.RS_USE_IR_ALIGNED_COLOR:
            # Same sensor as depth -> no aligner required
            self.config.enable_stream(rs.stream.depth, C.RS_DEPTH_WIDTH,
                                      C.RS_DEPTH_HEIGHT, rs.format.z16, C.RS_FPS)
            self.config.enable_stream(rs.stream.infrared, 1, C.RS_DEPTH_WIDTH,
                                      C.RS_DEPTH_HEIGHT, rs.format.bgr8, C.RS_FPS)
        else:
            self.config.enable_stream(rs.stream.depth, C.RS_DEPTH_WIDTH,
                                      C.RS_DEPTH_HEIGHT, rs.format.z16, C.RS_FPS)
            self.config.enable_stream(rs.stream.color, C.RS_COLOR_WIDTH,
                                      C.RS_COLOR_HEIGHT, rs.format.bgr8, C.RS_FPS)
            self.align = rs.align(rs.stream.color)

        try:
            self.profile = self.pipeline.start(self.config)
        except RuntimeError as e:
            self.pipeline = None
            raise RuntimeError(
                f"Failed to start RealSense (try changing RS_* in config.py): {e}"
            )

        self.depth_scale = self.profile.get_device() \
            .first_depth_sensor().get_depth_scale()

        # Intrinsics K of the stream the depth is aligned to (needed by Contact-GraspNet)
        if self.align is not None:
            intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        else:
            intr = self.profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
        s = C.FRAME_WIDTH / intr.width          # 1.0 when read() does not resize
        self.K = np.array([[intr.fx * s, 0.0, intr.ppx * s],
                           [0.0, intr.fy * s, intr.ppy * s],
                           [0.0, 0.0, 1.0]], dtype=np.float64)

        # Let auto-exposure settle
        for _ in range(10):
            try:
                self.pipeline.wait_for_frames(500)
            except RuntimeError:
                break

    def read(self):
        """Return (color_bgr_uint8, depth_m_float32) or (None, None).
        Both images share the same pixel grid. Height follows aspect ratio of
        the source stream; width is C.FRAME_WIDTH."""
        if self.pipeline is None:
            return None, None
        try:
            frames = self.pipeline.wait_for_frames(2000)
        except RuntimeError:
            return None, None

        if self.align is not None:
            frames = self.align.process(frames)
            color_frame = frames.get_color_frame()
        else:
            color_frame = frames.get_infrared_frame(1)
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return None, None

        color = np.asanyarray(color_frame.get_data())                # BGR uint8
        depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) \
                  * self.depth_scale                                # meters

        h, w = color.shape[:2]
        if w != C.FRAME_WIDTH:
            new_h = max(1, int(round(h * C.FRAME_WIDTH / w)))
            color = cv2.resize(color, (C.FRAME_WIDTH, new_h),
                               interpolation=cv2.INTER_AREA)
            depth_m = cv2.resize(depth_m, (C.FRAME_WIDTH, new_h),
                                 interpolation=cv2.INTER_NEAREST)
        return color, depth_m

    def release(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
