from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

# ---- RealSense D405 stream ----
RS_DEPTH_WIDTH = 1280
RS_DEPTH_HEIGHT = 720
RS_COLOR_WIDTH = 1280
RS_COLOR_HEIGHT = 720
RS_FPS = 30
RS_USE_IR_ALIGNED_COLOR = False 
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ---- Depth-based filtering ----
USE_DEPTH_FILTER = True
RS_DEPTH_MIN_M = 0.10
RS_DEPTH_MAX_M = 0.60
DEPTH_MIN_VALID_FRAC = 0.30       # below this a mask is "no depth" (rejected only if it touches the border)
DEPTH_TABLE_TOL = 0.015           # mask this far below the table plane (m) -> rejected
DEPTH_FLAT_STD_TOL = 0.005        # (currently unused)
DEPTH_TABLE_MIN_PIXELS = 200
DEPTH_PLANE_MAX_SAMPLES = 4000
OFF_TABLE_INSIDE_FRAC = 0.5       # no-depth mask with less than this inside the table outline -> rejected

# ---- MobileSAM ----
MODEL_PATH = str(ROOT / "models" / "mobile_sam.pt")
DEVICE = "0"
SAM_IMGSZ = 1024
SAM_POINTS_PER_SIDE = 16
SAM_POINTS_BATCH = 64
SAM_PRED_IOU_THRESH = 0.85
SAM_STABILITY_THRESH = 0.90
SAM_CROP_NMS_THRESH = 0.7

# ---- Candidate filtering ----
FILTER_STRIDE = 8
MIN_AREA_FRAC = 0.0008
BACKGROUND_FRAC = 0.30
ILLUM_CHROMA_TOL = 6
ILLUM_SOFT_EDGE = 3.0
SHADOW_RATIO = 0.93
GLARE_RATIO = 1.07
TOUCH_MIN = 0.20
DUP_IOU = 0.70
NEST_FRAC = 0.90
NEST_COLOR_DIFF = 35
NEST_AB_DIFF = 12
NEST_BIG_FRAC = 0.25
GROUP_MIN_CHILD = 0.05
GROUP_COVER = 0.60
GROUP_MAX_OVERLAP = 0.20
MAX_OBJECTS = 30

# ---- Merge / split of kept masks ----
MERGE_MIN_CONTACT = 20            # px of real contact needed to glue two masks (was: any 1 px)
SPLIT_LINK_PX = 21                # pieces further apart than ~this become separate objects

# ---- Refinement / cleanup ----
REFINE_MASKS = True
REFINE_PAD = 0.15
REFINE_MIN_IOU = 0.6
REFINE_MIN_AREA_FRAC = 0.005
REFINE_MAX_AREA_FRAC = 0.30
HOLE_MAX_FRAC = 0.02
SMOOTH_SIGMA = 2.4

# ---- Output / visualization ----
SAVE_DEBUG = True
MASK_ALPHA = 0.5

# ---- Grasp prediction (pretrained Contact-GraspNet: cgn-pytorch) ----
GRASP_ENABLE = True               # run grasp prediction after every capture
GRASP_THRES = 0.3                 # min confidence of a grasp (0..1)
GRASP_PASSES = 5                  # forward passes (more = more grasp candidates, slower)
GRASP_LOCAL_REGIONS = True        # also one zoomed crop per object (more/better grasps on small objects, slower)
GRASP_MODEL = "cgn2"              # "nvidia" = NVIDIA's official weights (nvcgn_scene.py), "cgn2" = cgn-pytorch
GRASP_FORWARD_PASSES = 1          # nvidia: forward passes per region (NVIDIA default 1)
