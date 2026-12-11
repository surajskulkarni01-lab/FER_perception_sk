"""Puts this package's own core/ folder (copied segmentation + grasp modules) and the pip --target folders on sys.path.

The core modules use top-level imports (import config as C, from mask_filter import ...), as in grasp_mobileSam."""
import os
import sys

CORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core")


def setup(core_dir="", extra_paths=()):
    d = os.path.abspath(os.path.expanduser(core_dir)) if core_dir else CORE_DIR
    if not os.path.isfile(os.path.join(d, "config.py")):
        raise FileNotFoundError(f"core modules not found: {d}/config.py")
    for p in reversed([d] + [os.path.abspath(os.path.expanduser(x)) for x in extra_paths if x]):
        if os.path.isdir(p):
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
    return d
