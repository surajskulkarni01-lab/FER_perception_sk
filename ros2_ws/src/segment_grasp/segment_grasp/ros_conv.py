"""numpy <-> ROS message helpers (no cv_bridge needed) and small geometry helpers."""
import numpy as np
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image, PointCloud2, PointField

_CH = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8UC1": 1, "8UC3": 3}


def image_to_bgr(msg):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> BGR uint8 (H,W,3)."""
    enc = msg.encoding
    if enc not in _CH:
        raise ValueError(f"unsupported colour encoding '{enc}'")
    c = _CH[enc]
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * c]
    a = a.reshape(msg.height, msg.width, c)
    if c == 1:
        return np.repeat(a, 3, axis=2).copy()
    if enc.startswith("rgb"):
        return np.ascontiguousarray(a[..., 2::-1])
    return np.ascontiguousarray(a[..., :3])


def depth_to_m(msg, z_min, z_max):
    """sensor_msgs/Image depth -> float32 metres, 0 = invalid.
    16UC1 / mono16 = millimetres (/1000), 32FC1 = metres. NaN, Inf, <= 0 and values outside [z_min, z_max] -> 0."""
    enc = msg.encoding
    end = ">" if msg.is_bigendian else "<"
    if enc in ("16UC1", "mono16"):
        dt, scale = np.dtype(end + "u2"), 0.001
    elif enc == "32FC1":
        dt, scale = np.dtype(end + "f4"), 1.0
    else:
        raise ValueError(f"unsupported depth encoding '{enc}' (need 16UC1 or 32FC1)")
    row = msg.step // dt.itemsize
    d = np.frombuffer(bytes(msg.data), dt).reshape(msg.height, row)[:, :msg.width].astype(np.float32) * scale
    d[~np.isfinite(d) | (d <= 0) | (d < z_min) | (d > z_max)] = 0.0
    return d


def bgr_to_image(bgr, header):
    m = Image(header=header, height=bgr.shape[0], width=bgr.shape[1], encoding="bgr8",
              is_bigendian=0, step=bgr.shape[1] * 3)
    m.data = np.ascontiguousarray(bgr, dtype=np.uint8).tobytes()
    return m


def mask_to_image(mask, header):
    m = Image(header=header, height=mask.shape[0], width=mask.shape[1], encoding="mono8",
              is_bigendian=0, step=mask.shape[1])
    m.data = (mask.astype(np.uint8) * 255).tobytes()
    return m


def image_to_mask(msg):
    """mono8 / 8UC1 mask image -> bool (H,W)."""
    if msg.encoding not in ("mono8", "8UC1"):
        raise ValueError(f"mask must be mono8, got '{msg.encoding}'")
    return np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width] > 0


def depth_m_to_image(depth, header):
    m = Image(header=header, height=depth.shape[0], width=depth.shape[1], encoding="32FC1",
              is_bigendian=0, step=depth.shape[1] * 4)
    m.data = np.ascontiguousarray(depth, dtype="<f4").tobytes()
    return m


def xyz_to_cloud(xyz, header):
    """(N,3) -> PointCloud2 with float32 x, y, z."""
    xyz = np.ascontiguousarray(xyz, dtype="<f4").reshape(-1, 3)
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    m = PointCloud2(header=header, height=1, width=len(xyz), fields=fields, is_bigendian=False,
                    point_step=12, row_step=12 * len(xyz), is_dense=True)
    m.data = xyz.tobytes()
    return m


def cloud_to_xyz(msg):
    if msg.width * msg.height == 0:
        return np.zeros((0, 3), np.float32)
    off = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    return np.stack([raw[:, off[k]:off[k] + 4].copy().view("<f4").reshape(-1) for k in "xyz"], 1)


def K_from_info(info):
    return np.array(info.k, dtype=np.float64).reshape(3, 3)


def backproject(depth, mask, K):
    """Pixels of mask with valid depth -> (N,3) camera optical frame: X=(u-cx)Z/fx, Y=(v-cy)Z/fy."""
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u].astype(np.float64)
    return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]


def quat_to_R(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    """Rotation matrix -> normalised quaternion (x, y, z, w), w >= 0. R is re-orthonormalised first."""
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.array(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def tf_to_T(tf):
    """geometry_msgs/TransformStamped -> 4x4."""
    t, r = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = quat_to_R(r.x, r.y, r.z, r.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def T_to_pose(T):
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    q = R_to_quat(T[:3, :3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in q)
    return p
