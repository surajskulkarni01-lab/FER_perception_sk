# Installs NVIDIA Contact-GraspNet (official pretrained weights, PyTorch port) into grasp_mobilesam.
# Run on the Orin HOST with the container running; contact_graspnet_nvidia_54054.npz must be next to this file.
DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=$DIR/contact_graspnet_nvidia_54054.npz
SHA=301ad20e57045afc8610ada6bd54d40add2a99ed0d57a2f58530917b9c9ae30d
C=$(docker ps -q | head -n1)
if [ -z "$C" ]; then echo "No running container. Start it with ./docker/run_container.sh, leave it open, then run this again."
elif [ ! -f "$W" ]; then echo "ABORT: contact_graspnet_nvidia_54054.npz not found in $DIR - put it next to run_nvidia.sh"
elif [ "$(sha256sum "$W" | cut -d' ' -f1)" != "$SHA" ]; then echo "ABORT: contact_graspnet_nvidia_54054.npz is damaged or a different file (checksum mismatch) - download it again"
else
echo "Using container $C ($(docker ps --format '{{.Names}}' | head -n1))"
CH=$(docker exec "$C" sh -c 'printf %s "$HOME"')
MD=$CH/ros2_ws/src/grasp_mobileSam/models/contact_graspnet_nvidia
echo "[0/5] copying NVIDIA weights into the container -> $MD"
if docker exec "$C" mkdir -p "$MD" && docker cp "$W" "$C:$MD/contact_graspnet_nvidia_54054.npz" >/dev/null; then
docker exec -it "$C" bash -ic "$(cat <<'EOF'
set -u
PKG=$HOME/ros2_ws/src/grasp_mobileSam
MD=$PKG/models/contact_graspnet_nvidia
SHA=301ad20e57045afc8610ada6bd54d40add2a99ed0d57a2f58530917b9c9ae30d
echo "[1/5] python check"
python3 -c "import torch, numpy, yaml, cv2; print('      torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__)" || { echo "ABORT: a base module is missing (see the error above)"; exit 1; }
echo "[2/5] weights checksum in the container"
python3 -c "import hashlib,sys; h=hashlib.sha256(open('$MD/contact_graspnet_nvidia_54054.npz','rb').read()).hexdigest(); sys.exit(h!='$SHA')" && echo "      ok" || { echo "ABORT: weights checksum mismatch inside the container"; exit 1; }
echo "[3/5] code -> $PKG/nvcgn.py, nvcgn_net.py, nvcgn_scene.py + NVIDIA config.yaml"
put() { if [ -f "$1" ] && cmp -s "$1" "$1.new"; then rm "$1.new"; echo "      $(basename "$1") unchanged"; else [ -f "$1" ] && cp "$1" "$1.bak"; mv "$1.new" "$1"; echo "      $(basename "$1") written"; fi; }
cat > "$MD/config.yaml.new" <<'YEOF'
DATA:
  gripper_width: 0.08
  input_normals: false
  use_uniform_quaternions: False
  train_on_scenes: True
  labels:
    to_gpu: False
    bin_weights:
    - 0.16652107
    - 0.21488856
    - 0.37031708
    - 0.55618503
    - 0.75124664
    - 0.93943357
    - 1.07824539
    - 1.19423112
    - 1.55731375
    - 3.17161779
    contact_gather: knn
    filter_z: true
    k: 1
    max_radius: 0.005
    min_unique_pos_contacts: 1
    num_neg_contacts: 0
    num_pos_contacts: 10000
    offset_bins:
    - 0
    - 0.00794435329
    - 0.0158887021
    - 0.0238330509
    - 0.0317773996
    - 0.0397217484
    - 0.0476660972
    - 0.055610446
    - 0.0635547948
    - 0.0714991435
    - 0.08
    z_val: -0.1
  raw_num_points: 20000
  ndataset_points: 20000
  num_point: 2048
  sigma: 0.001
  clip: 0.005
  use_farthest_point: false
  train_and_test: false
  num_test_scenes: 1000
  intrinsics: 'realsense'
LOSS:
  min_geom_loss_divisor: 1.0
  max_geom_loss_divisor: 100.0
  offset_loss_type: sigmoid_cross_entropy
  too_small_offset_pred_bin_factor: 0
  topk_confidence: 512
MODEL:
  bin_offsets: true
  contact_distance_offset: true
  dir_vec_length_offset: false
  grasp_conf_head:
    conv1d: 1
    dropout_keep: 0.5
  grasp_dir_head:
    conv1d: 3
    dropout_keep: 0.7
  joint_head:
    conv1d: 4
    dropout_keep: 0.7
  joint_heads: false
  larger_model: false
  asymmetric_model: true
  model: contact_graspnet
  pointnet_fp_modules:
  - mlp:
    - 256
    - 256
  - mlp:
    - 256
    - 128
  - mlp:
    - 128
    - 128
    - 128
  pointnet_sa_module:
    group_all: true
    mlp:
    - 256
    - 512
    - 1024
  pointnet_sa_modules_msg:
  - mlp_list:
    - - 32
      - 32
      - 64
    - - 64
      - 64
      - 128
    - - 64
      - 96
      - 128
    npoint: 2048
    nsample_list:
    - 32
    - 64
    - 128
    radius_list:
    - 0.02
    - 0.04
    - 0.08
  - mlp_list:
    - - 64
      - 64
      - 128
    - - 128
      - 128
      - 256
    - - 128
      - 128
      - 256
    npoint: 512
    nsample_list:
    - 64
    - 64
    - 128
    radius_list:
    - 0.04
    - 0.08
    - 0.16
  - mlp_list:
    - - 64
      - 64
      - 128
    - - 128
      - 128
      - 256
    - - 128
      - 128
      - 256
    npoint: 128
    nsample_list:
    - 64
    - 64
    - 128
    radius_list:
    - 0.08
    - 0.16
    - 0.32
  pred_contact_approach: true
  pred_contact_base: true
  pred_contact_offset: true
  pred_contact_success: true
  pred_grasps_adds: false
  pred_grasps_adds_gt2pred: false
OPTIMIZER:
  adds_gt2pred_loss_weight: 1
  adds_loss_weight: 10
  approach_cosine_loss_weight: 1
  batch_size: 14
  bn_decay_clip: 0.99
  bn_decay_decay_rate: 0.5
  bn_decay_decay_step: 200000
  bn_init_decay: 0.5
  decay_rate: 0.7
  decay_step: 200000
  dir_cosine_loss_weight: 1
  learning_rate: 0.001
  max_epoch: 16
  momentum: 0.9
  offset_loss_weight: 1
  optimizer: adam
  score_ce_loss_weight: 1
TEST:
  center_to_tip: 0.0
  allow_zero_margin: 0
  bin_vals: max
  extra_opening: 0.005
  first_thres: 0.23
  second_thres: 0.18
  max_farthest_points: 150
  num_samples: 200
  save: false
  scale_fac:
  - 1.25
  - 1.0
  - 0.75
  - 0.5
  scales: false
  with_replacement: false
  filter_thres: 0.0001
YEOF
put "$MD/config.yaml"
cat > "$PKG/nvcgn.py.new" <<'PYEOF1'
"""NVIDIA Contact-GraspNet inference in PyTorch, with NVIDIA's pretrained weights (converted to .npz).

Generated by gen_nvcgn.py. Every function and method below except GraspEstimator.__init__ / _run_torch
is copied verbatim from NVlabs/contact_graspnet (commit 721706067cc7f7889c32afe7b4f7955eb90bd866):
  contact_graspnet/data.py, contact_graspnet/config_utils.py, contact_graspnet/contact_grasp_estimator.py.
Edits: predict_grasps runs the PyTorch network (nvcgn_net.py) instead of sess.run(...);
  load_config uses yaml.safe_load (PyYAML >= 6).
Code and weights: NVIDIA Source Code License (non-commercial research use).
"""
import os

import numpy as np
import torch
import yaml

import nvcgn_net

if not hasattr(np, "in1d"):          # removed in NumPy 2.4; NVIDIA's select_grasps uses it
    np.in1d = np.isin

def preprocess_pc_for_inference(input_pc, num_point, pc_mean=None, return_mean=False, use_farthest_point=False, convert_to_internal_coords=False):
    """
    Various preprocessing of the point cloud (downsampling, centering, coordinate transforms)  

    Arguments:
        input_pc {np.ndarray} -- Nx3 input point cloud
        num_point {int} -- downsample to this amount of points

    Keyword Arguments:
        pc_mean {np.ndarray} -- use 3x1 pre-computed mean of point cloud  (default: {None})
        return_mean {bool} -- whether to return the point cloud mean (default: {False})
        use_farthest_point {bool} -- use farthest point for downsampling (slow and suspectible to outliers) (default: {False})
        convert_to_internal_coords {bool} -- Convert from opencv to internal coordinates (x left, y up, z front) (default: {False})

    Returns:
        [np.ndarray] -- num_pointx3 preprocessed point cloud
    """
    normalize_pc_count = input_pc.shape[0] != num_point
    if normalize_pc_count:
        pc = regularize_pc_point_count(input_pc, num_point, use_farthest_point=use_farthest_point).copy()
    else:
        pc = input_pc.copy()
    
    if convert_to_internal_coords:
        pc[:,:2] *= -1

    if pc_mean is None:
        pc_mean = np.mean(pc, 0)

    pc -= np.expand_dims(pc_mean, 0)
    if return_mean:
        return pc, pc_mean
    else:
        return pc

def regularize_pc_point_count(pc, npoints, use_farthest_point=False):
    """
      If point cloud pc has less points than npoints, it oversamples.
      Otherwise, it downsample the input pc to have npoint points.
      use_farthest_point: indicates 
      
      :param pc: Nx3 point cloud
      :param npoints: number of points the regularized point cloud should have
      :param use_farthest_point: use farthest point sampling to downsample the points, runs slower.
      :returns: npointsx3 regularized point cloud
    """
    
    if pc.shape[0] > npoints:
        if use_farthest_point:
            _, center_indexes = farthest_points(pc, npoints, distance_by_translation_point, return_center_indexes=True)
        else:
            center_indexes = np.random.choice(range(pc.shape[0]), size=npoints, replace=False)
        pc = pc[center_indexes, :]
    else:
        required = npoints - pc.shape[0]
        if required > 0:
            index = np.random.choice(range(pc.shape[0]), size=required)
            pc = np.concatenate((pc, pc[index, :]), axis=0)
    return pc

def farthest_points(data, nclusters, dist_func, return_center_indexes=False, return_distances=False, verbose=False):
    """
      Performs farthest point sampling on data points.
      Args:
        data: numpy array of the data points.
        nclusters: int, number of clusters.
        dist_dunc: distance function that is used to compare two data points.
        return_center_indexes: bool, If True, returns the indexes of the center of 
          clusters.
        return_distances: bool, If True, return distances of each point from centers.
      
      Returns clusters, [centers, distances]:
        clusters: numpy array containing the cluster index for each element in 
          data.
        centers: numpy array containing the integer index of each center.
        distances: numpy array of [npoints] that contains the closest distance of 
          each point to any of the cluster centers.
    """
    if nclusters >= data.shape[0]:
        if return_center_indexes:
            return np.arange(data.shape[0], dtype=np.int32), np.arange(data.shape[0], dtype=np.int32)

        return np.arange(data.shape[0], dtype=np.int32)

    clusters = np.ones((data.shape[0],), dtype=np.int32) * -1
    distances = np.ones((data.shape[0],), dtype=np.float32) * 1e7
    centers = []
    for iter in range(nclusters):
        index = np.argmax(distances)
        centers.append(index)
        shape = list(data.shape)
        for i in range(1, len(shape)):
            shape[i] = 1

        broadcasted_data = np.tile(np.expand_dims(data[index], 0), shape)
        new_distances = dist_func(broadcasted_data, data)
        distances = np.minimum(distances, new_distances)
        clusters[distances == new_distances] = iter
        if verbose:
            print('farthest points max distance : {}'.format(np.max(distances)))

    if return_center_indexes:
        if return_distances:
            return clusters, np.asarray(centers, dtype=np.int32), distances
        return clusters, np.asarray(centers, dtype=np.int32)

    return clusters

def distance_by_translation_point(p1, p2):
    """
      Gets two nx3 points and computes the distance between point p1 and p2.
    """
    return np.sqrt(np.sum(np.square(p1 - p2), axis=-1))

def depth2pc(depth, K, rgb=None):
    """
    Convert depth and intrinsics to point cloud and optionally point cloud color
    :param depth: hxw depth map in m
    :param K: 3x3 Camera Matrix with intrinsics
    :returns: (Nx3 point cloud, point cloud color)
    """

    mask = np.where(depth > 0)
    x,y = mask[1], mask[0]
    
    normalized_x = (x.astype(np.float32) - K[0,2])
    normalized_y = (y.astype(np.float32) - K[1,2])

    world_x = normalized_x * depth[y, x] / K[0,0]
    world_y = normalized_y * depth[y, x] / K[1,1]
    world_z = depth[y, x]

    if rgb is not None:
        rgb = rgb[y,x,:]
        
    pc = np.vstack((world_x, world_y, world_z)).T
    return (pc, rgb)

def reject_median_outliers(data, m=0.4, z_only=False):
    """
    Reject outliers with median absolute distance m

    Arguments:
        data {[np.ndarray]} -- Numpy array such as point cloud

    Keyword Arguments:
        m {[float]} -- Maximum absolute distance from median in m (default: {0.4})
        z_only {[bool]} -- filter only via z_component (default: {False})

    Returns:
        [np.ndarray] -- Filtered data without outliers
    """
    if z_only:
        d = np.abs(data[:,2:3] - np.median(data[:,2:3]))
    else:
        d = np.abs(data - np.median(data, axis=0, keepdims=True))

    return data[np.sum(d, axis=1) < m]


def recursive_key_value_assign(d,ks,v):
    """
    Recursive value assignment to a nested dict

    Arguments:
        d {dict} -- dict
        ks {list} -- list of hierarchical keys
        v {value} -- value to assign
    """
    
    if len(ks) > 1:
        recursive_key_value_assign(d[ks[0]],ks[1:],v)
    elif len(ks) == 1:
        d[ks[0]] = v

def load_config(checkpoint_dir, batch_size=None, max_epoch=None, data_path=None, arg_configs=[], save=False):
    """
    Loads yaml config file and overwrites parameters with function arguments and --arg_config parameters

    Arguments:
        checkpoint_dir {str} -- Checkpoint directory where config file was copied to

    Keyword Arguments:
        batch_size {int} -- [description] (default: {None})
        max_epoch {int} -- "epochs" (number of scenes) to train (default: {None})
        data_path {str} -- path to scenes with contact grasp data (default: {None})
        arg_configs {list} -- Overwrite config parameters by hierarchical command line arguments (default: {[]})
        save {bool} -- Save overwritten config file (default: {False})

    Returns:
        [dict] -- Config
    """

    config_path = os.path.join(checkpoint_dir, 'config.yaml')
    config_path = config_path if os.path.exists(config_path) else os.path.join(os.path.dirname(__file__),'config.yaml')
    with open(config_path,'r') as f:
        global_config = yaml.safe_load(f)

    for conf in arg_configs:
        k_str, v = conf.split(':')
        try:
            v = eval(v)
        except:
            pass
        ks = [int(k) if k.isdigit() else k for k in k_str.split('.')]
        
        recursive_key_value_assign(global_config, ks, v)
        
    if batch_size is not None:
        global_config['OPTIMIZER']['batch_size'] = int(batch_size)
    if max_epoch is not None:
        global_config['OPTIMIZER']['max_epoch'] = int(max_epoch)
    if data_path is not None:
        global_config['DATA']['data_path'] = data_path
        
    global_config['DATA']['classes'] = None
    
    if save:
        with open(os.path.join(checkpoint_dir, 'config.yaml'),'w') as f:
            yaml.dump(global_config, f)

    return global_config



class GraspEstimator:
    """Same interface as NVIDIA's GraspEstimator; 'sess' arguments are ignored (kept for verbatim code)."""

    def __init__(self, cfg, weights_npz, device=None):
        self._contact_grasp_cfg = cfg
        d = cfg['DATA']
        self._num_input_points = d['raw_num_points'] if 'raw_num_points' in d else d['num_point']
        self.net, self.device = nvcgn_net.load(weights_npz, cfg, device)
        bins = np.array(d['labels']['offset_bins'])
        if cfg['TEST']['bin_vals'] == 'max':                      # = contact_graspnet.get_bin_vals
            vals = (bins[1:] + bins[:-1]) / 2
            vals[-1] = bins[-1]
        elif cfg['TEST']['bin_vals'] == 'mean':
            vals = bins[1:]
        else:
            raise NotImplementedError
        if not cfg['TEST']['allow_zero_margin']:
            vals = np.minimum(vals, d['gripper_width'] - cfg['TEST']['extra_opening'])
        self._bin_vals = torch.as_tensor(vals, dtype=torch.float32, device=self.device)

    def _run_torch(self, pc_batch):
        """= sess.run([grasp_preds, binary_seg_pred, pred_points, offset_bin_pred_vals]) of build_network()."""
        ep = self.net(torch.as_tensor(np.asarray(pc_batch, dtype=np.float32), device=self.device))
        off = self._bin_vals[torch.argmax(ep['grasp_offset_head'], dim=2)]
        app, base, pts = ep['approach_dir_head'], ep['grasp_dir_head'], ep['pred_points']
        R = torch.stack([base, torch.linalg.cross(app, base, dim=-1), app], dim=3)   # = build_6d_grasp(use_tf=True)
        t = pts + off[..., None] / 2 * base - 0.1034 * app
        G = torch.zeros(*pts.shape[:2], 4, 4, device=pts.device)
        G[..., :3, :3] = R
        G[..., :3, 3] = t
        G[..., 3, 3] = 1.0
        f = lambda x: x.detach().cpu().numpy()
        return f(G), f(ep['binary_seg_pred']), f(pts), f(off)

    def filter_segment(self, contact_pts, segment_pc, thres=0.00001):
        """
        Filter grasps to obtain contacts on specified point cloud segment
        
        :param contact_pts: Nx3 contact points of all grasps in the scene
        :param segment_pc: Mx3 segmented point cloud of the object of interest
        :param thres: maximum distance in m of filtered contact points from segmented point cloud
        :returns: Contact/Grasp indices that lie in the point cloud segment
        """
        filtered_grasp_idcs = np.array([],dtype=np.int32)
        
        if contact_pts.shape[0] > 0 and segment_pc.shape[0] > 0:
            try:
                dists = contact_pts[:,:3].reshape(-1,1,3) - segment_pc.reshape(1,-1,3)           
                min_dists = np.min(np.linalg.norm(dists,axis=2),axis=1)
                filtered_grasp_idcs = np.where(min_dists<thres)
            except:
                pass
            
        return filtered_grasp_idcs


    def extract_3d_cam_boxes(self, full_pc, pc_segments, min_size=0.3, max_size=0.6):
        """
        Extract 3D bounding boxes around the pc_segments for inference to create 
        dense and zoomed-in predictions but still take context into account.
        
        :param full_pc: Nx3 scene point cloud
        :param pc_segments: Mx3 segmented point cloud of the object of interest
        :param min_size: minimum side length of the 3D bounding box
        :param max_size: maximum side length of the 3D bounding box
        :returns: (pc_regions, obj_centers) Point cloud box regions and their centers        
        """
        
        pc_regions = {}
        obj_centers = {}
        
        for i in pc_segments:
            pc_segments[i] = reject_median_outliers(pc_segments[i], m=0.4, z_only=False)
            
            if np.any(pc_segments[i]):
                max_bounds = np.max(pc_segments[i][:,:3], axis=0)
                min_bounds = np.min(pc_segments[i][:,:3], axis=0)

                obj_extent = max_bounds - min_bounds
                obj_center = min_bounds + obj_extent/2
                
                # cube size is between 0.3 and 0.6 depending on object extents
                size = np.minimum(np.maximum(np.max(obj_extent)*2, min_size), max_size)
                print('Extracted Region Cube Size: ', size)
                partial_pc = full_pc[np.all(full_pc > (obj_center - size/2), axis=1) & np.all(full_pc < (obj_center + size/2),axis=1)]
                if np.any(partial_pc):
                    partial_pc = regularize_pc_point_count(partial_pc, self._contact_grasp_cfg['DATA']['raw_num_points'], use_farthest_point=self._contact_grasp_cfg['DATA']['use_farthest_point'])
                    pc_regions[i] = partial_pc
                    obj_centers[i] = obj_center

        return pc_regions, obj_centers


    def predict_grasps(self, sess, pc, constant_offset=False, convert_cam_coords=True, forward_passes=1):
        """
        Predict raw grasps on point cloud

        :param sess: tf.Session
        :param pc: Nx3 point cloud in camera coordinates
        :param convert_cam_coords: Convert from OpenCV to internal training camera coordinates (x left, y up, z front) and converts grasps back to openCV coordinates
        :param constant_offset: do not predict offset and place gripper at constant `extra_opening` distance from contact point
        :param forward_passes: Number of forward passes to run on each point cloud. default: 1
        :returns: (pred_grasps_cam, pred_scores, pred_points, gripper_openings) Predicted grasps/scores/contact-points/gripper-openings
        """
        
        # Convert point cloud coordinates from OpenCV to internal coordinates (x left, y up, z front)
        pc, pc_mean = preprocess_pc_for_inference(pc.squeeze(), self._num_input_points, return_mean=True, convert_to_internal_coords=convert_cam_coords)

        if len(pc.shape) == 2:
            pc_batch = pc[np.newaxis,:,:]

        if forward_passes > 1:
            pc_batch = np.tile(pc_batch, (forward_passes,1,1))
            

        # Run model inference
        pred_grasps_cam, pred_scores, pred_points, offset_pred = self._run_torch(pc_batch)

        pred_grasps_cam = pred_grasps_cam.reshape(-1, *pred_grasps_cam.shape[-2:])
        pred_points = pred_points.reshape(-1, pred_points.shape[-1])
        pred_scores = pred_scores.reshape(-1)
        offset_pred = offset_pred.reshape(-1)
        
        # uncenter grasps
        pred_grasps_cam[:,:3, 3] += pc_mean.reshape(-1,3)
        pred_points[:,:3] += pc_mean.reshape(-1,3)

        if constant_offset:
            offset_pred = np.array([[self._contact_grasp_cfg['DATA']['gripper_width']-self._contact_grasp_cfg['TEST']['extra_opening']]*self._contact_grasp_cfg['DATA']['num_point']])
        
        gripper_openings = np.minimum(offset_pred + self._contact_grasp_cfg['TEST']['extra_opening'], self._contact_grasp_cfg['DATA']['gripper_width'])

        with_replacement = self._contact_grasp_cfg['TEST']['with_replacement'] if 'with_replacement' in self._contact_grasp_cfg['TEST'] else False
        
        selection_idcs = self.select_grasps(pred_points[:,:3], pred_scores, 
                                            self._contact_grasp_cfg['TEST']['max_farthest_points'], 
                                            self._contact_grasp_cfg['TEST']['num_samples'], 
                                            self._contact_grasp_cfg['TEST']['first_thres'], 
                                            self._contact_grasp_cfg['TEST']['second_thres'] if 'second_thres' in self._contact_grasp_cfg['TEST'] else self._contact_grasp_cfg['TEST']['first_thres'], 
                                            with_replacement=self._contact_grasp_cfg['TEST']['with_replacement'])

        if not np.any(selection_idcs):
            selection_idcs=np.array([], dtype=np.int32)

        if 'center_to_tip' in self._contact_grasp_cfg['TEST'] and self._contact_grasp_cfg['TEST']['center_to_tip']:
            pred_grasps_cam[:,:3, 3] -= pred_grasps_cam[:,:3,2]*(self._contact_grasp_cfg['TEST']['center_to_tip']/2)
        
        # convert back to opencv coordinates
        if convert_cam_coords:
            pred_grasps_cam[:,:2, :] *= -1
            pred_points[:,:2] *= -1

        return pred_grasps_cam[selection_idcs], pred_scores[selection_idcs], pred_points[selection_idcs].squeeze(), gripper_openings[selection_idcs].squeeze()


    def predict_scene_grasps(self, sess, pc_full, pc_segments={}, local_regions=False, filter_grasps=False, forward_passes=1):
        """
        Predict num_point grasps on a full point cloud or in local box regions around point cloud segments.

        Arguments:
            sess {tf.Session} -- Tensorflow Session
            pc_full {np.ndarray} -- Nx3 full scene point cloud  

        Keyword Arguments:
            pc_segments {dict[int, np.ndarray]} -- Dict of Mx3 segmented point clouds of objects of interest (default: {{}})
            local_regions {bool} -- crop 3D local regions around object segments for prediction (default: {False})
            filter_grasps {bool} -- filter grasp contacts such that they only lie within object segments (default: {False})
            forward_passes {int} -- Number of forward passes to run on each point cloud. (default: {1})

        Returns:
            [np.ndarray, np.ndarray, np.ndarray, np.ndarray] -- pred_grasps_cam, scores, contact_pts, gripper_openings
        """

        pred_grasps_cam, scores, contact_pts, gripper_openings = {}, {}, {}, {}

        # Predict grasps in local regions or full pc
        if local_regions:
            pc_regions, _ = self.extract_3d_cam_boxes(pc_full, pc_segments)
            for k, pc_region in pc_regions.items():
                pred_grasps_cam[k], scores[k], contact_pts[k], gripper_openings[k] = self.predict_grasps(sess, pc_region, convert_cam_coords=True, forward_passes=forward_passes)
        else:
            pc_full = regularize_pc_point_count(pc_full, self._contact_grasp_cfg['DATA']['raw_num_points'])
            pred_grasps_cam[-1], scores[-1], contact_pts[-1], gripper_openings[-1] = self.predict_grasps(sess, pc_full, convert_cam_coords=True, forward_passes=forward_passes)
            print('Generated {} grasps'.format(len(pred_grasps_cam[-1])))

        # Filter grasp contacts to lie within object segment
        if filter_grasps:
            segment_keys = contact_pts.keys() if local_regions else pc_segments.keys()
            for k in segment_keys:
                j = k if local_regions else -1
                if np.any(pc_segments[k]) and np.any(contact_pts[j]):
                    segment_idcs = self.filter_segment(contact_pts[j], pc_segments[k], thres=self._contact_grasp_cfg['TEST']['filter_thres'])

                    pred_grasps_cam[k] = pred_grasps_cam[j][segment_idcs]
                    scores[k] = scores[j][segment_idcs]
                    contact_pts[k] = contact_pts[j][segment_idcs]
                    try:
                        gripper_openings[k] = gripper_openings[j][segment_idcs]
                    except:
                        print('skipped gripper openings {}'.format(gripper_openings[j]))

                    if local_regions and np.any(pred_grasps_cam[k]):
                        print('Generated {} grasps for object {}'.format(len(pred_grasps_cam[k]), k))
                else:
                    print('skipping obj {} since  np.any(pc_segments[k]) {} and np.any(contact_pts[j]) is {}'.format(k, np.any(pc_segments[k]), np.any(contact_pts[j])))

            if not local_regions:
                del pred_grasps_cam[-1], scores[-1], contact_pts[-1], gripper_openings[-1]

        return pred_grasps_cam, scores, contact_pts, gripper_openings


    def select_grasps(self, contact_pts, contact_conf, max_farthest_points = 150, num_grasps = 200, first_thres = 0.25, second_thres = 0.2, with_replacement=False):
        """
        Select subset of num_grasps by contact confidence thresholds and farthest contact point sampling. 

        1.) Samples max_farthest_points among grasp contacts with conf > first_thres
        2.) Fills up remaining grasp contacts to a maximum of num_grasps with highest confidence contacts with conf > second_thres
        
        Arguments:
            contact_pts {np.ndarray} -- num_point x 3 subset of input point cloud for which we have predictions 
            contact_conf {[type]} -- num_point x 1 confidence of the points being a stable grasp contact

        Keyword Arguments:
            max_farthest_points {int} -- Maximum amount from num_grasps sampled with farthest point sampling (default: {150})
            num_grasps {int} -- Maximum number of grasp proposals to select (default: {200})
            first_thres {float} -- first confidence threshold for farthest point sampling (default: {0.6})
            second_thres {float} -- second confidence threshold for filling up grasp proposals (default: {0.6})
            with_replacement {bool} -- Return fixed number of num_grasps with conf > first_thres and repeat if there are not enough (default: {False})

        Returns:
            [np.ndarray] -- Indices of selected contact_pts 
        """

        grasp_conf = contact_conf.squeeze()
        contact_pts = contact_pts.squeeze()

        conf_idcs_greater_than = np.nonzero(grasp_conf > first_thres)[0]
        _, center_indexes = farthest_points(contact_pts[conf_idcs_greater_than,:3], np.minimum(max_farthest_points, len(conf_idcs_greater_than)), distance_by_translation_point, return_center_indexes = True)

        remaining_confidences = np.setdiff1d(np.arange(len(grasp_conf)), conf_idcs_greater_than[center_indexes])
        sorted_confidences = np.argsort(grasp_conf)[::-1]
        mask = np.in1d(sorted_confidences, remaining_confidences)
        sorted_remaining_confidence_idcs = sorted_confidences[mask]
        
        if with_replacement:
            selection_idcs = list(conf_idcs_greater_than[center_indexes])
            j=len(selection_idcs)
            while j < num_grasps and conf_idcs_greater_than.shape[0] > 0:
                selection_idcs.append(conf_idcs_greater_than[j%len(conf_idcs_greater_than)])
                j+=1
            selection_idcs = np.array(selection_idcs)

        else:
            remaining_idcs = sorted_remaining_confidence_idcs[:num_grasps-len(conf_idcs_greater_than[center_indexes])]
            remaining_conf_idcs_greater_than = np.nonzero(grasp_conf[remaining_idcs] > second_thres)[0]
            selection_idcs = np.union1d(conf_idcs_greater_than[center_indexes], remaining_idcs[remaining_conf_idcs_greater_than])
        return selection_idcs


    def extract_point_clouds(self, depth, K, segmap=None, rgb=None, z_range=[0.2,1.8], segmap_id=0, skip_border_objects=False, margin_px=5):
        """
        Converts depth map + intrinsics to point cloud. 
        If segmap is given, also returns segmented point clouds. If rgb is given, also returns pc_colors.

        Arguments:
            depth {np.ndarray} -- HxW depth map in m
            K {np.ndarray} -- 3x3 camera Matrix

        Keyword Arguments:
            segmap {np.ndarray} -- HxW integer array that describes segeents (default: {None})
            rgb {np.ndarray} -- HxW rgb image (default: {None})
            z_range {list} -- Clip point cloud at minimum/maximum z distance (default: {[0.2,1.8]})
            segmap_id {int} -- Only return point cloud segment for the defined id (default: {0})
            skip_border_objects {bool} -- Skip segments that are at the border of the depth map to avoid artificial edges (default: {False})
            margin_px {int} -- Pixel margin of skip_border_objects (default: {5})

        Returns:
            [np.ndarray, dict[int:np.ndarray], np.ndarray] -- Full point cloud, point cloud segments, point cloud colors
        """

        if K is None:
            raise ValueError('K is required either as argument --K or from the input numpy file')
            
        # Convert to pc 
        pc_full, pc_colors = depth2pc(depth, K, rgb)

        # Threshold distance
        if pc_colors is not None:
            pc_colors = pc_colors[(pc_full[:,2] < z_range[1]) & (pc_full[:,2] > z_range[0])] 
        pc_full = pc_full[(pc_full[:,2] < z_range[1]) & (pc_full[:,2] > z_range[0])]
        
        # Extract instance point clouds from segmap and depth map
        pc_segments = {}
        if segmap is not None:
            pc_segments = {}
            obj_instances = [segmap_id] if segmap_id else np.unique(segmap[segmap>0])
            for i in obj_instances:
                if skip_border_objects and not i==segmap_id:
                    obj_i_y, obj_i_x = np.where(segmap==i)
                    if np.any(obj_i_x < margin_px) or np.any(obj_i_x > segmap.shape[1]-margin_px) or np.any(obj_i_y < margin_px) or np.any(obj_i_y > segmap.shape[0]-margin_px):
                        print('object {} not entirely in image bounds, skipping'.format(i))
                        continue
                inst_mask = segmap==i
                pc_segment,_ = depth2pc(depth*inst_mask, K)
                pc_segments[i] = pc_segment[(pc_segment[:,2] < z_range[1]) & (pc_segment[:,2] > z_range[0])] #regularize_pc_point_count(pc_segment, grasp_estimator._contact_grasp_cfg['DATA']['num_point'])

        return pc_full, pc_segments, pc_colors

PYEOF1
put "$PKG/nvcgn.py"
cat > "$PKG/nvcgn_net.py.new" <<'PYEOF2'
"""PyTorch re-implementation of NVIDIA Contact-GraspNet (NVlabs/contact_graspnet, contact_graspnet.get_model,
asymmetric_model=True, input_normals=False, bin_offsets=True) for NVIDIA's pretrained weights converted to .npz.

Layer-for-layer copy of the TensorFlow graph (pointnet2/utils/pointnet_util.py + tf_util.py):
  conv = 1x1 conv + bias -> batch norm (eps 1e-3, moving stats) -> ReLU ; dropout = identity at test time.
Custom ops follow the CUDA/C++ kernels in pointnet2/tf_ops:
  farthest_point_sample : start at index 0, next = argmax of min squared distance
  query_ball_point      : first nsample points (index order) with sqrt(d2) < radius, padded with the first hit
  three_nn              : 3 nearest by squared distance, ties -> lower index
Weights: NVIDIA Source Code License (non-commercial research use).
"""
import numpy as np
import torch
import torch.nn.functional as F

EPS_BN = 1e-3


# ------------------------------------------------------------------ custom ops (pure torch)
def fps(xyz, m):
    """xyz (B,N,3) -> idx (B,m) long. Same rule as farthestpointsamplingKernel."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    temp = torch.full((B, N), 1e38, device=xyz.device)
    old = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for j in range(1, m):
        p = xyz[ar, old]                                            # (B,3)
        d = ((xyz[..., 0] - p[:, 0:1]) ** 2 + (xyz[..., 1] - p[:, 1:2]) ** 2) + (xyz[..., 2] - p[:, 2:3]) ** 2
        temp = torch.minimum(temp, d)
        old = torch.argmax(temp, dim=1)
        idx[:, j] = old
    return idx


def ball_query(radius, nsample, xyz, new_xyz, chunk=256):
    """-> idx (B,M,nsample). Same rule as query_ball_point_gpu."""
    B, N, _ = xyz.shape
    M = new_xyz.shape[1]
    out = torch.zeros(B, M, nsample, dtype=torch.long, device=xyz.device)
    for b in range(B):
        x = xyz[b]
        for s in range(0, M, chunk):
            c = new_xyz[b, s:s + chunk]
            d2 = ((c[:, None, 0] - x[None, :, 0]) ** 2 + (c[:, None, 1] - x[None, :, 1]) ** 2) + (c[:, None, 2] - x[None, :, 2]) ** 2
            ok = torch.clamp(torch.sqrt(d2), min=1e-20) < radius
            cnt = torch.cumsum(ok.int(), 1)
            sel = ok & (cnt <= nsample)
            first = torch.argmax(ok.int(), 1)                       # first hit (always exists: centre is in xyz)
            idx = first[:, None].repeat(1, nsample)
            r, k = torch.nonzero(sel, as_tuple=True)
            idx[r, cnt[r, k] - 1] = k
            out[b, s:s + chunk] = idx
    return out


def three_nn(xyz1, xyz2):
    """xyz1 (B,n,3), xyz2 (B,m,3) -> squared dist (B,n,3), idx (B,n,3). Same rule as threenn_cpu."""
    B, n, _ = xyz1.shape
    m = xyz2.shape[1]
    d2 = ((xyz1[:, :, None, 0] - xyz2[:, None, :, 0]) ** 2 + (xyz1[:, :, None, 1] - xyz2[:, None, :, 1]) ** 2) \
        + (xyz1[:, :, None, 2] - xyz2[:, None, :, 2]) ** 2
    k = min(3, m)
    order = torch.sort(d2, dim=2, stable=True).indices[:, :, :k]
    dist = torch.gather(d2, 2, order)
    if k < 3:                                                       # kernel: unused slots keep 1e40 (inf in float) and index 0
        pad = 3 - k
        dist = torch.cat([dist, torch.full((B, n, pad), float("inf"), device=xyz1.device)], 2)
        order = torch.cat([order, torch.zeros(B, n, pad, dtype=torch.long, device=xyz1.device)], 2)
    return dist, order


def gather(points, idx):
    """points (B,N,C), idx (B,...) -> (B,...,C)"""
    B = points.shape[0]
    flat = idx.reshape(B, -1)
    g = torch.gather(points, 1, flat[..., None].expand(-1, -1, points.shape[-1]))
    return g.reshape(*idx.shape, points.shape[-1])


# ------------------------------------------------------------------ network
class NVContactGraspNet(torch.nn.Module):
    def __init__(self, weights, cfg):
        super().__init__()
        self.cfg = cfg
        for k, v in weights.items():
            self.register_buffer(k.replace("/", "__"), torch.as_tensor(np.asarray(v, dtype=np.float32)))

    def _p(self, name):
        return getattr(self, name.replace("/", "__"))

    def conv(self, x, scope, bn=True, relu=True):
        W = self._p(scope + "/weights")
        W = W.reshape(-1, W.shape[-2], W.shape[-1])[0]                # (cin, cout)
        y = x @ W + self._p(scope + "/biases")
        if bn:
            y = (y - self._p(scope + "/bn/moving_mean")) / torch.sqrt(self._p(scope + "/bn/moving_variance") + EPS_BN) \
                * self._p(scope + "/bn/gamma") + self._p(scope + "/bn/beta")
        return F.relu(y) if relu else y

    def sa_msg(self, xyz, points, cfg, scope):
        new_xyz = gather(xyz, fps(xyz, cfg["npoint"]))
        outs = []
        for i, (r, ns, mlp) in enumerate(zip(cfg["radius_list"], cfg["nsample_list"], cfg["mlp_list"])):
            idx = ball_query(r, ns, xyz, new_xyz)
            g = gather(xyz, idx) - new_xyz[:, :, None, :]
            if points is not None:
                g = torch.cat([gather(points, idx), g], -1)            # features first, then xyz (as TF msg)
            for j in range(len(mlp)):
                g = self.conv(g, f"{scope}/conv{i}_{j}")
            outs.append(g.max(dim=2).values)
        return new_xyz, torch.cat(outs, -1)

    def sa_all(self, xyz, points, mlp, scope):
        g = torch.cat([xyz, points], -1)                              # xyz first (as TF group_all), not centred
        for i in range(len(mlp)):
            g = self.conv(g, f"{scope}/conv{i}")
        return torch.zeros(xyz.shape[0], 1, 3, device=xyz.device), g.max(dim=1, keepdim=True).values

    def fp(self, xyz1, xyz2, points1, points2, mlp, scope):
        dist, idx = three_nn(xyz1, xyz2)
        dist = torch.clamp(dist, min=1e-10)
        inv = 1.0 / dist
        w = inv / inv.sum(2, keepdim=True)
        interp = (gather(points2, idx) * w[..., None]).sum(2)
        x = torch.cat([interp, points1], -1) if points1 is not None else interp
        for i in range(len(mlp)):
            x = self.conv(x, f"{scope}/conv_{i}")
        return x

    @staticmethod
    def l2n(x):
        return x / torch.sqrt(torch.clamp((x * x).sum(-1, keepdim=True), min=1e-12))

    @torch.no_grad()
    def forward(self, pc):
        """pc (B,N,3) internal coords, centred. Returns dict like end_points of get_model."""
        m = self.cfg["MODEL"]
        sa = m["pointnet_sa_modules_msg"]
        fpm = m["pointnet_fp_modules"]
        l0 = pc.to(torch.float32)                                     # TF placeholder is float32
        l1_xyz, l1 = self.sa_msg(l0, None, sa[0], "layer1")
        l2_xyz, l2 = self.sa_msg(l1_xyz, l1, sa[1], "layer2")
        l3_xyz, l3 = self.sa_msg(l2_xyz, l2, sa[2], "layer3")
        l4_xyz, l4 = self.sa_all(l3_xyz, l3, m["pointnet_sa_module"]["mlp"], "layer4")
        l3 = self.fp(l3_xyz, l4_xyz, l3, l4, fpm[0]["mlp"], "fa_layer1")
        l2 = self.fp(l2_xyz, l3_xyz, l2, l3, fpm[1]["mlp"], "fa_layer2")
        l1 = self.fp(l1_xyz, l2_xyz, l1, l2, fpm[2]["mlp"], "fa_layer3")
        feat = l1
        gdir = self.l2n(self.conv(self.conv(feat, "fc1"), "fc3", bn=False, relu=False))
        app = self.conv(self.conv(feat, "fc1_app"), "fc3_app", bn=False, relu=False)
        app = self.l2n(app - (gdir * app).sum(-1, keepdim=True) * gdir)
        off = self.conv(self.conv(feat, "fc1_off"), "fc2_off", bn=False, relu=False)
        seg = self.conv(self.conv(feat, "fc1_seg"), "fc2_seg", bn=False, relu=False)
        return dict(grasp_dir_head=gdir, approach_dir_head=app, grasp_offset_head=off,
                    binary_seg_head=seg, binary_seg_pred=torch.sigmoid(seg), pred_points=l1_xyz)


def load(npz_path, cfg, device=None):
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    w = dict(np.load(npz_path, allow_pickle=False))
    return NVContactGraspNet(w, cfg).to(dev).eval(), dev
PYEOF2
put "$PKG/nvcgn_net.py"
cat > "$PKG/nvcgn_scene.py.new" <<'PYEOF3'
"""Run NVIDIA Contact-GraspNet (official pretrained weights, PyTorch port in nvcgn.py) on a grasp_mobilesam scene.npz.
Same steps as NVIDIA's inference.py: depth + K + segmap -> point clouds -> predict_scene_grasps(local_regions,
filter_grasps). Writes grasps_nv.npz (obj<id>_poses/scores/contacts/widths, camera frame) + grasps_nv.png.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvcgn  # noqa: E402

MODEL_DIR = os.path.join(HERE, "models", "contact_graspnet_nvidia")
WEIGHTS = os.path.join(MODEL_DIR, "contact_graspnet_nvidia_54054.npz")
_EST = None


def _draw(rgb, K, grasps, path, top=5):
    """Top grasps per object as Panda gripper outlines (opening = predicted width), BGR png."""
    import cv2
    img = np.ascontiguousarray(rgb[..., ::-1])
    for oid, g in grasps.items():
        hsv = np.uint8([[[(int(oid) * 37) % 180, 230, 255]]])             # same colours as visualization.py
        col = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
        for r, (T, w) in enumerate(zip(g["poses"][:top], g["widths"][:top])):
            h = max(float(w), 0.01) / 2
            pts = np.array([[0, 0, 0], [0, 0, 0.066], [-h, 0, 0.066], [h, 0, 0.066], [-h, 0, 0.1034], [h, 0, 0.1034]])
            P = (T[:3, :3] @ pts.T).T + T[:3, 3]
            if np.any(P[:, 2] <= 0.01):
                continue
            uv = (K @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)
            for a, b in ((0, 1), (2, 3), (2, 4), (3, 5)):
                cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, 3 if r == 0 else 1, cv2.LINE_AA)
        if len(g["scores"]):
            c = g["contacts"][0]
            u, v = (K @ (c / c[2]))[:2].round().astype(int)
            for colr, th in (((0, 0, 0), 3), (col, 1)):
                cv2.putText(img, f"{oid}:{g['scores'][0]:.2f}", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colr, th)
    cv2.imwrite(path, img)


def _table_up(pc_full, pc_segments):
    """Table normal (pointing to the camera), only used to report the approach tilt."""
    if len(pc_full) < 3:
        return np.array([0.0, 0.0, -1.0])
    P = pc_full[np.random.default_rng(0).choice(len(pc_full), min(len(pc_full), 20000), replace=False)]
    c = np.median(P, 0)
    n = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
    return n if n @ (-c) > 0 else -n


def run(npz, z_min=0.10, z_max=0.60, forward_passes=1, local_regions=True, filter_grasps=True, device=None):
    """Returns {id: dict(poses (M,4,4) camera frame, scores, contacts, widths)} sorted best first."""
    global _EST
    if _EST is None:
        cfg = nvcgn.load_config(MODEL_DIR, batch_size=forward_passes)
        _EST = nvcgn.GraspEstimator(cfg, WEIGHTS, device)
    d = np.load(npz)
    depth, K, seg = d["depth"].astype(np.float32), d["K"].astype(np.float64), d["segmap"]
    rgb = d["rgb"] if "rgb" in d.files else None
    t0 = time.time()
    pc_full, pc_segments, _ = _EST.extract_point_clouds(depth, K, segmap=seg, rgb=rgb, z_range=[z_min, z_max])
    if len(pc_full) == 0:
        print(f"[nvcgn] no depth points between {z_min} and {z_max} m - nothing to grasp", flush=True)
        np.savez(os.path.join(os.path.dirname(os.path.abspath(npz)), "grasps_nv.npz"), K=K, segmap=seg)
        return {}
    pc_segments = {k: v for k, v in pc_segments.items() if len(v)}   # objects without depth: skipped, reported as 0
    G, S, Cp, W = _EST.predict_scene_grasps(None, pc_full, pc_segments=pc_segments, local_regions=local_regions,
                                            filter_grasps=filter_grasps, forward_passes=forward_passes)
    print(f"[nvcgn] {len(pc_full)} points, NVIDIA Contact-GraspNet, {time.time() - t0:.1f}s", flush=True)
    up = _table_up(pc_full, pc_segments)
    grasps, out = {}, {"K": K, "segmap": seg, "table_up": up}
    for i in sorted(int(k) for k in np.unique(seg) if k > 0):
        s = np.asarray(S.get(i, np.zeros(0))).reshape(-1)
        o = np.argsort(-s)
        g = dict(scores=s[o], poses=np.asarray(G.get(i, np.zeros((0, 4, 4)))).reshape(-1, 4, 4)[o],
                 contacts=np.asarray(Cp.get(i, np.zeros((0, 3)))).reshape(-1, 3)[o],
                 widths=np.asarray(W.get(i, np.zeros(0))).reshape(-1)[o])
        grasps[i] = g
        for k, v in g.items():
            out[f"obj{i}_{k}"] = v
        if len(s):
            T = g["poses"][0]
            tilt = np.degrees(np.arccos(np.clip(-T[:3, 2] @ up, -1, 1)))
            print(f"  object {i}: {len(s)} grasps, best {g['scores'][0]:.2f}, tilt {tilt:.0f} deg, width {g['widths'][0] * 100:.1f} cm, "
                  f"xyz_cam=({T[0, 3]:+.3f},{T[1, 3]:+.3f},{T[2, 3]:+.3f}) m", flush=True)
        else:
            print(f"  object {i}: 0 grasps", flush=True)
    cap = os.path.dirname(os.path.abspath(npz))
    np.savez(os.path.join(cap, "grasps_nv.npz"), **out)
    if rgb is not None:
        _draw(rgb, K, grasps, os.path.join(cap, "grasps_nv.png"))
    return grasps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?", default=None, help="default: newest outputs/capture_*/scene.npz")
    ap.add_argument("--z_min", type=float, default=0.10)
    ap.add_argument("--z_max", type=float, default=0.60)
    ap.add_argument("--forward_passes", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.npz is None:
        found = sorted(glob.glob(os.path.join(HERE, "outputs", "capture_*", "scene.npz")))
        if not found:
            sys.exit("No outputs/capture_*/scene.npz - take a capture first.")
        a.npz = found[-1]
    print(f"[nvcgn] scene={a.npz}")
    run(a.npz, a.z_min, a.z_max, a.forward_passes, device=a.device)
    cap = os.path.dirname(os.path.abspath(a.npz))
    saved = [f for f in ("grasps_nv.npz", "grasps_nv.png") if os.path.exists(os.path.join(cap, f))]
    print(f"[nvcgn] saved {' and '.join(saved)} in {cap}")


if __name__ == "__main__":
    main()
PYEOF3
put "$PKG/nvcgn_scene.py"
echo "[4/5] hook NVIDIA Contact-GraspNet into main.py (after every capture) + GRASP_MODEL in config.py"
cat > /tmp/patch_grasp_hook2.py <<'PYEOF9'
"""Grasp hook for grasp_mobilesam (main.py + config.py), version 2: NVIDIA Contact-GraspNet by default.
Works on the original main.py and on main.py with an earlier _grasps hook. Idempotent; the first original
is kept as *.bak_grasp; every anchor must match exactly once or nothing is written."""
import shutil
import sys
from pathlib import Path

PKG = Path(sys.argv[1])
main_py, cfg_py = PKG / "main.py", PKG / "config.py"
main_s, cfg_s = main_py.read_text(), cfg_py.read_text()

HELPER = '''def _grasps(npz):
    """Pretrained Contact-GraspNet on the capture just saved (GRASP_MODEL in config.py). Never breaks segmentation."""
    try:
        import sys
        if str(C.ROOT) not in sys.path:
            sys.path.insert(0, str(C.ROOT))
        if getattr(C, "GRASP_MODEL", "nvidia") == "nvidia":
            import nvcgn_scene
            print("[nvcgn] predicting grasps (NVIDIA Contact-GraspNet)...", flush=True)
            nvcgn_scene.run(str(npz), C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M, getattr(C, "GRASP_FORWARD_PASSES", 1))
        else:
            import cgn2_scene
            print("[cgn2] predicting grasps (cgn-pytorch)...", flush=True)
            cgn2_scene.run(str(npz), C.GRASP_THRES, C.GRASP_PASSES, C.RS_DEPTH_MIN_M, C.RS_DEPTH_MAX_M,
                           local_regions=getattr(C, "GRASP_LOCAL_REGIONS", True))
    except Exception:
        print("[grasps] grasp prediction failed (segmentation results are saved):")
        traceback.print_exc()


'''
A1 = "def save_results(frame, depth, objs, layer, dbg, K=None):\n"
A2 = "                 segmap=instance_map.astype(np.int32))\n    return out_dir\n"
B2 = ("                 segmap=instance_map.astype(np.int32))\n"
      "    if getattr(C, \"GRASP_ENABLE\", False) and (out_dir / \"scene.npz\").exists():\n"
      "        _grasps(out_dir / \"scene.npz\")\n"
      "    return out_dir\n")


def once(s, a, name):
    n = s.count(a)
    if n != 1:
        sys.exit(f"ABORT: main.py anchor '{name}' found {n} times (expected 1). Nothing changed.")


new_main = main_s
if HELPER in main_s:
    print("      main.py: hook (NVIDIA version) already present")
elif "def _grasps(npz):\n" in main_s:                          # earlier hook -> replace the helper only
    once(main_s, "def _grasps(npz):\n", "def _grasps")
    once(main_s, A1, "save_results def line")
    a = main_s.index("def _grasps(npz):\n")
    b = main_s.index(A1)
    if not a < b:
        sys.exit("ABORT: unexpected order of _grasps and save_results in main.py. Nothing changed.")
    new_main = main_s[:a] + HELPER + main_s[b:]
else:                                                         # original main.py
    once(main_s, A1, "save_results def line")
    once(main_s, A2, "end of save_results")
    if "import traceback\n" not in main_s:
        sys.exit("ABORT: main.py has no 'import traceback'. Nothing changed.")
    new_main = main_s.replace(A1, HELPER + A1).replace(A2, B2)

FULL = '''
# ---- Grasp prediction (pretrained Contact-GraspNet) ----
GRASP_ENABLE = True               # run grasp prediction after every capture
GRASP_MODEL = "nvidia"            # "nvidia" = NVIDIA's official weights (nvcgn_scene.py), "cgn2" = cgn-pytorch
GRASP_FORWARD_PASSES = 1          # nvidia: forward passes per region (NVIDIA default 1)
GRASP_THRES = 0.3                 # cgn2 only: min confidence of a grasp (0..1)
GRASP_PASSES = 5                  # cgn2 only: forward passes
GRASP_LOCAL_REGIONS = True        # cgn2 only: also one zoomed crop per object
'''
EXTRA = [('GRASP_MODEL', 'GRASP_MODEL = "nvidia"            # "nvidia" = NVIDIA\'s official weights (nvcgn_scene.py), "cgn2" = cgn-pytorch'),
         ('GRASP_FORWARD_PASSES', 'GRASP_FORWARD_PASSES = 1          # nvidia: forward passes per region (NVIDIA default 1)')]
if "GRASP_ENABLE" not in cfg_s:
    new_cfg = cfg_s.rstrip("\n") + "\n" + FULL
else:
    add = [line for key, line in EXTRA if key not in cfg_s]
    new_cfg = cfg_s.rstrip("\n") + "\n" + "\n".join(add) + "\n" if add else cfg_s

for path, old, new, what in ((main_py, main_s, new_main, "hook -> NVIDIA Contact-GraspNet"),
                             (cfg_py, cfg_s, new_cfg, "GRASP_MODEL / GRASP_FORWARD_PASSES")):
    if new == old:
        if path == cfg_py:
            print("      config.py: GRASP_* already present")
        continue
    bak = path.with_suffix(".py.bak_grasp")
    if not bak.exists():                                      # keep the very first original
        shutil.copy2(path, bak)
    path.write_text(new)
    print(f"      {path.name}: {what} (original kept as {bak.name})")
PYEOF9
python3 /tmp/patch_grasp_hook2.py "$PKG" || exit 1
echo "[5/5] check: NVIDIA Contact-GraspNet on the newest existing capture"
if ls "$PKG"/outputs/capture_*/scene.npz >/dev/null 2>&1; then
  cd "$PKG" && python3 nvcgn_scene.py 2>&1 | grep -E "^\[nvcgn\]|  object|Error|error"
else echo "      no capture yet - skipped"; fi
echo "DONE. Launch the app as usual; every click now writes grasps_nv.npz/png (NVIDIA Contact-GraspNet) into the capture folder."
EOF
)"
else echo "ABORT: could not copy the weights into the container"; fi
fi
