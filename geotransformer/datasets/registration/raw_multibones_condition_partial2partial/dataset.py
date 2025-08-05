# import sys
# [sys.path.append(i) for i in ['.', '..']]
import os.path as osp
import os
from pathlib import Path
from platform import node
from turtle import down
from scipy.spatial.transform import Rotation
from sklearn.neighbors import NearestNeighbors

import numpy as np
import torch
import torch.utils.data
import open3d as o3d
import random

from geotransformer.utils.pointcloud import (
    random_sample_rotation,
    random_sample_rotation_v2,
    get_transform_from_rotation_translation,
)
from geotransformer.utils.registration import get_correspondences, apply_transform
from geotransformer.modules.ops import grid_subsample, radius_search

class RawConditionMultiBoneDatasetP2P(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_root,
        subset,
        point_limit=None,
        use_augmentation=True,
        augmentation_noise=0.005,
        augmentation_rotation=1,
        overlap_threshold=None,
        return_corr_indices=False,
        matching_radius=None,
        n_partial=2, 
        partial_ratio=[0.2, 0.5],
        downsample=True
    ):
        super(RawConditionMultiBoneDatasetP2P, self).__init__()

        subdataset_dir = [str(os.path.join(dataset_root, sub_dir)) for sub_dir in os.listdir(str(Path(dataset_root)))]
        data_roots = [str(os.path.join(subdir, subset)) for subdir in subdataset_dir]
        self.conditions = ["femur", "pelvis", "tibia", "cartilage"]
        # self.conditions = ("pelvis", "leg")

        self.pcd_file_list = []
        for root in data_roots:
            self.pcd_file_list += [str(os.path.join(root, f)) for f in os.listdir(str(Path(root))) if f.endswith(".ply")]

        self.subset = subset
        self.point_limit = point_limit
        self.overlap_threshold = overlap_threshold

        self.return_corr_indices = return_corr_indices
        self.matching_radius = matching_radius
        if self.return_corr_indices and self.matching_radius is None:
            raise ValueError('"matching_radius" is None but "return_corr_indices" is set.')

        self.use_augmentation = use_augmentation
        self.downsample=downsample
        # self.aug_noise = augmentation_noise
        # self.aug_rotation = augmentation_rotation

        self.n_partial = n_partial
        self.partial_ratio = partial_ratio
        self.trans_mag = 150.

        self.voxel_size = 0.03 # 0.03
        self.radius = [0.1, 0.15]  #[0.1, 0.15]
        self.down_radio = [0.3, 1.0]
        self.up_radio = [1., 3.]
        self.num_patches=10
        self.noise_points_ratio = 0.01
        self.noise_min = -5.
        self.noise_max = 5.
        self.scale = 0.01 
        self.clip = 0.05 #0.05


    def __len__(self):
        return len(self.pcd_file_list) * self.n_partial

    def __getitem__(self, index, debug=False):
        if self.subset == 'train':
            np.random.seed(index)
            random.seed(index)
        elif self.subset == 'val':
            np.random.seed(index **2)
            random.seed(index **2)
        else:
            np.random.seed(index **3)
            random.seed(index **3)

        # partial_ratio = random.uniform(self.partial_ratio[0], self.partial_ratio[1])
        # partial_ratio = 0.5

        data_dict = {}

        pcd_path = self.pcd_file_list[int(index/self.n_partial)]
        pcd = np.asarray(o3d.io.read_point_cloud(pcd_path).points)

        file_name = os.path.basename(pcd_path)

        for c in self.conditions:
            if c in file_name:
                condition = c

        # src_pcd, src_indices = crop(pcd , partial_ratio)
        # tgt_pcd = pcd.copy() 

        tgt_pcd, src_pcd = create_partial2partial_pair(pcd)

        np.random.shuffle(src_pcd)
        np.random.shuffle(tgt_pcd)
    
        # if debug:
        #     visualize_pair(src_pcd, tgt_pcd, factor=1.)

        # normalize tgt pcd
        tgt_center = np.mean(tgt_pcd, axis=0)
        tgt_pcd_centered = tgt_pcd - tgt_center
        scale = np.max(np.sqrt(np.sum(tgt_pcd_centered ** 2, axis=1)))
        tgt_pcd_scaled = tgt_pcd_centered / scale

        if self.use_augmentation:
            src_pcd_centered = src_pcd - tgt_center
            src_pcd_scaled = src_pcd_centered / scale

            inds, nodes = farthest_point_subsampling(src_pcd_scaled, num_patches=self.num_patches)
            np.random.shuffle(nodes)

            # radius down and up sample
            src_pcd_scaled = random_radius_upsample(nodes[int(self.num_patches/2):], src_pcd_scaled, self.radius, self.up_radio, False)
            src_pcd_scaled = random_radius_subsample(nodes[:int(self.num_patches/2)], src_pcd_scaled, self.radius, self.down_radio, False)

            # add jitter
            src_pcd_scaled = jitter_pcd(src_pcd_scaled, self.scale, self.clip, False)

            # denormalize src pcd
            src_pcd = src_pcd_scaled * scale + tgt_center

            if debug:
                visualize_pair(src_pcd, tgt_pcd, factor=1.)


        euler_ab = np.random.rand(3) * np.pi * 2  # anglez, angley, anglex
        rot = Rotation.from_euler('zyx', euler_ab).as_matrix()
        trans = np.random.uniform(-self.trans_mag, self.trans_mag, 3)
        transform = get_transform_from_rotation_translation(rot, trans)
        transform_in = inverse(transform)

        src_pcd = apply_transform(src_pcd, transform_in)

        # if debug:
        #     visualize_pair(src_pcd, tgt_pcd, factor=1.)

        src_center = np.mean(src_pcd, axis=0)
        src_pcd_centered = src_pcd - src_center  
        src_pcd_scaled = src_pcd_centered / scale

        # if debug:
        #     visualize_pair(src_pcd_scaled, tgt_pcd_scaled)


        # # TODO voxel downsampling
        if self.downsample:
            tgt_pcd_scaled = o3d_voxel_downsample(tgt_pcd_scaled, self.voxel_size)
            src_pcd_scaled = o3d_voxel_downsample(src_pcd_scaled, self.voxel_size)

            # if debug:
            #     visualize_pair(src_pcd_scaled, tgt_pcd_scaled)

        data_dict['raw_ref_points'] = tgt_pcd.astype(np.float32)
        data_dict['raw_src_points'] = src_pcd.astype(np.float32)
        data_dict['ref_points'] = tgt_pcd_scaled.astype(np.float32)
        data_dict['src_points'] = src_pcd_scaled.astype(np.float32)
        data_dict['ref_feats'] = np.ones((tgt_pcd_scaled.shape[0], 1), dtype=np.float32)
        data_dict['src_feats'] = np.ones((src_pcd_scaled.shape[0], 1), dtype=np.float32)
        data_dict['transform'] = transform.astype(np.float32)
        
        data_dict['id'] = index
        data_dict['partial_ratio'] = self.partial_ratio

        data_dict['condition'] = condition
        data_dict['src_center'] = src_center.astype(np.float32)
        data_dict['tgt_center'] = tgt_center.astype(np.float32)
        data_dict['scale'] = scale

        data_dict['file_path'] = pcd_path

        return data_dict


def o3d_voxel_downsample(points, voxel_size):
    o3d_pcd = o3d.geometry.PointCloud()
    o3d_pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    o3d_pcd = o3d_pcd.voxel_down_sample(voxel_size=voxel_size)
    return np.asarray(o3d_pcd.points)

def visualize_pair(src_pcd, tgt_pcd, factor=0.02):
    import mayavi.mlab as mlab
    c_red = (224. / 255., 0 / 255., 125 / 255.)
    c_pink = (224. / 255., 75. / 255., 232. / 255.)
    c_blue = (52. / 255., 101. / 255., 164. / 255.)
    c_purple = (173. / 255., 127. / 255., 168. / 255.)
    scale_factor = factor #0.02
    # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
    mlab.points3d(src_pcd[ :, 0] , src_pcd[ :, 1], src_pcd[:,  2], scale_factor=scale_factor+0.0001 , color=c_purple)
    mlab.points3d(tgt_pcd[ :, 0] , tgt_pcd[ :, 1], tgt_pcd[:,  2], scale_factor=scale_factor , color=c_blue)
    mlab.show()

def visualize(pcd, factor=0.02):
    import mayavi.mlab as mlab
    c_red = (224. / 255., 0 / 255., 125 / 255.)
    c_pink = (224. / 255., 75. / 255., 232. / 255.)
    c_blue = (0. / 255., 0. / 255., 255. / 255.)
    scale_factor = factor # 0.02
    # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
    mlab.points3d(pcd[ :, 0] , pcd[ :, 1], pcd[:,  2], scale_factor=scale_factor , color=c_red)
    mlab.show()


def farthest_point_subsampling(pcd, num_patches, debug=False):
    '''
    Farthest point sampling (FPS)
    :param pcd: point cloud in numpy.ndarray of shape [n, 3]
    :param num_patches: number of sub-sampled nodes (m)
    :return: inds: the list of indices of sub-sampled nodes
             nodes: sub-sampled nodes in numpy.ndarray of shape [m, 3]
    '''

    num_points = pcd.shape[0]
    inds = np.zeros(num_patches, dtype=np.int32)
    #inds[0] = 0
    inds[0] = np.random.randint(num_points)
    cur_point = pcd[inds[0], :]
    distances = np.linalg.norm(cur_point[np.newaxis, :] - pcd, axis=-1)

    for i in range(1, num_patches):
        farthest_id = np.argmax(distances)
        farthest_point = pcd[farthest_id, :]
        inds[i] = farthest_id
        cur_distances = np.linalg.norm(farthest_point[np.newaxis, :] - pcd, axis=-1)
        distances = np.minimum(distances, cur_distances)

    return inds, pcd[inds, :]

def create_partial2partial_pair(pcd):
    random_point_id = np.random.randint(pcd.shape[0])
    random_point = pcd[random_point_id, :]
    distances = np.linalg.norm(pcd - random_point, axis=-1)

    farthest_id1 = np.argmax(distances)
    farthest_point1 = pcd[farthest_id1, :]

    distances = np.linalg.norm(pcd - farthest_point1, axis=-1)
    farthest_id2 = np.argmax(distances)
    farthest_point2 = pcd[farthest_id2, :]

    # at least share a 20% overlap
    pcd_partial1, partial1_ids = crop(pcd, 0.9, farthest_id1)
    pcd_partial2, partial2_ids = crop(pcd, 0.5, farthest_id2)
    # _, partial2_removed_ids = crop(pcd, 0.3, farthest_id2)

    # overlap_ids = np.intersect1d(partial1_ids, partial2_ids)
    # to_remove_ids = np.setdiff1d(partial2_removed_ids, overlap_ids)
    # partial2_ids = np.setdiff1d(partial2_ids, to_remove_ids)
    # pcd_partial2 = pcd[partial2_ids]

    return pcd_partial1, pcd_partial2


def random_radius_subsample(nodes, points, radius_range, sample_range=[0.5,0.9], debug=False):
    inds_to_delete = []

    for i in range(nodes.shape[0]):
        random.seed(i)

        node = nodes[i]
        ratio = random.uniform(sample_range[0], sample_range[1])
        radius = random.uniform(radius_range[0], radius_range[1])

        distances = np.linalg.norm(points - node, axis=1)
        neighborhood_indices = np.where(distances < radius)[0]
        neighborhood_points = points[neighborhood_indices]

        if neighborhood_indices.shape[0] < 20:
            continue

        num_samples = int((1-ratio) * len(neighborhood_points))
        sampled_indices = np.random.choice(neighborhood_indices, num_samples, replace=False)
        inds_to_delete.append(sampled_indices)

    if len(inds_to_delete) > 1:
        inds_to_delete = np.unique(np.concatenate(inds_to_delete, axis=0))

    inds = np.arange(0, points.shape[0])
    # inds = np.setdiff1d(inds, inds_to_delete)
    mask = np.isin(inds, inds_to_delete, invert=True)
    inds = inds[mask]
    new_points = points[inds]

    # downsampled_points = points[inds_to_delete]
    # remaining_points = np.delete(points, inds_to_delete, axis=0)
    # new_points = np.vstack((remaining_points, downsampled_points))

    if debug:
        visualize(new_points)

    return new_points

def random_radius_upsample(nodes, points, radius_range, sample_range=[1., 3.], debug=False):
    point_to_add = []

    for i in range(nodes.shape[0]):
        random.seed(i)

        node = nodes[i]
        ratio = random.uniform(sample_range[0], sample_range[1])
        radius = random.uniform(radius_range[0], radius_range[1])

        distances = np.linalg.norm(points - node, axis=1)
        neighborhood_indices = np.where(distances < radius)[0]

        if neighborhood_indices.shape[0] < 10:
            continue

        neighborhood_points = points[neighborhood_indices]

        num_samples = int(ratio * len(neighborhood_points))

        for i in range(num_samples):
            idx1, idx2 = np.random.choice(neighborhood_indices, 2, replace=False)
            alpha = np.random.rand()
            new_point = alpha * points[idx1] + (1 - alpha) * points[idx2]
            point_to_add.append(new_point)

    point_to_add = np.stack(point_to_add, axis=0)
    upsampled_points = np.vstack((points, point_to_add))

    if debug:
        visualize(upsampled_points)

    return upsampled_points

def jitter_pcd(pcd, scale, clip, debug=False):
    noise = np.clip(np.random.normal(0.0, scale=scale, size=(pcd.shape[0], 3)), a_min=-clip, a_max=clip)
    noisified_pcd = pcd + noise  # Add noise to xyz

    if debug:
        visualize(noisified_pcd)

    return noisified_pcd



def compute_normals(points, radius=0.1, max_nn=30):
    o3d_points = o3d.geometry.PointCloud()
    o3d_points.points = o3d.utility.Vector3dVector(points[:, :3])
    o3d_points.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))

    return o3d_points.normals

def crop(points, p_keep, point_id=None):
    if point_id is None:
        point_id = np.random.randint(0, points.shape[0])

    M = int(p_keep * points.shape[0])
    nbrs = NearestNeighbors(n_neighbors=M, algorithm='ball_tree').fit(points)
    distances, indices = nbrs.kneighbors(points[point_id].reshape(1, -1))
    partial_points = points[indices.flatten()]

    return partial_points, indices.flatten()

def inverse(g: np.ndarray):
    """Returns the inverse of the SE3 transform

    Args:
        g: ([B,] 3/4, 4) transform

    Returns:
        ([B,] 3/4, 4) matrix containing the inverse

    """
    rot = g[..., :3, :3]  # (3, 3)
    trans = g[..., :3, 3]  # (3)

    inv_rot = np.swapaxes(rot, -1, -2)
    inverse_transform = np.concatenate([inv_rot, inv_rot @ -trans[..., None]], axis=-1)
    if g.shape[-2] == 4:
        inverse_transform = np.concatenate([inverse_transform, [[0.0, 0.0, 0.0, 1.0]]], axis=-2)

    return inverse_transform

if __name__ == '__main__':
    dataset_root = "/home/zhongliang/project/siyu/dataset/CT_multibones_unscaled"
    D = RawConditionMultiBoneDataset(dataset_root=dataset_root, subset="train")

    for i in range (len(D)):
        D.__getitem__(i, debug=True)



     

