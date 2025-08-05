# import sys
# [sys.path.append(i) for i in ['.', '..']]
import os.path as osp
import os
from pathlib import Path
from scipy.spatial.transform import Rotation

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
from geotransformer.modules.ops import grid_subsample

class MultiBoneDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_root,
        subset,
        point_limit=None,
        use_augmentation=False,
        augmentation_noise=0.005,
        augmentation_rotation=1,
        overlap_threshold=None,
        return_corr_indices=False,
        matching_radius=None,
        n_partial=1, 
        partial_ratio=[0.2, 0.4]
    ):
        super(MultiBoneDataset, self).__init__()

        subdataset_dir = [str(os.path.join(dataset_root, sub_dir)) for sub_dir in os.listdir(str(Path(dataset_root)))]
        data_roots = [str(os.path.join(subdir, subset)) for subdir in subdataset_dir]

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
        self.aug_noise = augmentation_noise
        self.aug_rotation = augmentation_rotation

        self.n_partial = n_partial
        self.partial_ratio = partial_ratio
        self.trans_mag = 1.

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

        partial_ratio = random.uniform(self.partial_ratio[0], self.partial_ratio[1])

        data_dict = {}

        pcd_path = self.pcd_file_list[int(index/self.n_partial)]
        pcd = np.asarray(o3d.io.read_point_cloud(pcd_path).points)
        # # gird sample again for swin3d
        # pcd, _ = grid_subsample(points=torch.tensor(pcd).float(), lengths=torch.tensor([pcd.shape[0]]), voxel_size=2.0)
        # pcd = pcd.numpy()

        src_pcd, src_indices = crop(pcd , partial_ratio)
        tgt_pcd = pcd.copy() 
        src_overlap_score = torch.ones(src_pcd.shape[0])
        tgt_overlap_score = torch.zeros(tgt_pcd.shape[0]).scatter_(0, torch.tensor(src_indices), 1)

        src_pcd, src_overlap_score = permutate_pcd(src_pcd, src_overlap_score)
        tgt_pcd, tgt_overlap_score = permutate_pcd(tgt_pcd, tgt_overlap_score)   

        # TODO augmentation
        if self.use_augmentation:
            pass

        euler_ab = np.random.rand(3) * np.pi * 2  # anglez, angley, anglex
        rot = Rotation.from_euler('zyx', euler_ab).as_matrix()
        trans = np.random.uniform(-self.trans_mag, self.trans_mag, 3)
        transform = get_transform_from_rotation_translation(rot, trans)
        transform_in = inverse(transform)

        src_pcd = apply_transform(src_pcd, transform_in)
    
        # get correspondences
        if self.return_corr_indices:
            corr_indices = get_correspondences(tgt_pcd, src_pcd, transform, self.matching_radius)
            data_dict['corr_indices'] = corr_indices

        if debug:
            import mayavi.mlab as mlab
            c_red = (224. / 255., 0 / 255., 125 / 255.)
            c_pink = (224. / 255., 75. / 255., 232. / 255.)
            c_blue = (0. / 255., 0. / 255., 255. / 255.)
            scale_factor = 0.02
            # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
            mlab.points3d(src_pcd[ :, 0] , src_pcd[ :, 1], src_pcd[:,  2], scale_factor=scale_factor , color=c_red)
            mlab.points3d(tgt_pcd[ :, 0] , tgt_pcd[ :, 1], tgt_pcd[:,  2], scale_factor=scale_factor , color=c_blue)
            mlab.show()

        data_dict['ref_points'] = tgt_pcd.astype(np.float32)
        data_dict['src_points'] = src_pcd.astype(np.float32)
        data_dict['ref_feats'] = np.ones((tgt_pcd.shape[0], 1), dtype=np.float32)
        data_dict['src_feats'] = np.ones((src_pcd.shape[0], 1), dtype=np.float32)
        data_dict['transform'] = transform.astype(np.float32)
        
        data_dict['id'] = index
        data_dict['overlap'] = self.partial_ratio

        return data_dict

def permutate_pcd(pcd, overlap_score):
    # 打乱点的顺序
    state = np.random.get_state()
    pointcloud1 = np.random.permutation(pcd).T
    np.random.set_state(state)
    overlap_score = np.random.permutation(overlap_score).T

    return pcd, overlap_score

def crop(points, p_keep):
    random_point_index = np.random.randint(0, points.shape[0])
    M = int(p_keep * points.shape[0])
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=M, algorithm='ball_tree').fit(points)
    distances, indices = nbrs.kneighbors(points[random_point_index].reshape(1, -1))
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
    dataset_root = "/home/zhongliang/project/siyu/dataset/CT_hip_pcd_1024"
    D = BoneDataset(dataset_root=dataset_root, subset="train")

    for i in range (len(D)):
        D.__getitem__(i, debug=True)



     

