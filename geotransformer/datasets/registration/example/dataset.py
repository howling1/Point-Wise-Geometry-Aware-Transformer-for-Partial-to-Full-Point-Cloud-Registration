# import sys
# [sys.path.append(i) for i in ['.', '..']]
import os.path as osp
import os
from pathlib import Path
from platform import node
from turtle import down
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
from geotransformer.modules.ops import grid_subsample, radius_search

class ExampleDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_root,
        subset,
        point_limit=None,
        downsample=True,
        voxel_size=0.03
    ):
        super(ExampleDataset, self).__init__()

        self.data_root = str(os.path.join(dataset_root, subset))
        self.pcd_pair_path_list = [str(os.path.join(self.data_root, dir)) for dir in os.listdir(str(Path(self.data_root)))]

        self.subset = subset
        self.point_limit = point_limit

        self.downsample=downsample
        # TODO the voxel size can be changed
        self.voxel_size = voxel_size

    def __len__(self):
        return len(self.pcd_pair_path_list)

    def __getitem__(self, index, debug=False):
        data_dict = {}

        # Read the src and tgt point cloud
        pcd_pair_path = self.pcd_pair_path_list[index]
        src_path = str(os.path.join(pcd_pair_path, "src.ply"))
        tgt_path = str(os.path.join(pcd_pair_path, "tgt.ply"))
        src_pcd = np.asarray(o3d.io.read_point_cloud(src_path).points)
        tgt_pcd = np.asarray(o3d.io.read_point_cloud(tgt_path).points)

        if debug:
            visualize_pair(src_pcd, tgt_pcd)

        raw_tgt_pcd = tgt_pcd
        raw_src_pcd = src_pcd

        if self.downsample:
            tgt_pcd = o3d_voxel_downsample(tgt_pcd, self.voxel_size)
            src_pcd = o3d_voxel_downsample(src_pcd, self.voxel_size)

            if debug:
                visualize_pair(src_pcd, tgt_pcd)

        # TODO read the ground truth transformation matrix (shape 4 x 4)
        transform = np.eye(4)
        transform[:3, :3] = np.eye(3)
        transform[:3, 3] = np.zeros((3))

        data_dict['raw_ref_points'] = raw_tgt_pcd.astype(np.float32)
        data_dict['raw_src_points'] = raw_src_pcd.astype(np.float32)
        data_dict['ref_points'] = tgt_pcd.astype(np.float32)
        data_dict['src_points'] = src_pcd.astype(np.float32)
        data_dict['ref_feats'] = np.ones((tgt_pcd.shape[0], 1), dtype=np.float32)
        data_dict['src_feats'] = np.ones((src_pcd.shape[0], 1), dtype=np.float32)
        data_dict['transform'] = transform.astype(np.float32)
        
        data_dict['id'] = index

        return data_dict

def o3d_voxel_downsample(points, voxel_size):
    o3d_pcd = o3d.geometry.PointCloud()
    o3d_pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    o3d_pcd = o3d_pcd.voxel_down_sample(voxel_size=voxel_size)
    return np.asarray(o3d_pcd.points)

def visualize_pair(src_pcd, tgt_pcd):
    import mayavi.mlab as mlab
    c_red = (224. / 255., 0 / 255., 125 / 255.)
    c_pink = (224. / 255., 75. / 255., 232. / 255.)
    c_blue = (52. / 255., 101. / 255., 164. / 255.)
    c_purple = (173. / 255., 127. / 255., 168. / 255.)
    scale_factor = 0.02
    # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
    mlab.points3d(src_pcd[ :, 0] , src_pcd[ :, 1], src_pcd[:,  2], scale_factor=0.025 , color=c_purple)
    mlab.points3d(tgt_pcd[ :, 0] , tgt_pcd[ :, 1], tgt_pcd[:,  2], scale_factor=scale_factor , color=c_blue)
    mlab.show()

if __name__ == '__main__':
    dataset_root = "/home/zhongliang/project/siyu/dataset/example_dataset"
    D = ExampleDataset(dataset_root=dataset_root, subset="train")

    for i in range (len(D)):
        D.__getitem__(i, debug=True)



     

