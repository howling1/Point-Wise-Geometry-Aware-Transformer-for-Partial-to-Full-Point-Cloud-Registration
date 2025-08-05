import argparse
import os.path as osp
import time

import numpy as np

from geotransformer.engine import SingleTester
from geotransformer.utils.torch import release_cuda
from geotransformer.utils.common import ensure_dir, get_log_string
from geotransformer.utils.registration import get_correspondences, apply_transform

from dataset import test_data_loader
from config import make_cfg
from model import create_model
from loss import Evaluator



class Tester(SingleTester):
    def __init__(self, cfg):
        super().__init__(cfg)
        start_time = time.time()
        data_loader, neighbor_limits = test_data_loader(cfg, "test")
        loading_time = time.time() - start_time

        message = f'Data loader created: {loading_time:.3f}s collapsed.'
        self.logger.info(message)
        message = f'Calibrate neighbors: {neighbor_limits}.'
        self.logger.info(message)
        self.register_loader(data_loader)

        # model
        model = create_model(cfg).cuda()
        self.register_model(model)

        # evaluator
        self.evaluator = Evaluator(cfg).cuda()

        # preparation
        self.output_dir = osp.join(cfg.feature_dir, "test_result")
        ensure_dir(self.output_dir)

    def test_step(self, iteration, data_dict):
        output_dict = self.model(data_dict)
        return output_dict

    def eval_step(self, iteration, data_dict, output_dict):
        result_dict = self.evaluator(output_dict, data_dict)
        return result_dict

    def summary_string(self, iteration, data_dict, output_dict, result_dict):

        return ""

    def after_test_step(self, iteration, data_dict, output_dict, result_dict, vis=False):
        input_id = data_dict['id']

        file_name = osp.join(self.output_dir, f'{input_id}.npz')

        # print("current pcd path:", data_dict['file_path'])
        if vis:
            self.visualize(output_dict['src_points'].cpu().numpy(), output_dict['ref_points'].cpu().numpy(),
                output_dict['estimated_transform'].cpu().numpy(), data_dict['transform'].cpu().numpy(), 
                output_dict['correct_matches'].cpu().numpy(), output_dict['wrong_matches'].cpu().numpy())

        np.savez_compressed(
            file_name,
            ref_points=release_cuda(output_dict['ref_points']),
            src_points=release_cuda(output_dict['src_points']),
            ref_points_f=release_cuda(output_dict['ref_points_f']),
            src_points_f=release_cuda(output_dict['src_points_f']),
            ref_points_c=release_cuda(output_dict['ref_points_c']),
            src_points_c=release_cuda(output_dict['src_points_c']),
            ref_feats_c=release_cuda(output_dict['ref_feats_c']),
            src_feats_c=release_cuda(output_dict['src_feats_c']),
            ref_node_corr_indices=release_cuda(output_dict['ref_node_corr_indices']),
            src_node_corr_indices=release_cuda(output_dict['src_node_corr_indices']),
            ref_corr_points=release_cuda(output_dict['ref_corr_points']),
            src_corr_points=release_cuda(output_dict['src_corr_points']),
            corr_scores=release_cuda(output_dict['corr_scores']),
            gt_node_corr_indices=release_cuda(output_dict['gt_node_corr_indices']),
            gt_node_corr_overlaps=release_cuda(output_dict['gt_node_corr_overlaps']),
            estimated_transform=release_cuda(output_dict['estimated_transform']),
            transform=release_cuda(data_dict['transform']),
            # overlap=data_dict['overlap'],
        )

    def visualize(self, src_points, ref_points, estimated_transform, gt_transform, correct_matches, wrong_matches):
        transformed_src_points = apply_transform(src_points, estimated_transform)
        transformed_src_points_gt = apply_transform(src_points, gt_transform)

        import mayavi.mlab as mlab
        c_blue = (52. / 255., 101. / 255., 164. / 255.)
        c_purple = (173. / 255., 127. / 255., 168. / 255.)
        c_white = (255. / 255., 255 / 255., 255 / 255.)
        c_green = (115. / 255., 210 / 255., 22 / 255.)
        c_red = (239. / 255., 41 / 255., 41 / 255.)
        scale_factor = 3.

        # fig = mlab.figure(bgcolor=c_white)
        # mlab.points3d(src_points[ :, 0] , src_points[ :, 1], src_points[:,  2], scale_factor=scale_factor , color=c_purple)
        # mlab.points3d(ref_points[ :, 0] , ref_points[ :, 1], ref_points[:,  2], scale_factor=scale_factor , color=c_blue)
        # mlab.show()             

        # fig = mlab.figure(bgcolor=c_white)
        # mlab.points3d(src_points[ :, 0] , src_points[ :, 1], src_points[:,  2], scale_factor=scale_factor+0.005 , color=c_purple)
        # mlab.points3d(ref_points[ :, 0] , ref_points[ :, 1], ref_points[:,  2], scale_factor=scale_factor+0.005 , color=c_blue)

        # correct_matches = correct_matches.reshape([-1,2,3])
        # correct_indices = np.random.choice(correct_matches.shape[0], size=int(correct_matches.shape[0] * 0.1), replace=False)
        # correct_matches = correct_matches[correct_indices].reshape([-1,3])
        # mlab.plot3d(correct_matches[:, 0], correct_matches[:, 1], correct_matches[:, 2], color=c_green, tube_radius=None)
        # wrong_matches = wrong_matches.reshape([-1,2,3])
        # wrong_indices = np.random.choice(wrong_matches.shape[0], size=int(wrong_matches.shape[0] * 0.1), replace=False)
        # wrong_matches = wrong_matches[wrong_indices].reshape([-1,3])
        # mlab.plot3d(wrong_matches[:, 0], wrong_matches[:, 1], wrong_matches[:, 2], color=c_red, tube_radius = None)
        # mlab.show()        

        fig = mlab.figure(bgcolor=c_white)  
        mlab.points3d(transformed_src_points[ :, 0] , transformed_src_points[ :, 1], transformed_src_points[:,  2], scale_factor=scale_factor+0.1 , color=c_purple)
        mlab.points3d(ref_points[ :, 0] , ref_points[ :, 1], ref_points[:,  2], scale_factor=scale_factor , color=c_blue)
        mlab.show()        

        fig = mlab.figure(bgcolor=c_white)
        mlab.points3d(transformed_src_points_gt[ :, 0] , transformed_src_points_gt[ :, 1], transformed_src_points_gt[:,  2], scale_factor=scale_factor+0.1 , color=c_purple)
        mlab.points3d(ref_points[ :, 0] , ref_points[ :, 1], ref_points[:,  2], scale_factor=scale_factor , color=c_blue)
        mlab.show()      

def main():
    cfg = make_cfg()
    tester = Tester(cfg)
    tester.run()


if __name__ == '__main__':
    main()