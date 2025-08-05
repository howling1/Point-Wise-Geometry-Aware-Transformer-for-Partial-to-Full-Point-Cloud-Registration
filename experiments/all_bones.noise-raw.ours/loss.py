import torch
import torch.nn as nn
from geotransformer.datasets.registration.multibones_condition.dataset import visualize

from geotransformer.modules.loss import WeightedCircleLoss
from geotransformer.modules.ops.transformation import apply_transform
from geotransformer.modules.registration.metrics import isotropic_transform_error, npmat2euler
from geotransformer.modules.ops.pairwise_distance import pairwise_distance
from geotransformer.utils.open3d import visualize_pair
from geotransformer.modules.ops import get_rotation_translation_from_transform


class CoarseMatchingLoss(nn.Module):
    def __init__(self, cfg):
        super(CoarseMatchingLoss, self).__init__()
        self.weighted_circle_loss = WeightedCircleLoss(
            cfg.coarse_loss.positive_margin,
            cfg.coarse_loss.negative_margin,
            cfg.coarse_loss.positive_optimal,
            cfg.coarse_loss.negative_optimal,
            cfg.coarse_loss.log_scale,
        )
        self.positive_overlap = cfg.coarse_loss.positive_overlap

    def forward(self, output_dict):
        ref_feats = output_dict['ref_feats_c']
        src_feats = output_dict['src_feats_c']
        gt_node_corr_indices = output_dict['gt_node_corr_indices']
        gt_node_corr_overlaps = output_dict['gt_node_corr_overlaps']
        gt_ref_node_corr_indices = gt_node_corr_indices[:, 0]
        gt_src_node_corr_indices = gt_node_corr_indices[:, 1]

        feat_dists = torch.sqrt(pairwise_distance(ref_feats, src_feats, normalized=True))

        overlaps = torch.zeros_like(feat_dists)
        overlaps[gt_ref_node_corr_indices, gt_src_node_corr_indices] = gt_node_corr_overlaps
        pos_masks = torch.gt(overlaps, self.positive_overlap)
        neg_masks = torch.eq(overlaps, 0)
        pos_scales = torch.sqrt(overlaps * pos_masks.float())

        loss = self.weighted_circle_loss(pos_masks, neg_masks, feat_dists, pos_scales)

        return loss


class FineMatchingLoss(nn.Module):
    def __init__(self, cfg):
        super(FineMatchingLoss, self).__init__()
        self.positive_radius = cfg.fine_loss.positive_radius

    def forward(self, output_dict, data_dict):
        scale = data_dict['scale']
        tgt_center = data_dict['tgt_center']

        ref_node_corr_knn_points = output_dict['ref_node_corr_knn_points']
        src_node_corr_knn_points = output_dict['src_node_corr_knn_points']
        ref_node_corr_knn_masks = output_dict['ref_node_corr_knn_masks']
        src_node_corr_knn_masks = output_dict['src_node_corr_knn_masks']
        matching_scores = output_dict['matching_scores']
        transform = data_dict['transform']

        src_node_corr_knn_points = apply_transform(src_node_corr_knn_points, transform)

        # normalize
        src_node_corr_knn_points = (src_node_corr_knn_points - tgt_center.unsqueeze(0).unsqueeze(0).repeat(src_node_corr_knn_points.shape[0], 1, 1)) / scale
        ref_node_corr_knn_points = (ref_node_corr_knn_points - tgt_center.unsqueeze(0).unsqueeze(0).repeat(ref_node_corr_knn_points.shape[0], 1, 1)) / scale

        dists = pairwise_distance(ref_node_corr_knn_points, src_node_corr_knn_points)  # (B, N, M)
        gt_masks = torch.logical_and(ref_node_corr_knn_masks.unsqueeze(2), src_node_corr_knn_masks.unsqueeze(1))
        gt_corr_map = torch.lt(dists, self.positive_radius ** 2)
        gt_corr_map = torch.logical_and(gt_corr_map, gt_masks)
        slack_row_labels = torch.logical_and(torch.eq(gt_corr_map.sum(2), 0), ref_node_corr_knn_masks)
        slack_col_labels = torch.logical_and(torch.eq(gt_corr_map.sum(1), 0), src_node_corr_knn_masks)

        labels = torch.zeros_like(matching_scores, dtype=torch.bool)
        labels[:, :-1, :-1] = gt_corr_map
        labels[:, :-1, -1] = slack_row_labels
        labels[:, -1, :-1] = slack_col_labels

        loss = -matching_scores[labels].mean()

        return loss


class OverallLoss(nn.Module):
    def __init__(self, cfg):
        super(OverallLoss, self).__init__()
        self.coarse_loss = CoarseMatchingLoss(cfg)
        self.fine_loss = FineMatchingLoss(cfg)
        self.weight_coarse_loss = cfg.loss.weight_coarse_loss
        self.weight_fine_loss = cfg.loss.weight_fine_loss

    def forward(self, output_dict, data_dict):
        coarse_loss = self.coarse_loss(output_dict)
        fine_loss = self.fine_loss(output_dict, data_dict)

        loss = self.weight_coarse_loss * coarse_loss + self.weight_fine_loss * fine_loss

        return {
            'loss': loss,
            'c_loss': coarse_loss,
            'f_loss': fine_loss,
        }


class Evaluator(nn.Module):
    def __init__(self, cfg):
        super(Evaluator, self).__init__()
        self.acceptance_overlap = cfg.eval.acceptance_overlap
        self.acceptance_radius = cfg.eval.acceptance_radius
        self.acceptance_rmse = cfg.eval.rmse_threshold

    @torch.no_grad()
    def evaluate_coarse(self, output_dict):
        ref_length_c = output_dict['ref_points_c'].shape[0]
        src_length_c = output_dict['src_points_c'].shape[0]
        gt_node_corr_overlaps = output_dict['gt_node_corr_overlaps']
        gt_node_corr_indices = output_dict['gt_node_corr_indices']
        masks = torch.gt(gt_node_corr_overlaps, self.acceptance_overlap)
        gt_node_corr_indices = gt_node_corr_indices[masks]
        gt_ref_node_corr_indices = gt_node_corr_indices[:, 0]
        gt_src_node_corr_indices = gt_node_corr_indices[:, 1]
        gt_node_corr_map = torch.zeros(ref_length_c, src_length_c).cuda()
        gt_node_corr_map[gt_ref_node_corr_indices, gt_src_node_corr_indices] = 1.0

        ref_node_corr_indices = output_dict['ref_node_corr_indices']
        src_node_corr_indices = output_dict['src_node_corr_indices']

        precision = gt_node_corr_map[ref_node_corr_indices, src_node_corr_indices].mean()

        return precision

    @torch.no_grad()
    def evaluate_fine(self, output_dict, data_dict):
        transform = data_dict['transform']
        ref_corr_points = output_dict['ref_corr_points']
        src_corr_points = output_dict['src_corr_points']
        scale = data_dict['scale']
        tgt_center = data_dict['tgt_center']

        src_corr_points_transformed = apply_transform(src_corr_points, transform)
        # normalize pcd
        src_corr_points_normalized = (src_corr_points_transformed - tgt_center) / scale
        ref_corr_points_normalized = (ref_corr_points - tgt_center) / scale

        # visualize_pair(src_corr_points_normalized.cpu(), ref_corr_points_normalized.cpu())

        corr_distances = torch.linalg.norm(ref_corr_points_normalized - src_corr_points_normalized, dim=1)
        precision = torch.lt(corr_distances, self.acceptance_radius).float()

        correct_ref = ref_corr_points[precision.bool()]
        correct_src = src_corr_points[precision.bool()]
        wrong_ref = ref_corr_points[~precision.bool()]
        wrong_src = src_corr_points[~precision.bool()]

        correct_n = correct_ref.shape[0]
        wrong_n = wrong_ref.shape[0]

        correct_matches = []
        for i in range(correct_n):
            correct_matches.append(correct_ref[i, :])
            correct_matches.append(correct_src[i, :])

        if len(correct_matches) == 0:
            correct_matches = torch.tensor(correct_matches)
        else:
            correct_matches = torch.stack(correct_matches, dim=0)

        wrong_matches = []
        for j in range(wrong_n):
            wrong_matches.append(wrong_ref[j, :])
            wrong_matches.append(wrong_src[j, :])

        if len(wrong_matches) == 0:
            wrong_matches = torch.tensor(wrong_matches)
        else:
            wrong_matches = torch.stack(wrong_matches, dim=0)

        precision = 0. if src_corr_points.shape[0] == 0 else precision.mean()

        return precision, correct_matches, wrong_matches

    @torch.no_grad()
    def chamfer_distance(self, points1, points2, dist_threshold=10):
        # 计算点集 points1 到 points2 的最小距离
        dist1 = torch.cdist(points1, points2).min(dim=1)[0]
        # 计算点集 points2 到 points1 的最小距离
        dist2 = torch.cdist(points2, points1).min(dim=1)[0]

        # 生成掩码，仅保留小于等于 threshold 的元素
        mask1 = dist1 <= dist_threshold
        mask2 = dist2 <= dist_threshold

        # 仅对符合条件的元素求和
        return dist1[mask1].mean() + dist2[mask2].mean()

    @torch.no_grad()
    def evaluate_registration(self, output_dict, data_dict):
        transform = data_dict['transform']
        est_transform = output_dict['estimated_transform']
        # # for testing the rmse correctness
        # est_transform = data_dict['transform']
        src_points = output_dict['src_points']
        ref_points = output_dict['ref_points']

        rre, rmse_t, rmse_r, mae_t, mae_r = isotropic_transform_error(transform, est_transform) # , m

        realignment_transform = torch.matmul(torch.inverse(transform), est_transform)
        aligned_src_points = apply_transform(src_points, est_transform)
        realigned_src_points_f = apply_transform(src_points, realignment_transform)
        # normalize pcd
        scale = data_dict['scale']
        tgt_center = data_dict['tgt_center']
        realigned_src_points_f_normalized = (realigned_src_points_f - tgt_center) / scale
        src_points_normalized = (src_points - tgt_center) / scale

        # visualize_pair(src_points.cpu(), realigned_src_points_f.cpu())

        rmse_normalized = torch.linalg.norm(realigned_src_points_f_normalized - src_points_normalized, dim=1)
        rmse = torch.linalg.norm(realigned_src_points_f - src_points, dim=1).mean()
        recall = torch.lt(rmse_normalized, self.acceptance_rmse).float().mean()
        ccd = self.chamfer_distance(aligned_src_points, ref_points)

        return rre, rmse_t, rmse_r, mae_t, mae_r, rmse, recall, ccd

    def forward(self, output_dict, data_dict):
        c_precision = self.evaluate_coarse(output_dict)
        f_precision, correct_matches, wrong_matches = self.evaluate_fine(output_dict, data_dict)
        rre, rmse_t, rmse_r, mae_t, mae_r, rmse, recall, ccd = self.evaluate_registration(output_dict, data_dict)
        # # TODO FMR
        # fmr_threshold = 0.05
        # f_fmr = torch.gt(f_precision, fmr_threshold).float()

        # prepare for R2 caculation
        gt_rotations, gt_translations = get_rotation_translation_from_transform(data_dict['transform'])
        pre_rotations, pre_translations = get_rotation_translation_from_transform(output_dict['estimated_transform'])
        pre_rotations = npmat2euler(pre_rotations.unsqueeze(0).detach().cpu().numpy(), seq='zyx').squeeze()
        gt_rotations = npmat2euler(gt_rotations.unsqueeze(0).detach().cpu().numpy(), seq='zyx').squeeze()
        rotation_gt_pre = (gt_rotations , pre_rotations )
        translation_gt_pre = (gt_translations.detach().cpu().numpy(), pre_translations.detach().cpu().numpy())

        output_dict['correct_matches'] = correct_matches
        output_dict['wrong_matches'] = wrong_matches

        # if rmse > 20:
        #     print(f_precision)
        #     print(data_dict['overlap'])
        #     visualize_pair(output_dict['src_points'].cpu(), output_dict['ref_points'].cpu(), factor=2.)

        return {
            # 'PIR': c_precision,
            'IR': f_precision,
            # 'RRE': rre,
            # 'RTE': rmse_t,
            'RMSE': rmse,
            'CCD': ccd,
            'RR': recall,
            # 'RMSE-R': rmse_r,
            # 'MAE-R': mae_r,
            # 'MAE-T': mae_t,
            'rotations': rotation_gt_pre,
            'translations': translation_gt_pre
        }
