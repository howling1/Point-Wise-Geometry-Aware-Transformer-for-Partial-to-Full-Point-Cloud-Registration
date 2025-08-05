import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython import embed

from geotransformer.modules.ops import point_to_node_partition, index_select, apply_transform
from geotransformer.modules.registration import get_node_correspondences
from geotransformer.modules.sinkhorn import LearnableLogOptimalTransport
from geotransformer.modules.geotransformer import (
    MultiScaleGeometricTransformer,
    SuperPointMatching,
    SuperPointTargetGenerator,
    RansacRegistration
)

from backbone import KPConvFPN


class GeoTransformer(nn.Module):
    def __init__(self, cfg):
        super(GeoTransformer, self).__init__()
        self.num_points_in_patch = cfg.model.num_points_in_patch
        self.matching_radius = cfg.model.ground_truth_matching_radius
        self.init_radius = cfg.backbone.init_radius

        # TODO 根据具体数据改改
        self.conditions=("femur", "pelvis", "tibia", "cartilage")
        # self.conditions=("pelvis", "leg")
        context_channels = 256
        self.embedding_table = nn.Embedding(len(self.conditions), context_channels)

        self.backbone = KPConvFPN(
            cfg.backbone.input_dim,
            cfg.backbone.output_dim,
            cfg.backbone.init_dim,
            cfg.backbone.kernel_size,
            cfg.backbone.init_radius,
            cfg.backbone.init_sigma,
            cfg.backbone.group_norm,
            # pd_norm=True,
            # conditions=self.conditions
        )

        self.transformer = MultiScaleGeometricTransformer(
            cfg.geotransformer.input_dim,
            cfg.geotransformer.output_dim,
            cfg.geotransformer.hidden_dim,
            cfg.geotransformer.num_heads,
            cfg.geotransformer.blocks,
            cfg.geotransformer.sigma_d,
            cfg.geotransformer.sigma_a,
            cfg.geotransformer.angle_k,
            reduction_a=cfg.geotransformer.reduction_a,
            # pd_norm=True,
            # conditions=self.conditions
        )

        self.coarse_target = SuperPointTargetGenerator(
            cfg.coarse_matching.num_targets, cfg.coarse_matching.overlap_threshold
        )

        self.coarse_matching = SuperPointMatching(
            cfg.coarse_matching.num_correspondences, cfg.coarse_matching.dual_normalization
        )

        self.fine_matching = RansacRegistration(
            cfg.fine_matching.topk,
            mutual=cfg.fine_matching.mutual,
            confidence_threshold=cfg.fine_matching.confidence_threshold,
            use_dustbin=cfg.fine_matching.use_dustbin,
            use_global_score=cfg.fine_matching.use_global_score,
            correspondence_threshold=cfg.fine_matching.correspondence_threshold,
            correspondence_limit=cfg.fine_matching.correspondence_limit,
            num_refinement_steps=cfg.fine_matching.num_refinement_steps,
            ransac_dist_threshold=cfg.ransac.distance_threshold
        )

        self.optimal_transport = LearnableLogOptimalTransport(cfg.model.num_sinkhorn_iterations)

    def forward(self, data_dict):
        output_dict = {}

        data_dict['init_radius'] = self.init_radius

        # Downsample point clouds
        feats = data_dict['features'].detach() # 1433 * 1 全1
        transform = data_dict['transform'].detach() # 4 * 4

        ref_length_c = data_dict['lengths'][-1][0].item() # 165
        ref_length_f = data_dict['lengths'][1][0].item() # 1023
        ref_length = data_dict['lengths'][0][0].item() # 1024

        points_c = data_dict['points'][-1].detach() # 227 * 3
        points_f = data_dict['points'][1].detach() # 1432 * 3
        points = data_dict['points'][0].detach() # 1433 * 3

        ref_points_c = points_c[:ref_length_c] # 165 * 3
        src_points_c = points_c[ref_length_c:] # 62 * 3
        ref_points_f = points_f[:ref_length_f] # 1023 * 3
        src_points_f = points_f[ref_length_f:] # 409 * 3
        ref_points = points[:ref_length] # 1024 * 3
        src_points = points[ref_length:] # 409 * 3
        # visualize(src_points.cpu())

        scale = data_dict['scale']
        tgt_center = data_dict['tgt_center']
        src_center = data_dict['src_center']

        output_dict['ref_points_c'] = ref_points_c # 165 * 3
        output_dict['src_points_c'] = src_points_c # 62 * 3
        output_dict['ref_points_f'] = ref_points_f # 1023 * 3
        output_dict['src_points_f'] = src_points_f # 409 * 3
        output_dict['ref_points'] = data_dict['raw_ref_points'] # 1024 * 3
        output_dict['src_points'] = data_dict['raw_src_points'] # 409 * 3 

        raw_ref_points_c = ref_points_c * scale + tgt_center
        raw_src_points_c = src_points_c * scale + src_center
        raw_ref_points_f = ref_points_f * scale + tgt_center
        raw_src_points_f = src_points_f * scale + src_center

        # 1. Generate ground truth node correspondences
        _, ref_node_masks, ref_node_knn_indices, ref_node_knn_masks = point_to_node_partition(
            raw_ref_points_f, raw_ref_points_c, self.num_points_in_patch
        ) # 165 bool（不形成patch的node）；165 * 64；165 * 64 bool（不在该patch中的mask）
        _, src_node_masks, src_node_knn_indices, src_node_knn_masks = point_to_node_partition(
            raw_src_points_f, raw_src_points_c, self.num_points_in_patch
        ) # 62；62 * 64；62 * 64

        raw_ref_padded_points_f = torch.cat([raw_ref_points_f, torch.zeros_like(raw_ref_points_f[:1])], dim=0) # 1024 * 3
        raw_src_padded_points_f = torch.cat([raw_src_points_f, torch.zeros_like(raw_src_points_f[:1])], dim=0) # 410 * 3
        raw_ref_node_knn_points = index_select(raw_ref_padded_points_f, ref_node_knn_indices, dim=0) # 165 * 64 * 3 （具体patch中点坐标）
        raw_src_node_knn_points = index_select(raw_src_padded_points_f, src_node_knn_indices, dim=0) # 62 * 64 * 3


        gt_node_corr_indices, gt_node_corr_overlaps = get_node_correspondences(
            raw_ref_points_c,
            raw_src_points_c,
            raw_ref_node_knn_points,
            raw_src_node_knn_points,
            transform,
            self.matching_radius,
            ref_masks=ref_node_masks,
            src_masks=src_node_masks,
            ref_knn_masks=ref_node_knn_masks,
            src_knn_masks=src_node_knn_masks,
            center=tgt_center,
            scale=scale
        )

        output_dict['gt_node_corr_indices'] = gt_node_corr_indices # 176 * 2 （indices pair）。可以看出存在一对多对应的情况
        output_dict['gt_node_corr_overlaps'] = gt_node_corr_overlaps # 176 （小于1的小数）

        # 获取context for ppt
        condition = data_dict["condition"]
        context = self.embedding_table(
            torch.tensor(
                [self.conditions.index(condition)], device=feats.device
            )
        )       
        data_dict['context'] = context

        # 2. KPFCNN Encoder
        feats_list = self.backbone(feats, data_dict) # 长度为3, 每层decoder的输出。1432 * 256; 866 * 512; 227 * 1024

        feats_c = feats_list[-1] # 227 * 1024
        feats_f = feats_list[0] # 1432 * 256

        # 3. Conditional Transformer
        ref_feats_c = feats_c[:ref_length_c] # 165 * 1024
        src_feats_c = feats_c[ref_length_c:] # 62 * 1024

        ref_feats_c_pooled, _ = torch.max(ref_feats_c, dim=0)
        src_feats_c_pooled, _ = torch.max(src_feats_c, dim=0)

        ref_feats_c, src_feats_c = self.transformer(
            ref_points_c.unsqueeze(0),
            src_points_c.unsqueeze(0),
            ref_feats_c.unsqueeze(0),
            src_feats_c.unsqueeze(0),
            condition=condition,
            context=data_dict['context'],
            # additional arguments
            node0_masks=ref_node_masks, 
            node1_masks=src_node_masks, 
        ) #  1 * 165 * 256；1 * 62 * 256
        ref_feats_c_norm = F.normalize(ref_feats_c.squeeze(0), p=2, dim=1) 
        src_feats_c_norm = F.normalize(src_feats_c.squeeze(0), p=2, dim=1)

        # ref_feats_c_pooled, _ = torch.max(ref_feats_c_norm, dim=0)
        # src_feats_c_pooled, _ = torch.max(src_feats_c_norm, dim=0)

        output_dict['ref_feats_c_pooled'] = ref_feats_c_pooled
        output_dict['src_feats_c_pooled'] = src_feats_c_pooled

        output_dict['ref_feats_c'] = ref_feats_c_norm # 165 * 256
        output_dict['src_feats_c'] = src_feats_c_norm # 62 * 256

        # 5. Head for fine level matching
        ref_feats_f = feats_f[:ref_length_f] # 1023 * 256 KPFCN decoder后最终的结果，用于fine match
        src_feats_f = feats_f[ref_length_f:] # 409 * 256 同上
        output_dict['ref_feats_f'] = ref_feats_f  # 1023 * 256
        output_dict['src_feats_f'] = src_feats_f # 409 * 256

        # 6. Select topk nearest node correspondences
        with torch.no_grad():
            ref_node_corr_indices, src_node_corr_indices, node_corr_scores = self.coarse_matching(
                ref_feats_c_norm, src_feats_c_norm, ref_node_masks, src_node_masks
            ) # 256；256（即可能一对多）；256（小于1的小数）。预测的coarse marching

            output_dict['ref_node_corr_indices'] = ref_node_corr_indices # 256
            output_dict['src_node_corr_indices'] = src_node_corr_indices # 256

            # 7 Random select ground truth node correspondences during training
            if self.training:
                ref_node_corr_indices, src_node_corr_indices, node_corr_scores = self.coarse_target(
                    gt_node_corr_indices, gt_node_corr_overlaps
                ) # 128， 128， 128 。随机sample的ground truth的coarse match

        # visualize(ref_points_c[ref_node_corr_indices].cpu())

        # 7.2 Generate batched node points & feats
        ref_node_corr_knn_indices = ref_node_knn_indices[ref_node_corr_indices]  # (P, K) 128 * 64，即sample出gt coarse match的ref node对应的patch
        src_node_corr_knn_indices = src_node_knn_indices[src_node_corr_indices]  # (P, K) 128 * 64 同上
        ref_node_corr_knn_masks = ref_node_knn_masks[ref_node_corr_indices]  # (P, K) 128 * 64 sample出的ref patch的的mask
        src_node_corr_knn_masks = src_node_knn_masks[src_node_corr_indices]  # (P, K) 128 * 64 sample出的src patch的的mask
        ref_node_corr_knn_points = raw_ref_node_knn_points[ref_node_corr_indices]  # (P, K, 3) 128 * 64 * 3 patch具体点坐标
        src_node_corr_knn_points = raw_src_node_knn_points[src_node_corr_indices]  # (P, K, 3) 128 * 64 * 3 同上

        ref_padded_feats_f = torch.cat([ref_feats_f, torch.zeros_like(ref_feats_f[:1])], dim=0) # 1024 * 256
        src_padded_feats_f = torch.cat([src_feats_f, torch.zeros_like(src_feats_f[:1])], dim=0) # 410 * 256
        ref_node_corr_knn_feats = index_select(ref_padded_feats_f, ref_node_corr_knn_indices, dim=0)  # (P, K, C) 128 * 64 * 256 sample的patch对应学到的feature
        src_node_corr_knn_feats = index_select(src_padded_feats_f, src_node_corr_knn_indices, dim=0)  # (P, K, C) 128 * 64 * 256 同上

        output_dict['ref_node_corr_knn_points'] = ref_node_corr_knn_points #128 * 64 * 3
        output_dict['src_node_corr_knn_points'] = src_node_corr_knn_points #128 * 64 * 3
        output_dict['ref_node_corr_knn_masks'] = ref_node_corr_knn_masks # 128 * 64
        output_dict['src_node_corr_knn_masks'] = src_node_corr_knn_masks # 128 * 64

        # 8. Optimal transport
        matching_scores = torch.einsum('bnd,bmd->bnm', ref_node_corr_knn_feats, src_node_corr_knn_feats)  # (P, K, K) 128 * 64 * 64
        matching_scores = matching_scores / feats_f.shape[1] ** 0.5
        # sinkhorn 求patch pair内的soft correspondence
        matching_scores = self.optimal_transport(matching_scores, ref_node_corr_knn_masks, src_node_corr_knn_masks) # 128 * 65 * 65 此时加了一行一列之后用于求hard correspondence

        output_dict['matching_scores'] = matching_scores

        # 9. Generate final correspondences during testing
        with torch.no_grad():
            if not self.fine_matching.use_dustbin:
                matching_scores = matching_scores[:, :-1, :-1] # 128 * 64 * 64

            # ref_node_corr_knn_points = ref_node_corr_knn_points * scale + tgt_center
            # src_node_corr_knn_points = src_node_corr_knn_points * scale + src_center

            # 以下应该都不是可微的
            ref_corr_points, src_corr_points, corr_scores, estimated_transform = self.fine_matching(
                ref_node_corr_knn_points,
                src_node_corr_knn_points,
                ref_node_corr_knn_masks,
                src_node_corr_knn_masks,
                matching_scores,
                node_corr_scores,
            )

            output_dict['ref_corr_points'] = ref_corr_points # 1639 * 3 fine match的ref 点
            output_dict['src_corr_points'] = src_corr_points # 1639 * 3 fine match的src 点
            output_dict['corr_scores'] = corr_scores # 1639 小于1的soft correspondence
            output_dict['estimated_transform'] = estimated_transform # 4 * 4 

            # visualize_pair(ref_corr_points.cpu(), apply_transform(src_corr_points, transform).cpu())

        return output_dict

def visualize(pcd):
    import mayavi.mlab as mlab
    c_red = (224. / 255., 0 / 255., 125 / 255.)
    c_pink = (224. / 255., 75. / 255., 232. / 255.)
    c_blue = (0. / 255., 0. / 255., 255. / 255.)
    scale_factor = 0.02 # 0.02
    # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
    mlab.points3d(pcd[ :, 0] , pcd[ :, 1], pcd[:,  2], scale_factor=scale_factor , color=c_red)
    mlab.show()

def visualize_pair(src_pcd, tgt_pcd):
    import mayavi.mlab as mlab
    c_red = (224. / 255., 0 / 255., 125 / 255.)
    c_pink = (224. / 255., 75. / 255., 232. / 255.)
    c_blue = (52. / 255., 101. / 255., 164. / 255.)
    c_purple = (173. / 255., 127. / 255., 168. / 255.)
    scale_factor = 1 #0.02
    # mlab.points3d(s_pc[ :, 0]  , s_pc[ :, 1],  s_pc[:,  2],  scale_factor=scale_factor , color=c_blue)
    mlab.points3d(src_pcd[ :, 0] , src_pcd[ :, 1], src_pcd[:,  2], scale_factor=scale_factor+0.01 , color=c_purple)
    mlab.points3d(tgt_pcd[ :, 0] , tgt_pcd[ :, 1], tgt_pcd[:,  2], scale_factor=scale_factor , color=c_blue)
    mlab.show()


def create_model(config):
    model = GeoTransformer(config)
    return model


def main():
    from config import make_cfg

    cfg = make_cfg()
    model = create_model(cfg)
    print(model.state_dict().keys())
    print(model)


if __name__ == '__main__':
    main()
