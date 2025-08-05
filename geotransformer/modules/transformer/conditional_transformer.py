import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F

from geotransformer.modules.transformer.lrpe_transformer import LRPETransformerLayer
from geotransformer.modules.transformer.pe_transformer import PETransformerLayer
from geotransformer.modules.transformer.rpe_transformer import RPETransformerLayer
from geotransformer.modules.transformer.vanilla_transformer import TransformerLayer
from geotransformer.modules.registration import WeightedProcrustes
from geotransformer.modules.ops.transformation import apply_transform
from geotransformer.modules.ops import pairwise_distance, index_select
from geotransformer.modules.transformer.positional_embedding import SinusoidalPositionalEmbedding
from geotransformer.modules.geotransformer.superpoint_matching import SuperPointMatching
from geotransformer.modules.geotransformer.superpoint_target import SuperPointTargetGenerator


def _check_block_type(block):
    if block not in ['self', 'cross', "positioning"]:
        raise ValueError('Unsupported block type "{}".'.format(block))


class VanillaConditionalTransformer(nn.Module):
    def __init__(self, blocks, d_model, num_heads, dropout=None, activation_fn='ReLU', return_attention_scores=False):
        super(VanillaConditionalTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            _check_block_type(block)
            layers.append(TransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
        self.layers = nn.ModuleList(layers)
        self.return_attention_scores = return_attention_scores

    def forward(self, feats0, feats1, masks0=None, masks1=None):
        attention_scores = []
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, scores0 = self.layers[i](feats0, feats0, memory_masks=masks0)
                feats1, scores1 = self.layers[i](feats1, feats1, memory_masks=masks1)
            else:
                feats0, scores0 = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, scores1 = self.layers[i](feats1, feats0, memory_masks=masks0)
            if self.return_attention_scores:
                attention_scores.append([scores0, scores1])
        if self.return_attention_scores:
            return feats0, feats1, attention_scores
        else:
            return feats0, feats1


class PEConditionalTransformer(nn.Module):
    def __init__(self, blocks, d_model, num_heads, dropout=None, activation_fn='ReLU', return_attention_scores=False):
        super(PEConditionalTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            _check_block_type(block)
            if block == 'self':
                layers.append(PETransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
            else:
                layers.append(TransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
        self.layers = nn.ModuleList(layers)
        self.return_attention_scores = return_attention_scores

    def forward(self, feats0, feats1, embeddings0, embeddings1, masks0=None, masks1=None):
        attention_scores = []
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, scores0 = self.layers[i](feats0, feats0, embeddings0, embeddings0, memory_masks=masks0)
                feats1, scores1 = self.layers[i](feats1, feats1, embeddings1, embeddings1, memory_masks=masks1)
            else:
                feats0, scores0 = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, scores1 = self.layers[i](feats1, feats0, memory_masks=masks0)
            if self.return_attention_scores:
                attention_scores.append([scores0, scores1])
        if self.return_attention_scores:
            return feats0, feats1, attention_scores
        else:
            return feats0, feats1

class RepositioningEmbedding(nn.Module):
    def __init__(self, hidden_dim, sigma_d=0.2, sigma_a=15, angle_k=3, reduction_a='max'):
        super(RepositioningEmbedding, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)
        self.angle_k = angle_k

        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        self.proj_d = nn.Linear(hidden_dim, hidden_dim)
        self.proj_a = nn.Linear(hidden_dim, hidden_dim)

        self.reduction_a = reduction_a
        if self.reduction_a not in ['max', 'mean']:
            raise ValueError(f'Unsupported reduction mode: {self.reduction_a}.')

    @torch.no_grad()
    def get_embedding_indices(self, points0, points1):
        r"""Compute the indices of pair-wise distance embedding and triplet-wise angular embedding.

        Args:
            points0: torch.Tensor (N, 3), input point cloud
            points1: torch.Tensor (M, 3), input point cloud

        Returns:
            d_indices: torch.FloatTensor (N, M), distance embedding indices
            a_indices: torch.FloatTensor (N, M, k), angular embedding indices
        """
        num_point0 = points0.shape[0]
        num_point1 = points1.shape[0]

        dist_map = torch.sqrt(pairwise_distance(points0, points1))  # (N, M)
        d_indices = dist_map / self.sigma_d # (N, M)

        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=1, largest=False)[1][:, 1:]  # (N, k)
        knn_points = index_select(points1, knn_indices, dim=0) # (N, k, 3)

        ref_vectors = knn_points - points0.unsqueeze(1)  # (N, k, 3)
        anc_vectors = points0.unsqueeze(1) - points1.unsqueeze(0)  # (N, M, 3)
        ref_vectors = ref_vectors.unsqueeze(1).repeat(1, num_point1, 1, 1)  # (N, M, k, 3)
        anc_vectors = anc_vectors.unsqueeze(2).repeat(1, 1, k, 1)  # (N, M, k, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (N, M, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (N, M, k)
        angles = torch.atan2(sin_values, cos_values)  # (N, M, k)
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points0, points1):
        d_indices, a_indices = self.get_embedding_indices(points0, points1)

        d_embeddings = self.embedding(d_indices)
        d_embeddings = self.proj_d(d_embeddings)

        a_embeddings = self.embedding(a_indices)
        a_embeddings = self.proj_a(a_embeddings)
        if self.reduction_a == 'max':
            a_embeddings = a_embeddings.max(dim=2)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=2)

        embeddings = d_embeddings + a_embeddings

        return embeddings # N, M, C


class RPEConditionalTransformer(nn.Module):
    def __init__(
        self,
        blocks,
        d_model,
        num_heads,
        dropout=None,
        activation_fn='ReLU',
        return_attention_scores=False,
        parallel=False,
        pd_norm=False,
        conditions=None
    ):
        super(RPEConditionalTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            _check_block_type(block)
            if block == 'self':
                layers.append(RPETransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions))
            elif block == 'cross':
                layers.append(TransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
            else:
                layers.append(RPETransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions))
        self.layers = nn.ModuleList(layers)
        self.return_attention_scores = return_attention_scores
        self.parallel = parallel

        self.coarse_matching = SuperPointMatching(num_correspondences=256, dual_normalization=True)
        self.procrustes = WeightedProcrustes(return_transform=True)
        self.ropositioning_embedding = RepositioningEmbedding(d_model)

    def get_corr(self, feats0, feats1, mask0, mask1):
        feats0_norm = F.normalize(feats0.squeeze(0), p=2, dim=1) 
        feats1_norm = F.normalize(feats1.squeeze(0), p=2, dim=1)

        with torch.no_grad():
            ref_node_corr_indices, src_node_corr_indices, node_corr_scores = self.coarse_matching(
                feats0_norm, feats1_norm, mask0, mask1
            ) # 256；256（即可能一对多）；256（小于1的小数）。预测的coarse marching

        return ref_node_corr_indices, src_node_corr_indices, node_corr_scores

    def forward(self, feats0, feats1, embeddings0, embeddings1, masks0=None, masks1=None, condition=None, context=None, 
            points0=None, points1=None, node0_masks=None, node1_masks=None,
            global_emb0=None, global_emb1=None
            ):
        
        attention_scores = []

        # TODO compute cross embedding
        point0_corr_indices, point1_corr_indices, corr_scores = self.get_corr(feats0, feats1, node0_masks, node1_masks)
        points0_corr = points0.squeeze(0)[point0_corr_indices].unsqueeze(0)
        points1_corr = points1.squeeze(0)[point1_corr_indices].unsqueeze(0)
        estimated_transform = self.procrustes(points1_corr, points0_corr, corr_scores.unsqueeze(0))
        transformed_points1 = apply_transform(points1, estimated_transform)
        # transformed_points1 = points1
        embeddings0_1 = self.ropositioning_embedding(points0.squeeze(0), transformed_points1.squeeze(0)).unsqueeze(0) # B, N, M, C
        embeddings1_0 = self.ropositioning_embedding(transformed_points1.squeeze(0), points0.squeeze(0)).unsqueeze(0)

        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, scores0 = self.layers[i](feats0, feats0, embeddings0, memory_masks=masks0, condition=condition, context=context, global_emb_q=global_emb0, global_emb_k=global_emb0)
                feats1, scores1 = self.layers[i](feats1, feats1, embeddings1, memory_masks=masks1, condition=condition, context=context, global_emb_q=global_emb1, global_emb_k=global_emb1)
            elif block == 'cross':
                if self.parallel:
                    new_feats0, scores0 = self.layers[i](feats0, feats1, memory_masks=masks1, condition=condition, context=context)
                    new_feats1, scores1 = self.layers[i](feats1, feats0, memory_masks=masks0, condition=condition, context=context)
                    feats0 = new_feats0
                    feats1 = new_feats1
                else:
                    feats0, scores0 = self.layers[i](feats0, feats1, memory_masks=masks1, condition=condition, context=context)
                    feats1, scores1 = self.layers[i](feats1, feats0, memory_masks=masks0, condition=condition, context=context)
            else:
                if self.parallel:
                    new_feats0, scores0 = self.layers[i](feats0, feats1, embeddings0_1, memory_masks=masks1, condition=condition, context=context, global_emb_q=global_emb0, global_emb_k=global_emb1)
                    new_feats1, scores1 = self.layers[i](feats1, feats0, embeddings1_0, memory_masks=masks0, condition=condition, context=context, global_emb_q=global_emb1, global_emb_k=global_emb0)
                    feats0 = new_feats0
                    feats1 = new_feats1
                else:
                    feats0, scores0 = self.layers[i](feats0, feats1, embeddings0_1, memory_masks=masks1, condition=condition, context=context, global_emb_q=global_emb0, global_emb_k=global_emb1)
                    feats1, scores1 = self.layers[i](feats1, feats0, embeddings1_0, memory_masks=masks0, condition=condition, context=context, global_emb_q=global_emb1, global_emb_k=global_emb0)


            if self.return_attention_scores:
                attention_scores.append([scores0, scores1])
        if self.return_attention_scores:
            return feats0, feats1, attention_scores
        else:
            return feats0, feats1


class LRPEConditionalTransformer(nn.Module):
    def __init__(
        self,
        blocks,
        d_model,
        num_heads,
        num_embeddings,
        dropout=None,
        activation_fn='ReLU',
        return_attention_scores=False,
    ):
        super(LRPEConditionalTransformer, self).__init__()
        self.blocks = blocks
        layers = []
        for block in self.blocks:
            _check_block_type(block)
            if block == 'self':
                layers.append(
                    LRPETransformerLayer(
                        d_model, num_heads, num_embeddings, dropout=dropout, activation_fn=activation_fn
                    )
                )
            else:
                layers.append(TransformerLayer(d_model, num_heads, dropout=dropout, activation_fn=activation_fn))
        self.layers = nn.ModuleList(layers)
        self.return_attention_scores = return_attention_scores

    def forward(self, feats0, feats1, emb_indices0, emb_indices1, masks0=None, masks1=None):
        attention_scores = []
        for i, block in enumerate(self.blocks):
            if block == 'self':
                feats0, scores0 = self.layers[i](feats0, feats0, emb_indices0, memory_masks=masks0)
                feats1, scores1 = self.layers[i](feats1, feats1, emb_indices1, memory_masks=masks1)
            else:
                feats0, scores0 = self.layers[i](feats0, feats1, memory_masks=masks1)
                feats1, scores1 = self.layers[i](feats1, feats0, memory_masks=masks0)
            if self.return_attention_scores:
                attention_scores.append([scores0, scores1])
        if self.return_attention_scores:
            return feats0, feats1, attention_scores
        else:
            return feats0, feats1
