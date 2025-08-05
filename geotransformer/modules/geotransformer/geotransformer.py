from statistics import mode
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from geotransformer.modules.PointTransformerV3.model import GroupNorm

from geotransformer.modules.ops import pairwise_distance, index_select
from geotransformer.modules.transformer import SinusoidalPositionalEmbedding, RPEConditionalTransformer
from geotransformer.modules.utils import xyz2rotinv, calc_ppf_gpu
from geotransformer.modules.transformer.rpe_transformer import LocalRPEAttentionLayer

class RotInvEmbedding(nn.Module):
    def __init__(self, feats_dim, hidden_dim, mode='local'):
        super(RotInvEmbedding, self).__init__()
        if mode == 'local':
            # self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
            self.proj = nn.Linear(feats_dim, hidden_dim)
        elif mode == 'global':
            self.embedding = SinusoidalPositionalEmbedding(hidden_dim // feats_dim)
            self.proj = nn.Linear(hidden_dim, hidden_dim)
        else:
            raise 'mode should be in [local, global]'
        self.mode = mode

    def forward(self, feats):
        if self.mode == 'local':
            embeddings = self.proj(feats)
        elif self.mode == 'global':
            embedding_list = []
            for i in range(feats.shape[-1]):
                embedding_list.append(self.embedding(feats[..., i]))

            embeddings = torch.cat(embedding_list, dim=-1)
            # print(torch.isnan(embeddings).any())
            embeddings = self.proj(embeddings)
            embeddings = F.normalize(embeddings, dim=-1, p=2)

        else:
            raise 'mode should be in [local, global]'

        return embeddings

class GeometricStructureEmbedding(nn.Module):
    def __init__(self, hidden_dim, sigma_d, sigma_a, angle_k, mode='global', reduction_a='max'):
        super(GeometricStructureEmbedding, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)
        self.angle_k = angle_k
        self.mode = mode # global or local

        self.embedding = SinusoidalPositionalEmbedding(hidden_dim)
        if mode == 'local':
            self.proj_d = nn.Linear(1, hidden_dim)
            self.proj_a = nn.Linear(1, hidden_dim)
        else:
            self.proj_d = nn.Linear(hidden_dim, hidden_dim)
            self.proj_a = nn.Linear(hidden_dim, hidden_dim)

        self.reduction_a = reduction_a
        if self.reduction_a not in ['max', 'mean']:
            raise ValueError(f'Unsupported reduction mode: {self.reduction_a}.')

    @torch.no_grad()
    def get_embedding_indices(self, points):
        r"""Compute the indices of pair-wise distance embedding and triplet-wise angular embedding.

        Args:
            points: torch.Tensor (B, N, 3), input point cloud

        Returns:
            d_indices: torch.FloatTensor (B, N, N), distance embedding indices
            a_indices: torch.FloatTensor (B, N, N, k), angular embedding indices
        """
        batch_size, num_point, _ = points.shape

        dist_map = torch.sqrt(pairwise_distance(points, points))  # (B, N, N)
        d_indices = dist_map / self.sigma_d

        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)  # (B, N, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_point, num_point, k, 3)  # (B, N, N, k, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, N, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, N, k)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, N, k)
        a_indices = angles * self.factor_a

        return d_indices, a_indices


    @torch.no_grad()
    def get_embedding_indices_local(self, points, neighbor_ids):
        r"""Compute the indices of pair-wise distance embedding and triplet-wise angular embedding.

        Args:
            points: torch.Tensor (B, N, 3), input point cloud

        Returns:
            d_indices: torch.FloatTensor (B, N, N), distance embedding indices
            a_indices: torch.FloatTensor (B, N, N, k), angular embedding indices
        """
        batch_size, num_point, _ = points.shape

        points_padded = torch.cat([points.squeeze(), torch.zeros_like(points.squeeze()[:1, :])], 0) # pad with origin
        neighbors_xyz = index_select(points_padded, neighbor_ids.squeeze(), dim=0).unsqueeze(0)

        neighbor_num = neighbors_xyz.shape[2]

        points_repeat = points.unsqueeze(2).repeat(1, 1, neighbor_num, 1)
       
        dist_map = torch.sqrt(torch.sum((points_repeat - neighbors_xyz) ** 2, dim=-1))  # (B, N, M)
        d_indices = dist_map / self.sigma_d

        k = self.angle_k
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_point, k, 3)  # (B, N, k, 3)
        # expanded_points = points.unsqueeze(1).expand(batch_size, num_point, num_point, 3)  # (B, N, N, 3)
        knn_points = torch.gather(neighbors_xyz, dim=2, index=knn_indices)  # (B, N, k, 3)
        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)
        anc_vectors = points.unsqueeze(2) - neighbors_xyz  # (B, N, M, 3)
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_point, neighbor_num, k, 3)  # (B, N, M, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_point, neighbor_num, k, 3)  # (B, N, M, k, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, M, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)  # (B, N, M, k)
        angles = torch.atan2(sin_values, cos_values)  # (B, N, M, k)
        a_indices = angles * self.factor_a

        return d_indices, a_indices

    def forward(self, points, neighbor_ids=None):
        if self.mode == 'local':
            d_indices, a_indices = self.get_embedding_indices_local(points, neighbor_ids)

            d_embeddings = self.proj_d(d_indices.unsqueeze(-1))
            a_embeddings = self.proj_a(a_indices.unsqueeze(-1))
        elif self.mode == 'global':
            d_indices, a_indices = self.get_embedding_indices(points)

            d_embeddings = self.embedding(d_indices)
            a_embeddings = self.embedding(a_indices)

            d_embeddings = self.proj_d(d_embeddings)
            a_embeddings = self.proj_a(a_embeddings)

        if self.reduction_a == 'max':
            a_embeddings = a_embeddings.max(dim=3)[0]
        else:
            a_embeddings = a_embeddings.mean(dim=3)

        embeddings = d_embeddings + a_embeddings

        return embeddings

class GeometricTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        blocks,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn='ReLU',
        reduction_a='max',
        pd_norm=False,
        conditions=None
    ):
        r"""Geometric Transformer (GeoTransformer).

        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            sigma_d: temperature of distance
            sigma_a: temperature of angles
            angle_k: number of nearest neighbors for angular embedding
            activation_fn: activation function
            reduction_a: reduction mode of angular embedding ['max', 'mean']
        """
        super(GeometricTransformer, self).__init__()

        self.embedding = GeometricStructureEmbedding(hidden_dim, sigma_d, sigma_a, angle_k, reduction_a=reduction_a)
        # self.rotinv_embedding_local = RotInvEmbedding(feats_dim=7, hidden_dim=hidden_dim, mode='global')
        # self.rotinv_embedding_global = RotInvEmbedding(feats_dim=5, hidden_dim=hidden_dim, mode='global')

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = RPEConditionalTransformer(
            blocks, hidden_dim, num_heads, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions
        )
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def ppf_featurize(self, points, normals):
        # normals, points: N, 3
        size = points.shape[0]
        ids = torch.arange(0, size, 1)
        ids = ids.unsqueeze(0).repeat(size, 1).to(points.device)
        patches = index_select(points, ids, dim=0)  # n, n, 3
        patch_normals = index_select(normals, ids, dim=0)    # n, n, 3

        ppf = calc_ppf_gpu(points, normals, patches, patch_normals) # n, n, 4

        return ppf.unsqueeze(0) # 1, n, n, 4

    def rotinv_featurize(self, points): # TODO change to faster
        # points: B, N, 3
        size = points.shape[1]
        points_pair = points.unsqueeze(1).repeat(1,size,1,1)
        local_f = xyz2rotinv(points, points_pair) # [B, N, 5], [B, N, K, 7], [B, N, K, 12]

        return local_f # [B, N, K, 7]

    def forward(
        self,
        ref_points,
        src_points,
        ref_feats,
        src_feats,
        src_normals=None,
        ref_normals=None,
        ref_masks=None,
        src_masks=None,
        condition=None,
        context=None,
        node0_masks=None, node1_masks=None
    ):
        r"""Geometric Transformer

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, C)
            src_feats: torch.Tensor (B, M, C)
        """

        # # center pcd
        # src_mean = torch.mean(src_points, dim=1, keepdim=True)
        # src_points = src_points.clone() - src_mean 

        # ref_mean = torch.mean(ref_points, dim=1, keepdim=True)
        # ref_points = ref_points.clone() - ref_mean 

        # ppf pe
        # ref_ppf = self.ppf_featurize(ref_points.squeeze(), ref_normals) # B, N, N, 4
        # src_ppf = self.ppf_featurize(src_points.squeeze(), src_normals)
        # ref_embeddings = self.rotinv_embedding(ref_ppf)
        # src_embeddings = self.rotinv_embedding(src_ppf)

        # geotrans pe
        ref_embeddings = self.embedding(ref_points)
        src_embeddings = self.embedding(src_points)

        # # rotinv pe 
        # ref_local = self.rotinv_featurize(ref_points)
        # src_local = self.rotinv_featurize(src_points)
        # # ref_embeddings_global = self.rotinv_embedding_global(ref_global)
        # ref_embeddings_local = self.rotinv_embedding_local(ref_local)
        # # src_embeddings_global = self.rotinv_embedding_global(src_global)
        # src_embeddings_local = self.rotinv_embedding_local(src_local)
        # src_embeddings = src_embeddings_local
        # ref_embeddings = ref_embeddings_local

        ref_feats = self.in_proj(ref_feats)
        src_feats = self.in_proj(src_feats)

        ref_feats, src_feats = self.transformer(
            ref_feats,
            src_feats,
            embeddings0=ref_embeddings,
            embeddings1=src_embeddings,
            masks0=ref_masks,
            masks1=src_masks,
            condition=condition,
            context=context,
            # additional arguments
            points0=ref_points,
            points1=src_points,
            node0_masks=node0_masks, 
            node1_masks=node1_masks, 
            # global_emb0=ref_embeddings_global,
            # global_emb1=src_embeddings_global
        )

        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        return ref_feats, src_feats

class PPFTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        blocks,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn='ReLU',
        reduction_a='max',
        pd_norm=False,
        conditions=None
    ):
        r"""Geometric Transformer (GeoTransformer).

        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            sigma_d: temperature of distance
            sigma_a: temperature of angles
            angle_k: number of nearest neighbors for angular embedding
            activation_fn: activation function
            reduction_a: reduction mode of angular embedding ['max', 'mean']
        """
        super(PPFTransformer, self).__init__()

        self.rotinv_embedding = RotInvEmbedding(feats_dim=4, hidden_dim=hidden_dim, mode='global')

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = RPEConditionalTransformer(
            blocks, hidden_dim, num_heads, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions
        )
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def ppf_featurize(self, points, normals):
        # normals, points: N, 3
        size = points.shape[0]
        ids = torch.arange(0, size, 1)
        ids = ids.unsqueeze(0).repeat(size, 1).to(points.device)
        patches = index_select(points, ids, dim=0)  # n, n, 3
        patch_normals = index_select(normals, ids, dim=0)    # n, n, 3

        ppf = calc_ppf_gpu(points, normals, patches, patch_normals) # n, n, 4

        return ppf.unsqueeze(0) # 1, n, n, 4

    def forward(
        self,
        ref_points,
        src_points,
        ref_feats,
        src_feats,
        src_normals=None,
        ref_normals=None,
        ref_masks=None,
        src_masks=None,
        condition=None,
        context=None,
        node0_masks=None, node1_masks=None
    ):
        r"""Geometric Transformer

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, C)
            src_feats: torch.Tensor (B, M, C)
        """
        # ppf pe
        ref_ppf = self.ppf_featurize(ref_points.squeeze(), ref_normals.squeeze()) # B, N, N, 4
        src_ppf = self.ppf_featurize(src_points.squeeze(), src_normals.squeeze())
        ref_embeddings = self.rotinv_embedding(ref_ppf)
        src_embeddings = self.rotinv_embedding(src_ppf)

        ref_feats = self.in_proj(ref_feats)
        src_feats = self.in_proj(src_feats)

        ref_feats, src_feats = self.transformer(
            ref_feats,
            src_feats,
            embeddings0=ref_embeddings,
            embeddings1=src_embeddings,
            masks0=ref_masks,
            masks1=src_masks,
            condition=condition,
            context=context,
            # additional arguments
            points0=ref_points,
            points1=src_points,
            node0_masks=node0_masks, 
            node1_masks=node1_masks, 
            # global_emb0=ref_embeddings_global,
            # global_emb1=src_embeddings_global
        )

        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        return ref_feats, src_feats

class MultiScaleGeometricTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        blocks,
        sigma_d,
        sigma_a,
        angle_k,
        dropout=None,
        activation_fn='ReLU',
        reduction_a='max',
        pd_norm=False,
        conditions=None
    ):
        r"""Geometric Transformer (GeoTransformer).

        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            sigma_d: temperature of distance
            sigma_a: temperature of angles
            angle_k: number of nearest neighbors for angular embedding
            activation_fn: activation function
            reduction_a: reduction mode of angular embedding ['max', 'mean']
        """
        super(MultiScaleGeometricTransformer, self).__init__()

        self.rotinv_embedding_local = RotInvEmbedding(feats_dim=7, hidden_dim=hidden_dim, mode='global')
        # self.rotinv_embedding_global = RotInvEmbedding(feats_dim=5, hidden_dim=hidden_dim, mode='global')

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = RPEConditionalTransformer(
            blocks, hidden_dim, num_heads, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions
        )
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def ppf_featurize(self, points, normals):
        # normals, points: N, 3
        size = points.shape[0]
        ids = torch.arange(0, size, 1)
        ids = ids.unsqueeze(0).repeat(size, 1).to(points.device)
        patches = index_select(points, ids, dim=0)  # n, n, 3
        patch_normals = index_select(normals, ids, dim=0)    # n, n, 3

        ppf = calc_ppf_gpu(points, normals, patches, patch_normals) # n, n, 4

        return ppf.unsqueeze(0) # 1, n, n, 4

    def rotinv_featurize(self, points): # TODO change to faster
        # points: B, N, 3
        size = points.shape[1]
        points_pair = points.unsqueeze(1).repeat(1,size,1,1)
        local_f = xyz2rotinv(points, points_pair) # [B, N, 5], [B, N, K, 7], [B, N, K, 12]

        return local_f # [B, N, K, 7]

    def forward(
        self,
        ref_points,
        src_points,
        ref_feats,
        src_feats,
        src_normals=None,
        ref_normals=None,
        ref_masks=None,
        src_masks=None,
        condition=None,
        context=None,
        node0_masks=None, node1_masks=None
    ):
        r"""Geometric Transformer

        Args:
            ref_points (Tensor): (B, N, 3)
            src_points (Tensor): (B, M, 3)
            ref_feats (Tensor): (B, N, C)
            src_feats (Tensor): (B, M, C)
            ref_masks (Optional[BoolTensor]): (B, N)
            src_masks (Optional[BoolTensor]): (B, M)

        Returns:
            ref_feats: torch.Tensor (B, N, C)
            src_feats: torch.Tensor (B, M, C)
        """

        # # center pcd
        # src_mean = torch.mean(src_points, dim=1, keepdim=True)
        # src_points = src_points.clone() - src_mean 

        # ref_mean = torch.mean(ref_points, dim=1, keepdim=True)
        # ref_points = ref_points.clone() - ref_mean 

        # ppf pe
        # ref_ppf = self.ppf_featurize(ref_points.squeeze(), ref_normals) # B, N, N, 4
        # src_ppf = self.ppf_featurize(src_points.squeeze(), src_normals)
        # ref_embeddings = self.rotinv_embedding(ref_ppf)
        # src_embeddings = self.rotinv_embedding(src_ppf)


        # rotinv pe 
        ref_local = self.rotinv_featurize(ref_points)
        src_local = self.rotinv_featurize(src_points)
        # ref_embeddings_global = self.rotinv_embedding_global(ref_global)
        ref_embeddings_local = self.rotinv_embedding_local(ref_local)
        # src_embeddings_global = self.rotinv_embedding_global(src_global)
        src_embeddings_local = self.rotinv_embedding_local(src_local)
        src_embeddings = src_embeddings_local
        ref_embeddings = ref_embeddings_local

        ref_feats = self.in_proj(ref_feats)
        src_feats = self.in_proj(src_feats)

        ref_feats, src_feats = self.transformer(
            ref_feats,
            src_feats,
            embeddings0=ref_embeddings,
            embeddings1=src_embeddings,
            masks0=ref_masks,
            masks1=src_masks,
            condition=condition,
            context=context,
            # additional arguments
            points0=ref_points,
            points1=src_points,
            node0_masks=node0_masks, 
            node1_masks=node1_masks, 
            # global_emb0=ref_embeddings_global,
            # global_emb1=src_embeddings_global
        )

        ref_feats = self.out_proj(ref_feats)
        src_feats = self.out_proj(src_feats)

        return ref_feats, src_feats
        

class LocalTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        dropout=None,
        pd_norm=False, 
        conditions=None,
        sigma_d=0.2, 
        sigma_a=15
    ):
        r"""Geometric Transformer (GeoTransformer).
        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            activation_fn: activation function
        """
        super(LocalTransformer, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)

        # self.embedding = GeometricStructureEmbedding(hidden_dim, sigma_d=0.2, sigma_a=15, angle_k=3, reduction_a='max')
        # self.rotinv_embedding = RotInvEmbedding(feats_dim=7, hidden_dim=hidden_dim, sigma_d=0.2, sigma_a=15, mode='local')
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = LocalRPEAttentionLayer(d_model=hidden_dim, num_heads=num_heads, dropout=dropout, pd_norm=pd_norm, conditions=conditions)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

        self.local_embedding = nn.Linear(7, hidden_dim)
        # self.global_embedding = nn.Linear(5, hidden_dim)

    def rotinv_featurize(self, points, neighbor_idx, masks=None, radius=None): # TODO change to faster
        
        points_padded = torch.cat([points, torch.zeros_like(points[:1, :])], 0) # pad with origin
        neighbors_xyz = index_select(points_padded, neighbor_idx, dim=0)
        if masks is not None:
            masks = masks.unsqueeze(0)

        local_f = xyz2rotinv(points.unsqueeze(0), neighbors_xyz.unsqueeze(0), mask=masks, radius=radius) 

        return local_f.squeeze()

    def forward(
        self,
        feats,
        points,
        neighbor_idx,
        masks=None,
        radius=None,
        condition=None,
        context=None,
        masked_training=False,
    ):
        r"""Geometric Transformer
        Args:
            feats (Tensor): (N, in_dim)
            points (Tensor): (N, in_dim)
            neighbor_idx: (N, K) or (M, K)
            masks (Tensor): (N, K) or (M, K)
            node_idx: (M,)
        Returns:
            new_feats: torch.Tensor (N, C2)
        """

        if masked_training and self.training:
            prob = torch.rand_like(masks.float())
            masks = masks * (prob > 0.3).float()
            masks[:,0] = 1
            masks = masks.int()
            
        local_feats = self.rotinv_featurize(points, neighbor_idx, masks, radius) # N, 5; N, K, 7

        # TODO Normalize? Global way
        # global_pos_embedding = self.global_embedding(global_feats) #[N, hidden]
        local_pos_embeddings = self.local_embedding(local_feats) #[N, K, hidden_dims]
        # global_pos_embedding = F.normalize(global_pos_embedding, dim=0, p=2)
        local_pos_embeddings = F.normalize(local_pos_embeddings, dim=1, p=2)

        feats = self.in_proj(feats) #[N, in_dim] -> [N, hidden_dim]
        new_feats, _ = self.transformer(
            feats,
            local_pos_embeddings,
            neighbor_idx,
            # global_embedding = global_pos_embedding,
            memory_masks=~masks.bool(),
            condition=condition,
            context=context
        )
        
        new_feats = self.out_proj(new_feats)

        return new_feats

class LocalPPFTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        dropout=None,
        pd_norm=False, 
        conditions=None,
        sigma_d=0.2, 
        sigma_a=15
    ):
        r"""Geometric Transformer (GeoTransformer).
        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            activation_fn: activation function
        """
        super(LocalPPFTransformer, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = LocalRPEAttentionLayer(d_model=hidden_dim, num_heads=num_heads, dropout=dropout, pd_norm=pd_norm, conditions=conditions)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

        self.local_embedding = nn.Linear(4, hidden_dim)


    def ppf_featurize(self, points, normals, neighbor_idx):
        # normals, points: N, 3
        size = points.shape[0]

        points_padded = torch.concat([points, torch.zeros_like(points[:1, :])], dim=0)
        patch_normals_padded = torch.concat([normals, torch.zeros_like(normals[:1, :])], dim=0)
        patches = index_select(points_padded, neighbor_idx, dim=0)  # n, n, 3
        patch_normals = index_select(patch_normals_padded, neighbor_idx, dim=0)    # n, n, 3

        ppf = calc_ppf_gpu(points, normals, patches, patch_normals) # n, n, 4

        return ppf # n, n, 4


    def forward(
        self,
        feats,
        points,
        neighbor_idx,
        normals,
        masks=None,
        radius=None,
        condition=None,
        context=None,
        masked_training=False,
    ):
        r"""Geometric Transformer
        Args:
            feats (Tensor): (N, in_dim)
            points (Tensor): (N, in_dim)
            neighbor_idx: (N, K) or (M, K)
            masks (Tensor): (N, K) or (M, K)
            node_idx: (M,)
        Returns:
            new_feats: torch.Tensor (N, C2)
        """

        if masked_training and self.training:
            prob = torch.rand_like(masks.float())
            masks = masks * (prob > 0.3).float()
            masks[:,0] = 1
            masks = masks.int()
            
        local_feats = self.ppf_featurize(points, normals, neighbor_idx)


        local_pos_embeddings = self.local_embedding(local_feats) #[N, K, hidden_dims]
        local_pos_embeddings = F.normalize(local_pos_embeddings, dim=1, p=2)

        feats = self.in_proj(feats) #[N, in_dim] -> [N, hidden_dim]
        new_feats, _ = self.transformer(
            feats,
            local_pos_embeddings,
            neighbor_idx,
            # global_embedding = global_pos_embedding,
            memory_masks=~masks.bool(),
            condition=condition,
            context=context
        )
        
        new_feats = self.out_proj(new_feats)

        return new_feats

class LocalGeometricTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_heads,
        dropout=None,
        pd_norm=False, 
        conditions=None,
        sigma_d=0.2, 
        sigma_a=15
    ):
        r"""Geometric Transformer (GeoTransformer).
        Args:
            input_dim: input feature dimension
            output_dim: output feature dimension
            hidden_dim: hidden feature dimension
            num_heads: number of head in transformer
            blocks: list of 'self' or 'cross'
            activation_fn: activation function
        """
        super(LocalGeometricTransformer, self).__init__()
        self.sigma_d = sigma_d
        self.sigma_a = sigma_a
        self.factor_a = 180.0 / (self.sigma_a * np.pi)

        self.embedding = GeometricStructureEmbedding(hidden_dim, sigma_d=0.2, sigma_a=15, angle_k=3, reduction_a='max', mode='local')
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = LocalRPEAttentionLayer(d_model=hidden_dim, num_heads=num_heads, dropout=dropout, pd_norm=pd_norm, conditions=conditions)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        feats,
        points,
        neighbor_idx,
        masks=None,
        radius=None,
        condition=None,
        context=None,
        masked_training=False,
        points_len=False
    ):
        r"""Geometric Transformer
        Args:
            feats (Tensor): (N, in_dim)
            points (Tensor): (N, in_dim)
            neighbor_idx: (N, K) or (M, K)
            masks (Tensor): (N, K) or (M, K)
            node_idx: (M,)
        Returns:
            new_feats: torch.Tensor (N, C2)
        """

        if masked_training and self.training:
            prob = torch.rand_like(masks.float())
            masks = masks * (prob > 0.3).float()
            masks[:,0] = 1
            masks = masks.int()

        embeddings = self.embedding(points.unsqueeze(0), neighbor_idx.unsqueeze(0)).squeeze()

        feats = self.in_proj(feats) #[N, in_dim] -> [N, hidden_dim]
        new_feats, _ = self.transformer(
            feats,
            embeddings,
            neighbor_idx,
            # global_embedding = global_pos_embedding,
            memory_masks=~masks.bool(),
            condition=condition,
            context=context
        )
        
        new_feats = self.out_proj(new_feats)

        return new_feats

