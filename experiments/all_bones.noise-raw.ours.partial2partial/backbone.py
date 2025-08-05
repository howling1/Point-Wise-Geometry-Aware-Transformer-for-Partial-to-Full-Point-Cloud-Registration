import torch
import torch.nn as nn
from IPython import embed

from geotransformer.modules.kpconv import ConvBlock, ResidualBlock, UnaryBlock, LastUnaryBlock, nearest_upsample, GroupNorm
from geotransformer.modules.PointTransformerV3.model import Point, PointSequential, PTV3_Block, PDNorm
from functools import partial
from geotransformer.modules.geotransformer.geotransformer import LocalTransformer
from geotransformer.modules.utils import xyz2rotinv

from geotransformer.utils.torch import to_cuda


class KPConvFPN(nn.Module):
    def __init__(self, input_dim, output_dim, init_dim, kernel_size, init_radius, init_sigma, group_norm, pd_norm=False, conditions=None):
        super(KPConvFPN, self).__init__()

        self.encoder1_1 = ConvBlock(input_dim, init_dim, kernel_size, init_radius, init_sigma, group_norm)
        self.encoder1_2 = ResidualBlock(init_dim, init_dim * 2, kernel_size, init_radius, init_sigma, group_norm)
        self.transformer1_1 = LocalTransformer(input_dim=init_dim * 2, output_dim=init_dim * 2, hidden_dim=init_dim * 2, num_heads=8, pd_norm=pd_norm, conditions=conditions)

        self.encoder2_1 = ResidualBlock(
            init_dim * 2, init_dim * 2, kernel_size, init_radius, init_sigma, group_norm, strided=True,
        )
        self.encoder2_2 = ResidualBlock(
            init_dim * 2, init_dim * 4, kernel_size, init_radius * 2, init_sigma * 2, group_norm
        )
        self.transformer2_1 = LocalTransformer(input_dim=init_dim * 4, output_dim=init_dim * 4, hidden_dim=init_dim * 4, num_heads=16, pd_norm=pd_norm, conditions=conditions)
        # self.transformer2_2 = LocalTransformer(input_dim=init_dim * 4, output_dim=init_dim * 4, hidden_dim=init_dim * 4, num_heads=16, pd_norm=pd_norm, conditions=conditions)

        self.encoder3_1 = ResidualBlock(
            init_dim * 4, init_dim * 4, kernel_size, init_radius * 2, init_sigma * 2, group_norm, strided=True
        )
        self.encoder3_2 = ResidualBlock(
            init_dim * 4, init_dim * 8, kernel_size, init_radius * 4, init_sigma * 4, group_norm
        )
        self.transformer3_1 = LocalTransformer(input_dim=init_dim * 8, output_dim=init_dim * 8, hidden_dim=init_dim * 8, num_heads=32, pd_norm=pd_norm, conditions=conditions)
        # self.transformer3_2 = LocalTransformer(input_dim=init_dim * 8, output_dim=init_dim * 8, hidden_dim=init_dim * 8, num_heads=32, pd_norm=pd_norm, conditions=conditions)

        self.encoder4_1 = ResidualBlock(
            init_dim * 8, init_dim * 8, kernel_size, init_radius * 4, init_sigma * 4, group_norm, strided=True
        )
        self.encoder4_2 = ResidualBlock(
            init_dim * 8, init_dim * 16, kernel_size, init_radius * 8, init_sigma * 8, group_norm
        )
        self.transformer4_1 = LocalTransformer(input_dim=init_dim * 16, output_dim=init_dim * 16, hidden_dim=init_dim * 16, num_heads=64, pd_norm=pd_norm, conditions=conditions)
        
        # self.norm = nn.LayerNorm(init_dim * 16)
        # self.leaky_relu = nn.LeakyReLU(0.1)

        # self.latent = UnaryBlock(init_dim * 32, init_dim * 16, group_norm, pd_norm=pd_norm, conditions=conditions)
        self.decoder3 = UnaryBlock(init_dim * 24, init_dim * 8, group_norm, pd_norm=pd_norm, conditions=conditions)
        # self.decoder3 = UnaryBlock(init_dim * 40, init_dim * 8, group_norm, pd_norm=pd_norm, conditions=conditions)
        self.decoder2 = LastUnaryBlock(init_dim * 12, output_dim)

    def rotinv_featurize(self, points): 
        # points: N, 3
        size = points.shape[0]
        points_pair = points.unsqueeze(2).repeat(1,size,1)
        global_f, local_f, overral_f = xyz2rotinv(points, points_pair) # [B, N, 5], [B, N, K, 7], [B, N, K, 12]

        return global_f, local_f # [B, N, 5], [B, N, K, 7]

    def forward(self, feats, data_dict):
        feats_list = []

        points_list = data_dict['points']
        neighbors_list = data_dict['neighbors']
        subsampling_list = data_dict['subsampling']
        upsampling_list = data_dict['upsampling']
        masks = data_dict['neighbors_mask']
        radius = data_dict['init_radius']

        feats_s1 = feats
        feats_s1 = self.encoder1_1(feats_s1, points_list[0], points_list[0], neighbors_list[0], data_dict['condition'], data_dict['context'])
        feats_s1 = self.encoder1_2(feats_s1, points_list[0], points_list[0], neighbors_list[0], data_dict['condition'], data_dict['context'])
        feats_s1 = self.transformer1_1(feats_s1, points_list[0], neighbors_list[0], masks[0], radius, data_dict['condition'], data_dict['context'])

        feats_s2 = self.encoder2_1(feats_s1, points_list[1], points_list[0], subsampling_list[0], data_dict['condition'], data_dict['context'])
        feats_s2 = self.encoder2_2(feats_s2, points_list[1], points_list[1], neighbors_list[1], data_dict['condition'], data_dict['context'])
        feats_s2 = self.transformer2_1(feats_s2, points_list[1], neighbors_list[1], masks[1], radius*2, data_dict['condition'], data_dict['context'])
        # feats_s2 = self.transformer2_2(feats_s2, points_list[1], neighbors_list[1], masks[1], data_dict['condition'], data_dict['context'])
        
        feats_s3 = self.encoder3_1(feats_s2, points_list[2], points_list[1], subsampling_list[1], data_dict['condition'], data_dict['context'])
        feats_s3 = self.encoder3_2(feats_s3, points_list[2], points_list[2], neighbors_list[2], data_dict['condition'], data_dict['context'])
        feats_s3 = self.transformer3_1(feats_s3, points_list[2], neighbors_list[2], masks[2], radius*4, data_dict['condition'], data_dict['context'])
        # feats_s3 = self.transformer3_2(feats_s3, points_list[2], neighbors_list[2], masks[2], data_dict['condition'], data_dict['context'])
        
        feats_s4 = self.encoder4_1(feats_s3, points_list[3], points_list[2], subsampling_list[2], data_dict['condition'], data_dict['context'])
        feats_s4 = self.encoder4_2(feats_s4, points_list[3], points_list[3], neighbors_list[3], data_dict['condition'], data_dict['context'])
        feats_s4 = self.transformer4_1(feats_s4, points_list[3], neighbors_list[3], masks[3], radius*8, data_dict['condition'], data_dict['context'])
    
        latent_s4 = feats_s4
        feats_list.append(feats_s4)

        latent_s3 = nearest_upsample(latent_s4, upsampling_list[2])
        latent_s3 = torch.cat([latent_s3, feats_s3], dim=1)
        latent_s3 = self.decoder3(latent_s3, data_dict['condition'], data_dict['context'])
        feats_list.append(latent_s3)

        latent_s2 = nearest_upsample(latent_s3, upsampling_list[1])
        latent_s2 = torch.cat([latent_s2, feats_s2], dim=1)
        latent_s2 = self.decoder2(latent_s2)
        feats_list.append(latent_s2)

        feats_list.reverse()

        return feats_list


