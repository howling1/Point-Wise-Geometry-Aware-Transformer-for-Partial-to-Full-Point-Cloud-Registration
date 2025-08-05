import copy
import torch
from torch import nn
import torch.nn.functional as F
import math
import numpy as np
from scipy.spatial.transform import Rotation



class RepositioningTransformer(nn.Module):

    def __init__(self):
        super(RepositioningTransformer, self).__init__()

        self.d_model = 144
        self.nhead = 4
        self.layer_types = ['self', 'cross', 'self', 'cross', 'self', 'positioning']
        self.positioning_type = 'procrustes'
        self.pe_type ='rotary'

        self.entangled= False

        self.positional_encoding =VolumetricPositionEncoding()

        encoder_layer = GeometryAttentionLayer()

        self.in_proj = nn.Linear(1024,144)
        self.out_proj = nn.Linear(144, 256)

        self.layers = nn.ModuleList()

        for l_type in self.layer_types:

            if l_type in ['self','cross']:

                self.layers.append( copy.deepcopy(encoder_layer))

            elif l_type == "positioning":

                if self.positioning_type == 'procrustes':
                    positioning_layer = nn.ModuleList()
                    positioning_layer.append( Matching())
                    positioning_layer.append( SoftProcrustesLayer() )
                    self.layers.append(positioning_layer)

                elif self.positioning_type in ['oracle', 'randSO3']:
                    self.layers.append( None)

                else :
                    raise KeyError(self.positioning_type + " undefined positional encoding type")


            else:
                raise KeyError()

        self._reset_parameters()

    def rand_rot_pcd (self, pcd, mask):
        '''
        @param pcd: B, N, 3
        @param mask: B, N
        @return:
        '''

        pcd[~mask]=0.
        N = mask.shape[1]
        n_points = mask.sum(dim=1, keepdim=True).view(-1,1,1)
        bs = pcd.shape[0]

        euler_ab = np.random.rand(bs, 3) * np.pi * 2   # anglez, angley, anglex
        rand_rot =  torch.from_numpy( Rotation.from_euler('zyx', euler_ab).as_matrix() ).to(pcd)
        pcd_u = pcd.mean(dim=1, keepdim=True) * N / n_points
        pcd_centered = pcd - pcd_u
        pcd_rand_rot =  torch.matmul( rand_rot, pcd_centered.transpose(1,2) ).transpose(1,2) + pcd_u
        return pcd_rand_rot

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)



    def forward(self, src_feat, tgt_feat, s_pcd, t_pcd, src_mask, tgt_mask, data, T = None, timers = None):

        self.timers = timers

       #  assert self.d_model == src_feat.size(2), "the feature number of src and transformer must be equal"

        if T is not None:
            R, t = T
            src_pcd_wrapped = (torch.matmul(R, s_pcd.transpose(1, 2)) + t).transpose(1, 2)
            tgt_pcd_wrapped = t_pcd
        else:
            src_pcd_wrapped = s_pcd
            tgt_pcd_wrapped = t_pcd

        src_pe = self.positional_encoding( src_pcd_wrapped)
        tgt_pe = self.positional_encoding( tgt_pcd_wrapped)

        src_feat = self.in_proj(src_feat)
        tgt_feat = self.in_proj(tgt_feat)

        if not self.entangled:

            position_layer = 0

            for layer, name in zip(self.layers, self.layer_types) :

                if name == 'self':
                    if self.timers: self.timers.tic('self atten')
                    src_feat = layer(src_feat, src_feat, src_pe, src_pe, src_mask, src_mask,)
                    tgt_feat = layer(tgt_feat, tgt_feat, tgt_pe, tgt_pe, tgt_mask, tgt_mask)
                    if self.timers: self.timers.toc('self atten')

                elif name == 'cross':
                    if self.timers: self.timers.tic('cross atten')
                    src_feat = layer(src_feat, tgt_feat, src_pe, tgt_pe, src_mask, tgt_mask)
                    tgt_feat = layer(tgt_feat, src_feat, tgt_pe, src_pe, tgt_mask, src_mask)
                    if self.timers: self.timers.toc('cross atten')

                elif name =='positioning':

                    if self.positioning_type == 'procrustes':

                        conf_matrix, match_pred = layer[0](src_feat, tgt_feat, src_pe, tgt_pe, src_mask, tgt_mask, data, pe_type=self.pe_type)

                        position_layer += 1

                        if self.timers: self.timers.tic('procrustes_layer')
                        R, t, R_forwd, t_forwd, condition, solution_mask = layer[1] (conf_matrix, s_pcd, t_pcd,  src_mask, tgt_mask)
                        if self.timers: self.timers.toc('procrustes_layer')

                        # TODO 好像R和pcd的顺序有误
                        src_pcd_wrapped = (torch.matmul(R_forwd, s_pcd.transpose(1, 2)) + t_forwd).transpose(1, 2)
                        # src_pcd_wrapped = torch.matmul(s_pcd, R_forwd.T) + R_forwd
                        tgt_pcd_wrapped = t_pcd
                        src_pe = self.positional_encoding(src_pcd_wrapped)
                        tgt_pe = self.positional_encoding(tgt_pcd_wrapped)


                    elif self.positioning_type == 'randSO3':
                        src_pcd_wrapped = self.rand_rot_pcd( s_pcd, src_mask)
                        tgt_pcd_wrapped = t_pcd
                        src_pe = self.positional_encoding(src_pcd_wrapped)
                        tgt_pe = self.positional_encoding(tgt_pcd_wrapped)

                    else:
                        raise KeyError(self.positioning_type + " undefined positional encoding type")

                else :
                    raise KeyError

            src_feat = self.out_proj(src_feat)
            tgt_feat = self.out_proj(tgt_feat)

            return src_feat, tgt_feat, src_pe, tgt_pe

        else : # pos. fea. entangeled

            position_layer = 0

            src_feat = VolumetricPositionEncoding.embed_pos(self.pe_type, src_feat, src_pe)
            tgt_feat = VolumetricPositionEncoding.embed_pos(self.pe_type, tgt_feat, tgt_pe)

            for layer, name in zip(self.layers, self.layer_types):
                if name == 'self':
                    if self.timers: self.timers.tic('self atten')
                    src_feat = layer(src_feat, src_feat, None, None, src_mask, src_mask, )
                    tgt_feat = layer(tgt_feat, tgt_feat, None, None, tgt_mask, tgt_mask)
                    if self.timers: self.timers.toc('self atten')
                elif name == 'cross':
                    if self.timers: self.timers.tic('cross atten')
                    src_feat = layer(src_feat, tgt_feat, None, None, src_mask, tgt_mask)
                    tgt_feat = layer(tgt_feat, src_feat, None, None, tgt_mask, src_mask)
                    if self.timers: self.timers.toc('cross atten')
                elif name == 'positioning':
                    pass

            return src_feat, tgt_feat, src_pe, tgt_pe



class SoftProcrustesLayer(nn.Module):
    def __init__(self):
        super(SoftProcrustesLayer, self).__init__()

        self.sample_rate = 1.0
        self.max_condition_num= 30

    @staticmethod
    def batch_weighted_procrustes( X, Y, w, eps=0.0001):
        '''
        @param X: source frame [B, N,3]
        @param Y: target frame [B, N,3]
        @param w: weights [B, N,1]
        @param eps:
        @return:
        '''
        # https://ieeexplore.ieee.org/document/88573

        bsize = X.shape[0]
        device = X.device
        W1 = torch.abs(w).sum(dim=1, keepdim=True)
        w_norm = w / (W1 + eps)
        mean_X = (w_norm * X).sum(dim=1, keepdim=True)
        mean_Y = (w_norm * Y).sum(dim=1, keepdim=True)
        Sxy = torch.matmul( (Y - mean_Y).transpose(1,2), w_norm * (X - mean_X) )
        Sxy = Sxy.cpu().double()
        U, D, V = Sxy.svd() # small SVD runs faster on cpu
        condition = D.max(dim=1)[0] / D.min(dim=1)[0]
        S = torch.eye(3)[None].repeat(bsize,1,1).double()
        UV_det = U.det() * V.det()
        S[:, 2:3, 2:3] = UV_det.view(-1, 1,1)
        svT = torch.matmul( S, V.transpose(1,2) )
        R = torch.matmul( U, svT).float().to(device)
        t = mean_Y.transpose(1,2) - torch.matmul( R, mean_X.transpose(1,2) )
        return R, t, condition



    def forward(self, conf_matrix,  src_pcd, tgt_pcd,  src_mask, tgt_mask):
        '''
        @param conf_matrix: 8*380*829
        @param src_pcd: 8*380*3
        @param tgt_pcd: 8*829*3
        @param src_mask: 8*380
        @param tgt_mask: 8*829
        @return:
        '''

        bsize, N, M = conf_matrix.shape # 8;380;829

        # subsample correspondence
        src_len = src_mask.sum(dim=1) # 8
        tgt_len = tgt_mask.sum(dim=1) # 8
        entry_max, _ = torch.stack([src_len,tgt_len], dim=0).max(dim=0) # 8
        entry_max = (entry_max * self.sample_rate).int() 
        sample_n_points = entry_max.float().mean().int() #entry_max.max() 666
        conf, idx = conf_matrix.view(bsize, -1).sort(descending=True,dim=1) # 8 * 315020;8*315020
        w = conf [:, :sample_n_points] # 8*666
        idx= idx[:, :sample_n_points] # 8*666
        idx_src = idx//M #torch.div(idx, M, rounding_mode='trunc') # 8*666
        idx_tgt = idx%M # 8*666
        b_index = torch.arange(bsize).view(-1, 1).repeat((1, sample_n_points)).view(-1) # 5382=666*8
        src_pcd_sampled = src_pcd[b_index, idx_src.view(-1)].view(bsize, sample_n_points.item(), -1) # 8*666*3
        tgt_pcd_sampled = tgt_pcd[b_index, idx_tgt.view(-1)].view(bsize, sample_n_points.item(), -1) # 8*666*3
        w_mask = torch.arange(sample_n_points).view(1,-1).repeat(bsize,1).to(w) # 8 * 666
        w_mask = w_mask < entry_max[:,None]
        w[~w_mask] = 0.

        # solve
        try :
            R, t, condition = self.batch_weighted_procrustes(src_pcd_sampled, tgt_pcd_sampled, w[...,None])
        except: # fail to get valid solution, this usually happens at the early stage of training
            R = torch.eye(3)[None].repeat(bsize,1,1).type_as(conf_matrix)
            t = torch.zeros(3, 1)[None].repeat(bsize,1,1).type_as(conf_matrix)
            condition = torch.zeros(1).type_as(conf_matrix)

        #filter unreliable solution with condition nnumber
        solution_mask = condition < self.max_condition_num
        R_forwd = R.clone()
        t_forwd = t.clone()
        R_forwd[~solution_mask] = torch.eye(3).type_as(R)
        t_forwd[~solution_mask] = torch.zeros(3, 1).type_as(R)

        return R, t, R_forwd, t_forwd, condition, solution_mask

def log_optimal_transport(scores, alpha, iters, src_mask, tgt_mask ):

    b, m, n = scores.shape

    if src_mask is None:
        ms = m
        ns = n
    else :
        ms = src_mask.sum(dim=1, keepdim=True)
        ns = tgt_mask.sum(dim=1, keepdim=True)

    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    Z = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)

    norm = - (ms + ns).log() # [b, 1]

    log_mu = torch.cat([norm  .repeat(1, m), ns.log() + norm], dim=1)
    log_nu = torch.cat([norm.repeat(1, n), ms.log() + norm], dim=1)

    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp( Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)

    Z=  Z + u.unsqueeze(2) + v.unsqueeze(1)

    Z = Z - norm.view(-1,1,1)

    return Z

class Matching(nn.Module):

    def __init__(self):
        super().__init__()

        self.match_type = 'sinkhorn'

        self.confidence_threshold = 0.2

        d_model = 144

        self.src_proj = nn.Linear(d_model, d_model, bias=False)
        self.tgt_proj = nn.Linear(d_model, d_model, bias=False)

        self.entangled= False

        if self.match_type == "dual_softmax":
            pass
        elif self.match_type == 'sinkhorn':
            #sinkhorn algorithm
            self.skh_init_bin_score = 1.0
            self.skh_iters = 3
            self.skh_prefilter = False
            self.bin_score = nn.Parameter(
                torch.tensor( self.skh_init_bin_score,  requires_grad=True))
        else:
            raise NotImplementedError()


    @staticmethod
    @torch.no_grad()
    def get_match( conf_matrix, thr, mutual=True):

        mask = conf_matrix > thr

        #mutual nearest
        if mutual:
            mask = mask \
                   * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) \
                   * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])

        #find all valid coarse matches
        index = (mask==True).nonzero()
        b_ind, src_ind, tgt_ind = index[:,0], index[:,1], index[:,2]
        mconf = conf_matrix[b_ind, src_ind, tgt_ind]

        return index, mconf, mask

    @staticmethod
    @torch.no_grad()
    def get_topk_match( conf_matrix, thr, mutual=True):

        mask = conf_matrix > thr

        #mutual nearest
        if mutual:
            mask = mask \
                   * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) \
                   * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])

        #find all valid coarse matches
        index = (mask==True).nonzero()
        b_ind, src_ind, tgt_ind = index[:,0], index[:,1], index[:,2]
        mconf = conf_matrix[b_ind, src_ind, tgt_ind]

        return index, mconf, mask

    def forward(self, src_feats, tgt_feats, src_pe, tgt_pe, src_mask, tgt_mask, data, pe_type="rotary"):
        '''
        @param src_feats: [B, S, C]
        @param tgt_feats: [B, T, C]
        @param src_mask: [B, S]
        @param tgt_mask: [B, T]
        @return:
        '''

        # TODO 这部分不不要也mask
        src_feats = self.src_proj(src_feats)
        tgt_feats = self.src_proj(tgt_feats)




        if not self.entangled :
            src_feats = VolumetricPositionEncoding.embed_pos(pe_type, src_feats, src_pe)
            tgt_feats = VolumetricPositionEncoding.embed_pos(pe_type, tgt_feats, tgt_pe)



        src_feats, tgt_feats = map(lambda feat: feat / feat.shape[-1] ** .5,
                                   [src_feats, tgt_feats])

        if self.match_type == "dual_softmax":
            # dual softmax matching
            sim_matrix_1 = torch.einsum("bsc,btc->bst", src_feats, tgt_feats) / self.temperature

            if src_mask is not None:
                sim_matrix_2 = sim_matrix_1.clone()
                sim_matrix_1.masked_fill_(~src_mask[:, :, None], float('-inf'))
                sim_matrix_2.masked_fill_(~tgt_mask[:, None, :], float('-inf'))
                conf_matrix = F.softmax(sim_matrix_1, 1) * F.softmax(sim_matrix_2, 2)
            else :
                conf_matrix = F.softmax(sim_matrix_1, 1) * F.softmax(sim_matrix_1, 2)

        elif self.match_type == "sinkhorn" :
            #optimal transport sinkhoron
            sim_matrix = torch.einsum("bsc,btc->bst", src_feats, tgt_feats)

            if src_mask is not None:
                sim_matrix.masked_fill_(
                    ~(src_mask[..., None] * tgt_mask[:, None]).bool(), float('-inf'))

            log_assign_matrix = log_optimal_transport( sim_matrix, self.bin_score, self.skh_iters, src_mask, tgt_mask)

            assign_matrix = log_assign_matrix.exp()
            conf_matrix = assign_matrix[:, :-1, :-1].contiguous()

        coarse_match, _, _ = self.get_match(conf_matrix, self.confidence_threshold)
        return conf_matrix, coarse_match


class GeometryAttentionLayer(nn.Module):

    def __init__(self):

        super(GeometryAttentionLayer, self).__init__()

        d_model = 144
        nhead =  4

        self.dim = d_model // nhead
        self.nhead = nhead
        self.pe_type = 'rotary'
        # multi-head attention
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        # self.attention = Attention() #LinearAttention() if attention == 'linear' else FullAttention()
        self.merge = nn.Linear(d_model, d_model, bias=False)

        # feed-forward network
        self.mlp = nn.Sequential(
            nn.Linear(d_model*2, d_model*2, bias=False),
            nn.ReLU(True),
            nn.Linear(d_model*2, d_model, bias=False),
        )

        # norm and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, source, x_pe, source_pe, x_mask=None, source_mask=None):

        bs = x.size(0)
        q, k, v = x, source, source
        qp, kvp  = x_pe, source_pe
        q_mask, kv_mask = x_mask, source_mask

        if self.pe_type == 'sinusoidal':
            #w(x+p), attention is all you need : https://arxiv.org/abs/1706.03762
            if qp is not None: # disentangeld
                q = q + qp
                k = k + kvp
            qw = self.q_proj(q).view(bs, -1, self.nhead, self.dim)  # [N, L, (H, D)]
            kw = self.k_proj(k).view(bs, -1, self.nhead, self.dim)  # [N, S, (H, D)]
            vw = self.v_proj(v).view(bs, -1, self.nhead, self.dim)

        elif self.pe_type == 'rotary':
            #Rwx roformer : https://arxiv.org/abs/2104.09864

            qw = self.q_proj(q)
            kw = self.k_proj(k)
            vw = self.v_proj(v)

            if qp is not None: # disentangeld
                q_cos, q_sin = qp[...,0] ,qp[...,1]
                k_cos, k_sin = kvp[...,0],kvp[...,1]
                qw = VolumetricPositionEncoding.embed_rotary(qw, q_cos, q_sin)
                kw = VolumetricPositionEncoding.embed_rotary(kw, k_cos, k_sin)

            qw = qw.view(bs, -1, self.nhead, self.dim)
            kw = kw.view(bs, -1, self.nhead, self.dim)
            vw = vw.view(bs, -1, self.nhead, self.dim)

        else:
            raise KeyError()

        # attention
        a = torch.einsum("nlhd,nshd->nlsh", qw, kw)
        if kv_mask is not None:
            a.masked_fill_( q_mask[:, :, None, None] * (~kv_mask[:, None, :, None]), float('-inf'))
        a =  a / qw.size(3) **0.5
        a = torch.softmax(a, dim=2)
        o = torch.einsum("nlsh,nshd->nlhd", a, vw).contiguous()  # [N, L, (H, D)]

        message = self.merge(o.view(bs, -1, self.nhead*self.dim))  # [N, L, C]
        message = self.norm1(message)

        # feed-forward network
        message = self.mlp(torch.cat([x, message], dim=2))
        message = self.norm2(message)

        e = x + message

        return e


class VolumetricPositionEncoding(nn.Module):

    def __init__(self):
        super().__init__()

        self.feature_dim = 144
        self.vol_bnds = [ [ -3.6, -2.4,  1.14], [ 1.093, 0.78, 2.92 ]]
        self.voxel_size = 0.08
        self.vol_origin  = [ -3.6, -2.4,  1.14]
        self.pe_type ='rotary'

    def voxelize(self, xyz):
        '''
        @param xyz: B,N,3
        @return: B,N,3
        '''
        if type ( self.vol_origin ) == list :
            self.vol_origin = torch.FloatTensor(self.vol_origin ).view(1, 1, -1).to( xyz.device )
        return (xyz - self.vol_origin) / self.voxel_size

    @staticmethod
    def embed_rotary(x, cos, sin):
        '''
        @param x: [B,N,d]
        @param cos: [B,N,d]  [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
        @param sin: [B,N,d]  [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
        @return:
        '''
        x2 = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x).contiguous()
        x = x * cos + x2 * sin
        return x

    @staticmethod
    def embed_pos(pe_type, x, pe):
        """ combine feature and position code
        """
        if  pe_type == 'rotary':
            return VolumetricPositionEncoding.embed_rotary(x, pe[..., 0], pe[..., 1])
        elif  pe_type == 'sinusoidal':
            return  x + pe
        else:
            raise KeyError()


    def forward(self,  XYZ):
        '''
        @param XYZ: [B,N,3]
        @return:
        '''
        bsize, npoint, _ = XYZ.shape

        vox = self.voxelize( XYZ)
        x_position, y_position, z_position = vox[..., 0:1], vox[...,1:2], vox[...,2:3]
        div_term = torch.exp( torch.arange(0, self.feature_dim // 3, 2, dtype=torch.float, device=XYZ.device) *  (-math.log(10000.0) / (self.feature_dim // 3)))
        div_term = div_term.view( 1,1, -1) # [1, 1, d//6]

        sinx = torch.sin(x_position * div_term) # [B, N, d//6]
        cosx = torch.cos(x_position * div_term)
        siny = torch.sin(y_position * div_term)
        cosy = torch.cos(y_position * div_term)
        sinz = torch.sin(z_position * div_term)
        cosz = torch.cos(z_position * div_term)

        if self.pe_type == 'sinusoidal' :
            position_code = torch.cat( [ sinx, cosx, siny, cosy, sinz, cosz] , dim=-1 )

        elif self.pe_type == "rotary" :
            # sin/cos [θ0,θ1,θ2......θd/6-1] -> sin/cos [θ0,θ0,θ1,θ1,θ2,θ2......θd/6-1,θd/6-1]
            sinx, cosx, siny, cosy, sinz, cosz = map( lambda  feat:torch.stack([feat, feat], dim=-1).view(bsize, npoint, -1),
                 [ sinx, cosx, siny, cosy, sinz, cosz] )
            sin_pos = torch.cat([sinx,siny,sinz], dim=-1)
            cos_pos = torch.cat([cosx,cosy,cosz], dim=-1)
            position_code = torch.stack( [cos_pos, sin_pos] , dim=-1)

        else:
            raise KeyError()


        if position_code.requires_grad:
            position_code = position_code.detach()


        return position_code
