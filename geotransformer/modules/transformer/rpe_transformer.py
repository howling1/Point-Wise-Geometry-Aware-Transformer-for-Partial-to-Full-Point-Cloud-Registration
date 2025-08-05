r"""Transformer with Relative Positional Embeddings.

Relative positional embedding is further projected in each multi-head attention layer.

The shape of input tensor should be (B, N, C). Implemented with `nn.Linear` and `nn.LayerNorm` (with affine).
"""

from glob import glob
from multiprocessing import Condition
import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv
import numpy as np
from einops import rearrange
from IPython import embed


from geotransformer.modules.layers import build_dropout_layer
from geotransformer.modules.transformer.output_layer import AttentionOutput
from functools import partial
from geotransformer.modules.transformer.transfromer_pdnorm import TransformerPDNorm


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model):
        super(SinusoidalPositionalEmbedding, self).__init__()
        if d_model % 2 != 0:
            raise ValueError(f'Sinusoidal positional encoding with odd d_model: {d_model}')
        self.d_model = d_model
        div_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_indices * (-np.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, emb_indices):
        r"""Sinusoidal Positional Embedding.

        Args:
            emb_indices: torch.Tensor (*)

        Returns:
            embeddings: torch.Tensor (*, D)
        """
        input_shape = emb_indices.shape
        omegas = emb_indices.view(-1, 1, 1) * self.div_term.view(1, -1, 1)  # (-1, d_model/2, 1)
        sin_embeddings = torch.sin(omegas)
        cos_embeddings = torch.cos(omegas)
        embeddings = torch.cat([sin_embeddings, cos_embeddings], dim=2)  # (-1, d_model/2, 2)
        embeddings = embeddings.view(*input_shape, self.d_model)  # (*, d_model)
        embeddings = embeddings.detach()
        return embeddings


class RPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(RPEMultiHeadAttention, self).__init__()
        if d_model % num_heads != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_heads` ({}).'.format(d_model, num_heads))

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_model_per_head = d_model // num_heads

        # self.proj_q = nn.Linear(2 * self.d_model, self.d_model)
        # self.proj_k = nn.Linear(2 * self.d_model, self.d_model)
        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)
        self.proj_p = nn.Linear(self.d_model, self.d_model)
        # self.proj_vp = nn.Linear(self.d_model, self.d_model)

        self.dropout = build_dropout_layer(dropout)

    def forward(self, input_q, input_k, input_v, embed_qk, key_weights=None, key_masks=None, attention_factors=None, global_emb_q=None, global_emb_k=None):
        r"""Scaled Dot-Product Attention with Pre-computed Relative Positional Embedding (forward)

        Args:
            input_q: torch.Tensor (B, N, C)
            input_k: torch.Tensor (B, M, C)
            input_v: torch.Tensor (B, M, C)
            embed_qk: torch.Tensor (B, N, M, C), relative positional embedding
            key_weights: torch.Tensor (B, M), soft masks for the keys
            key_masks: torch.Tensor (B, M), True if ignored, False if preserved
            attention_factors: torch.Tensor (B, N, M)

        Returns:
            hidden_states: torch.Tensor (B, C, N)
            attention_scores: torch.Tensor (B, H, N, M)
        """
        # input_q = torch.concat([input_q, global_emb_q], dim=-1)
        # input_k = torch.concat([input_k, global_emb_k], dim=-1)

        q = rearrange(self.proj_q(input_q), 'b n (h c) -> b h n c', h=self.num_heads)
        k = rearrange(self.proj_k(input_k), 'b m (h c) -> b h m c', h=self.num_heads)
        v = rearrange(self.proj_v(input_v), 'b m (h c) -> b h m c', h=self.num_heads)
        p = rearrange(self.proj_p(embed_qk), 'b n m (h c) -> b h n m c', h=self.num_heads)
        # v_p = rearrange(self.proj_p(embed_qk), 'b n m (h c) -> b h n m c', h=self.num_heads)

        attention_scores_p = torch.einsum('bhnc,bhnmc->bhnm', q, p)
        attention_scores_e = torch.einsum('bhnc,bhmc->bhnm', q, k)
        attention_scores = (attention_scores_e + attention_scores_p) / self.d_model_per_head ** 0.5
        # attention_scores = (attention_scores_e) / self.d_model_per_head ** 0.5
        if attention_factors is not None:
            attention_scores = attention_factors.unsqueeze(1) * attention_scores
        if key_weights is not None:
            attention_scores = attention_scores * key_weights.unsqueeze(1).unsqueeze(1)
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1).unsqueeze(1), float('-inf'))
        attention_scores = F.softmax(attention_scores, dim=-1)
        attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v) 
        # rotation invariant
        # hidden_states_rotinv = torch.sum(attention_scores.unsqueeze(-1) * v_p, dim=-2) 
        # hidden_states += hidden_states_rotinv
        
        hidden_states = rearrange(hidden_states, 'b h n c -> b n (h c)')

        return hidden_states, attention_scores


class RPEAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, pd_norm=False, conditions=None):
        super(RPEAttentionLayer, self).__init__()
        self.attention = RPEMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        # self.norm = nn.LayerNorm(d_model)

        if pd_norm:
            self.norm = TransformerPDNorm(
                num_features=d_model,
                norm_layer=partial(nn.LayerNorm, elementwise_affine=True),
                conditions=conditions,
                decouple=True,
                adaptive=True,
            )
        else:
            self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_states,
        memory_states,
        position_states,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
        condition=None,
        context=None,
        global_emb_q=None,
        global_emb_k=None
    ):
    
        hidden_states, attention_scores = self.attention(
            input_states,
            memory_states,
            memory_states,
            position_states,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
            global_emb_q=global_emb_q,
            global_emb_k=global_emb_k
        )
        hidden_states = self.linear(hidden_states)
        hidden_states = self.dropout(hidden_states)
        if isinstance(self.norm, TransformerPDNorm):
            output_states = self.norm(hidden_states + input_states, condition, context)
        else:
            output_states = self.norm(hidden_states + input_states)
        return output_states, attention_scores


class RPETransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, activation_fn='ReLU', pd_norm=False, conditions=None):
        super(RPETransformerLayer, self).__init__()

        self.linear0 = nn.Linear(d_model, d_model)
        self.norm0 = nn.LayerNorm(d_model)

        self.attention = RPEAttentionLayer(d_model, num_heads, dropout=dropout, pd_norm=pd_norm, conditions=conditions)
        self.output = AttentionOutput(d_model, dropout=dropout, activation_fn=activation_fn, pd_norm=pd_norm, conditions=conditions)

    def forward(
        self,
        input_states,
        memory_states,
        position_states,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
        condition=None,
        context=None,
        global_emb_q=None,
        global_emb_k=None
    ):

        hidden_states, attention_scores = self.attention(
            input_states,
            memory_states,
            position_states,
            memory_weights=memory_weights,
            memory_masks=memory_masks,
            attention_factors=attention_factors,
            condition=condition,
            context=context,
            global_emb_q=global_emb_q,
            global_emb_k=global_emb_k
        )
        output_states = self.output(hidden_states, condition, context)
        return output_states, attention_scores

class LocalRPEAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None, pd_norm=False, conditions=None):
        super(LocalRPEAttentionLayer, self).__init__()
        self.attention = LocalRPEMultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = build_dropout_layer(dropout)
        self.norm = nn.LayerNorm(d_model)

        if pd_norm:
            self.norm = TransformerPDNorm(
                num_features=d_model,
                norm_layer=partial(nn.LayerNorm, elementwise_affine=True),
                conditions=conditions,
                decouple=True,
                adaptive=True,
            )
        else:
            self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_states,
        embed_qk,
        neighbor_idx,
        global_embedding=None,
        memory_weights=None,
        memory_masks=None,
        attention_factors=None,
        condition=None,
        context=None
    ):
        hidden_states, attention_scores = self.attention(
            input_states,
            embed_qk,
            neighbor_idx,
            global_embedding=global_embedding,
            key_weights=memory_weights,
            key_masks=memory_masks,
            attention_factors=attention_factors,
        )
        hidden_states = self.linear(hidden_states)
        hidden_states = self.dropout(hidden_states)

        if isinstance(self.norm, TransformerPDNorm):
            output_states = self.norm(hidden_states + input_states, condition, context)
        else:
            output_states = self.norm(hidden_states + input_states)
            
        return output_states, attention_scores

class LocalRPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=None):
        super(LocalRPEMultiHeadAttention, self).__init__()
        if d_model % num_heads != 0:
            raise ValueError('`d_model` ({}) must be a multiple of `num_heads` ({}).'.format(d_model, num_heads))

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_model_per_head = d_model // num_heads

        self.proj_q = nn.Linear(self.d_model, self.d_model)
        self.proj_k = nn.Linear(self.d_model, self.d_model)

        # self.proj_q = nn.Linear(2 * self.d_model, self.d_model)
        # self.proj_k = nn.Linear(2 * self.d_model, self.d_model)
        self.proj_v = nn.Linear(self.d_model, self.d_model)
        self.proj_p = nn.Linear(self.d_model, self.d_model)
        # self.proj_vp = nn.Linear(self.d_model, self.d_model)

        self.dropout = build_dropout_layer(dropout)

    def forward(self, input_feats, embed_qk, neighbor_idx, global_embedding=None, key_weights=None, key_masks=None, attention_factors=None):
        r"""Scaled Dot-Product Attention with Pre-computed Relative Positional Embedding (forward)
        Args:
            input_feats: torch.Tensor (N, C)
            embed_qk: torch.Tensor (N, K, C), relative positional embedding
            group_idx: torch.Tensor(N, K,), indices of groups
            global_embedding: None or (N, C)
            key_weights: torch.Tensor (B, M), soft masks for the keys
            key_masks: torch.Tensor (N, K), True if ignored, False if preserved
            attention_factors: torch.Tensor (B, N, M)
        Returns:
            hidden_states: torch.Tensor (N, C)
            attention_scores: torch.Tensor (B, H, N, M)
        """

        # TODO integrate global embedding
        # q = self.proj_q(torch.concat([input_feats, global_embedding], dim=-1)) # (N, c)
        # k = self.proj_k(torch.concat([input_feats, global_embedding], dim=-1)) # (N, c)
        q = self.proj_q(input_feats) # (N, c)
        k = self.proj_k(input_feats) # (N, c)
        v = self.proj_v(input_feats) # (N, c)
        p = self.proj_p(embed_qk) # (M, K, c)
        # vp = self.proj_vp(embed_qk)

        padded_k = torch.cat([k, torch.zeros_like(k[:1, :])], 0)
        padded_v = torch.cat([v, torch.zeros_like(k[:1, :])], 0)

        q = rearrange(q, '(b k) (h c) -> b h k c', b=q.shape[0], h=self.num_heads)
        k = rearrange(padded_k[neighbor_idx], 'b k (h c) -> b h k c ', h=self.num_heads)
        v = rearrange(padded_v[neighbor_idx], 'b k (h c) -> b h k c ', h=self.num_heads)
        p = rearrange(p, 'b k (h c) -> b h k c', h=self.num_heads)
        # vp = rearrange(vp, 'b k (h c) -> b h k c', h=self.num_heads)
        

        #q = rearrange(self.proj_q(input_q), 'b n (h c) -> b h n c', h=self.num_heads)
        #k = rearrange(self.proj_k(input_k), 'b m (h c) -> b h m c', h=self.num_heads)
        #v = rearrange(self.proj_v(input_v), 'b m (h c) -> b h m c', h=self.num_heads)
        #p = rearrange(self.proj_p(embed_qk), 'b n m (h c) -> b h n m c', h=self.num_heads)

        attention_scores_p = torch.einsum('bhnc,bhmc->bhnm', q, p)
        attention_scores_e = torch.einsum('bhnc,bhmc->bhnm', q, k)

        attention_scores = (attention_scores_e + attention_scores_p) / self.d_model_per_head ** 0.5
        if attention_factors is not None:
            attention_scores = attention_factors.unsqueeze(1) * attention_scores
        if key_weights is not None:
            attention_scores = attention_scores * key_weights.unsqueeze(1).unsqueeze(1)
        if key_masks is not None:
            attention_scores = attention_scores.masked_fill(key_masks.unsqueeze(1).unsqueeze(1), float('-inf'))
        attention_scores = F.softmax(attention_scores, dim=-1)
        attention_scores = self.dropout(attention_scores)

        hidden_states = torch.matmul(attention_scores, v)

        # vp processing
        # hidden_states_rotinv = torch.sum(attention_scores.unsqueeze(-1) * vp.unsqueeze(-3), dim=-2) 
        # hidden_states += hidden_states_rotinv

        hidden_states = rearrange(hidden_states, 'b h n c -> (b n) (h c)')
        return hidden_states, attention_scores

