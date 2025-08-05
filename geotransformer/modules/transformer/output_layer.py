import torch.nn as nn

from geotransformer.modules.layers import build_act_layer, build_dropout_layer
from functools import partial
from geotransformer.modules.transformer.transfromer_pdnorm import TransformerPDNorm


class AttentionOutput(nn.Module):
    def __init__(self, d_model, dropout=None, activation_fn='ReLU', pd_norm=False, conditions=None):
        super(AttentionOutput, self).__init__()
        self.expand = nn.Linear(d_model, d_model * 2)
        self.activation = build_act_layer(activation_fn)
        self.squeeze = nn.Linear(d_model * 2, d_model)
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

    def forward(self, input_states, condition=None, context=None):
        hidden_states = self.expand(input_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.squeeze(hidden_states)
        hidden_states = self.dropout(hidden_states)
        if isinstance(self.norm, TransformerPDNorm):
            output_states = self.norm(hidden_states + input_states, condition, context)
        else:
            output_states = self.norm(hidden_states + input_states)
        return output_states
