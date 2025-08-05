import torch.nn as nn


class TransformerPDNorm(nn.Module):
    def __init__(
        self,
        num_features,
        norm_layer,
        conditions,
        context_channels=256,
        decouple=True,
        adaptive=False,
    ):
        super().__init__()
        self.conditions = conditions
        self.decouple = decouple
        self.adaptive = adaptive
        if self.decouple:
            self.norm = nn.ModuleList([norm_layer(num_features) for _ in conditions])
        else:
            self.norm = norm_layer
        if self.adaptive:
            self.modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(context_channels, 2 * num_features, bias=True)
            )

    def forward(self, feat, condition, context):
        if self.decouple:
            norm = self.norm[self.conditions.index(condition)]
        else:
            norm = self.norm
        feat = norm(feat)
        if self.adaptive:
            shift, scale = self.modulation(context).chunk(2, dim=1)
            feat = feat * (1.0 + scale) + shift
        return feat