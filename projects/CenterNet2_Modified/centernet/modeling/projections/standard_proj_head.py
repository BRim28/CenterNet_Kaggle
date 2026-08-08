from typing import List, Optional, Sequence, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def _ensure_feature_list(features, feature_names: Optional[Sequence[str]] = None):
    if isinstance(features, dict):
        if feature_names is not None:
            return [features[name] for name in feature_names]
        return [features[name] for name in sorted(features.keys())]
    if isinstance(features, (list, tuple)):
        return list(features)
    raise TypeError(f"Unsupported feature container type: {type(features)}")


class PerLevelProjectionHead(nn.Module):
    """Apply one projection per feature level and return a list of logits tensors."""

    def __init__(self, projections: Sequence[nn.Module], output_strides: Sequence[int]):
        super().__init__()
        self.projections = nn.ModuleList(projections)
        self.output_strides = list(output_strides)
        self.num_outputs = len(self.projections)

    def forward(self, features, input_size=None):
        """Project each incoming feature map independently."""

        feature_maps = _ensure_feature_list(features)
        # if len(feature_maps) != len(self.projections):
        #     raise ValueError(f"Expected {len(self.projections)} feature maps, got {len(feature_maps)}")
        return [projection(feature) for projection, feature in zip(self.projections, feature_maps)]


# class ThreeLayerProjection(nn.Module):
#     """Project one feature map through two hidden conv layers before class logits."""

#     def __init__(self, in_channels: int, num_classes: int, hidden_channels: Tuple[int, int] = (64, 32)):
#         super().__init__()
#         mid_channels_1, mid_channels_2 = hidden_channels
#         self.layers = nn.Sequential(
#             nn.Conv2d(in_channels, mid_channels_1, kernel_size=1, stride=1, padding=0),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(mid_channels_1, mid_channels_2, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(mid_channels_2, num_classes, kernel_size=1, stride=1, padding=0),
#         )

#         init_projection_conv(self.layers[0])
#         init_projection_conv(self.layers[2])
#         init_projection_conv(self.layers[4])

#     def forward(self, feature):
#         """Return per-class logits for a single feature tensor."""

#         return self.layers(feature)


def init_projection_conv(projection: nn.Conv2d, prior_prob: Optional[float] = None) -> None:
    """Initialize a class-logit projection layer with a low-confidence bias prior."""

    nn.init.normal_(projection.weight, std=0.01)
    if projection.bias is not None:
        if prior_prob is None:
            prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(projection.bias, bias_value)