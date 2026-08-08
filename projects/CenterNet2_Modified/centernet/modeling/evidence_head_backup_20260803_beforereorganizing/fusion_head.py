'''Similar to the mask_branch in condinst'''

import torch
from torch import nn
import torch.nn.functional as F

from adet.layers import conv_with_kaiming_uniform



def aligned_bilinear(tensor, factor):
    assert tensor.dim() == 4
    assert factor >= 1
    assert int(factor) == factor

    if factor == 1:
        return tensor

    h, w = tensor.size()[2:]
    tensor = F.pad(tensor, pad=(0, 1, 0, 1), mode="replicate")
    oh = factor * h + 1
    ow = factor * w + 1
    tensor = F.interpolate(
        tensor, size=(oh, ow),
        mode='bilinear',
        align_corners=True
    )
    tensor = F.pad(
        tensor, pad=(factor // 2, 0, factor // 2, 0),
        mode="replicate"
    )

    return tensor[:, :, :oh - 1, :ow - 1]

INF = 100000000


def build_fusion_head(num_outputs=64):
    return FusionBranch(num_outputs=num_outputs)


class FusionBranch(nn.Module):
    # def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
    def __init__(self, 
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        prior_prob: float = 0.01,
        num_outputs=64,
    ):
        super().__init__()
        self.in_features = ["p3","p4","p5"] #expected ["p3","p4","p5"]
        # self.sem_loss_on = cfg.MODEL.CONDINST.MASK_BRANCH.SEMANTIC_LOSS_ON
        self.num_outputs = num_outputs
        norm = "BN"
        channels = in_channels
        self.out_stride = 8 # fixing to the stride of P3 in resnet

        feature_channels = {"p3":256, "p4":256, "p5":256, "p6":256, "p7":256}

        conv_block = conv_with_kaiming_uniform(norm, activation=True)

        self.refine = nn.ModuleList()
        for in_feature in self.in_features:
            self.refine.append(conv_block(
                feature_channels[in_feature],
                channels, 3, 1
            ))

        tower = []
        for i in range(num_convs):
            tower.append(conv_block(
                channels, channels, 3, 1
            ))
        tower.append(nn.Conv2d(
            channels, max(self.num_outputs, 1), 1
        ))
        self.add_module('tower', nn.Sequential(*tower))

    def forward(self, features, target_size):
        for i, f in enumerate(self.in_features):
            if i == 0:
                x = self.refine[i](features[i])
                target_h, target_w = target_size
                h, w = x.size()[2:]
                assert target_h % h == 0
                assert target_w % w == 0
                factor_h, factor_w = target_h // h, target_w // w
                assert factor_h == factor_w
                x = aligned_bilinear(x, factor_h)
            else:
                x_p = self.refine[i](features[i])
                target_h, target_w = target_size
                h, w = x_p.size()[2:]
                assert target_h % h == 0
                assert target_w % w == 0
                factor_h, factor_w = target_h // h, target_w // w
                assert factor_h == factor_w
                x_p = aligned_bilinear(x_p, factor_h)
                x = x + x_p

        fusion_feats = self.tower(x)

        if self.num_outputs == 0:
            fusion_feats = fusion_feats[:, :self.num_outputs]

        return fusion_feats
