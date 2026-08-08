"""
Modular projection heads for mapping multi-level FPN feature maps back to
the input image resolution.

Supports two projection types:
  - "standard": 5 independent projections, one per FPN level, each
     upsampled back to input resolution in parallel.
  - "combined": all 5 levels are fused into a single projection at
     input resolution.

Supports two upsampling strategies:
  - "bilinear": cheap, parameter-free interpolation.
  - "deconv"  : learned "reverse conv" upsampling via a stack of stride-2
                 ConvTranspose2d layers (progressive, avoids large single-shot
                 jumps and checkerboard artifacts).
"""
from typing import List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Init helper
# ---------------------------------------------------------------------------

def _init_projection_conv(module: nn.Module) -> None:
    """Standard init for projection convs (Conv2d / ConvTranspose2d / GroupNorm)."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


# ---------------------------------------------------------------------------
# Upsampling building blocks
# ---------------------------------------------------------------------------

class _DeconvUpsample(nn.Module):
    """
    Learned "reverse conv" upsampling: a feature map at a given FPN stride
    is progressively upsampled back to input resolution using a stack of
    stride-2 ConvTranspose2d + GroupNorm + ReLU layers.

    Progressive (log2(stride) steps) rather than one giant transposed conv,
    which tends to be more stable and produces smoother outputs.
    """

    def __init__(self, channels: int, stride: int, num_groups: int = 8):
        super().__init__()
        assert stride & (stride - 1) == 0 and stride >= 1, (
            "stride must be a power of 2 (e.g. 4, 8, 16, 32, 64) for progressive deconv"
        )
        num_steps = int(math.log2(stride)) if stride > 1 else 0
        layers = []
        for _ in range(num_steps):
            layers.append(nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2, padding=0))
            layers.append(nn.GroupNorm(min(num_groups, channels), channels))
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers) if layers else nn.Identity()
        _init_projection_conv(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BilinearUpsample(nn.Module):
    """Parameter-free upsampling via bilinear interpolation."""

    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride

    def forward(self, x: torch.Tensor, size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if size is not None:
            return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return F.interpolate(x, scale_factor=self.stride, mode="bilinear", align_corners=False)


def _make_upsampler(channels: int, stride: int, mode: str) -> nn.Module:
    if mode == "deconv":
        return _DeconvUpsample(channels, stride)
    elif mode == "bilinear":
        return _BilinearUpsample(stride)
    raise ValueError(f"Unknown upsample_mode: {mode!r}. Use 'deconv' or 'bilinear'.")


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------
'''The below implementation upsamples to input resolution first and then compresses to num_classes.'''
class _PerLevelProjectionHead(nn.Module):
    """
    Upsamples each FPN level back to input resolution first, then projects
    to `num_classes` channels independently.

    forward() returns a List[Tensor] of length == len(projections), each
    tensor shaped (B, num_classes, H_in, W_in).
    """

    def __init__(
        self,
        projections: List[nn.Module],
        output_strides: List[int],
        upsample_mode: str = "bilinear",
    ):
        super().__init__()
        assert len(projections) == len(output_strides), (
            "projections and output_strides must have the same length"
        )

        self.projections = nn.ModuleList(projections)
        self.output_strides = output_strides
        self.upsample_mode = upsample_mode

        # Infer input channels for upsamplers from projection layers
        in_channels = [self._infer_in_channels(p) for p in projections]

        self.upsamplers = nn.ModuleList(
            [_make_upsampler(ch, s, upsample_mode) for ch, s in zip(in_channels, output_strides)]
        )

    @staticmethod
    def _infer_in_channels(conv: nn.Module) -> int:
        if isinstance(conv, nn.Conv2d):
            return conv.in_channels
        raise ValueError("Cannot infer input channels from projection layer.")

    def forward(
        self,
        features: List[torch.Tensor],
        input_size: Optional[Tuple[int, int]] = None,
    ) -> List[torch.Tensor]:
        assert len(features) == len(self.projections), (
            f"Expected {len(self.projections)} feature maps, got {len(features)}"
        )
        outputs = []
        for feat, up, proj in zip(features, self.upsamplers, self.projections):
            # 1. Upsample feature map first
            if isinstance(up, _BilinearUpsample):
                x = up(feat, size=input_size)
            else:
                x = up(feat)
                if input_size is not None and tuple(x.shape[-2:]) != tuple(input_size):
                    # Guard against odd input sizes not divisible by stride
                    x = F.interpolate(x,size=input_size,mode="bilinear",align_corners=False)
            # 2. Project to num_classes channels
            x = proj(x)

            outputs.append(x)

        return outputs

'''The below implementation compresses to num_classes first and then upsamples to input resolution.'''
# class _PerLevelProjectionHead(nn.Module):
#     """
#     Projects each FPN level independently to `num_classes` channels, then
#     upsamples each projected map back to input resolution.

#     forward() returns a List[Tensor] of length == len(projections), each
#     tensor shaped (B, num_classes, H_in, W_in).
#     """

#     def __init__(
#         self,
#         projections: List[nn.Module],
#         output_strides: List[int],
#         upsample_mode: str = "bilinear",
#         num_classes: Optional[int] = None,
#     ):
#         super().__init__()
#         assert len(projections) == len(output_strides), (
#             "projections and output_strides must have the same length"
#         )
#         self.projections = nn.ModuleList(projections)
#         self.output_strides = output_strides
#         self.upsample_mode = upsample_mode

#         out_ch = num_classes or self._infer_out_channels(projections[0])
#         self.upsamplers = nn.ModuleList(
#             [_make_upsampler(out_ch, s, upsample_mode) for s in output_strides]
#         )

#     @staticmethod
#     def _infer_out_channels(conv: nn.Module) -> int:
#         if isinstance(conv, nn.Conv2d):
#             return conv.out_channels
#         raise ValueError("Cannot infer output channels; pass num_classes explicitly.")

#     def forward(
#         self,
#         features: List[torch.Tensor],
#         input_size: Optional[Tuple[int, int]] = None,
#     ) -> List[torch.Tensor]:
#         assert len(features) == len(self.projections), (
#             f"Expected {len(self.projections)} feature maps, got {len(features)}"
#         )
#         outputs = []
#         for feat, proj, up in zip(features, self.projections, self.upsamplers):
#             x = proj(feat)
#             if isinstance(up, _BilinearUpsample):
#                 x = up(x, size=input_size)
#             else:
#                 x = up(x)
#                 if input_size is not None and tuple(x.shape[-2:]) != tuple(input_size):
#                     # guards against odd input sizes not evenly divisible by stride
#                     x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
#             outputs.append(x)
#         return outputs


class _CombinedProjectionHead(nn.Module):
    """
    Fuses all FPN levels into a single projection at input resolution.

    Each level is (optionally) laterally projected, upsampled to a common
    resolution, fused via sum or concat, then passed through one final
    1x1 projection conv.

    forward() returns a single Tensor shaped (B, num_classes, H_in, W_in).
    """

    def __init__(
        self,
        feature_channels: List[int],
        num_classes: int,
        output_strides: List[int],
        upsample_mode: str = "bilinear",
        fusion: str = "sum",  # "sum" | "concat"
    ):
        super().__init__()
        assert fusion in ("sum", "concat"), "fusion must be 'sum' or 'concat'"
        assert len(feature_channels) == len(output_strides)
        self.fusion = fusion
        self.output_strides = output_strides

        if fusion == "sum":
            # project every level to a shared channel width before summing
            fused_channels = min(feature_channels)
            self.lateral_convs = nn.ModuleList(
                [nn.Conv2d(c, fused_channels, kernel_size=1) for c in feature_channels]
            )
            up_channels = [fused_channels] * len(feature_channels)
        else:  # concat
            fused_channels = sum(feature_channels)
            self.lateral_convs = nn.ModuleList([nn.Identity() for _ in feature_channels])
            up_channels = feature_channels

        self.upsamplers = nn.ModuleList(
            [_make_upsampler(c, s, upsample_mode) for c, s in zip(up_channels, output_strides)]
        )

        self.final_projection = nn.Conv2d(fused_channels, num_classes, kernel_size=1)
        for lc in self.lateral_convs:
            _init_projection_conv(lc)
        _init_projection_conv(self.final_projection)

    def forward(
        self,
        features: List[torch.Tensor],
        input_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        assert len(features) == len(self.lateral_convs), (
            f"Expected {len(self.lateral_convs)} feature maps, got {len(features)}"
        )

        upsampled = []
        for feat, lateral, up in zip(features, self.lateral_convs, self.upsamplers):
            x = lateral(feat)
            x = up(x, size=input_size) if isinstance(up, _BilinearUpsample) else up(x)
            upsampled.append(x)

        # align spatial sizes across levels (guards against rounding mismatches)
        target_size = input_size if input_size is not None else tuple(upsampled[0].shape[-2:])
        upsampled = [
            x if tuple(x.shape[-2:]) == tuple(target_size)
            else F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            for x in upsampled
        ]

        fused = sum(upsampled) if self.fusion == "sum" else torch.cat(upsampled, dim=1)
        return self.final_projection(fused)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_projection_head(
    feature_channels: List[int],
    num_classes: int,
    output_strides: List[int],
    projection_type: str = "standard",
    upsample_mode: str = "bilinear",
    fusion: str = "sum",
) -> nn.Module:
    """
    Build a projection head mapping 5-level FPN features back to input
    image resolution.

    Args:
        feature_channels: input channel count for each of the 5 FPN levels,
            e.g. [256, 256, 256, 256, 256].
        num_classes: number of output channels per projected map.
        output_strides: stride of each FPN level relative to the input
            image, e.g. [4, 8, 16, 32, 64]. Must be powers of 2 if
            upsample_mode == "deconv".
        projection_type:
            "standard" -> 5 parallel per-level projections (List[Tensor] out).
            "combined" -> single fused projection (Tensor out).
        upsample_mode:
            "bilinear" -> cheap, parameter-free interpolation.
            "deconv"   -> learned progressive transposed-conv upsampling
                          ("reverse conv").
        fusion: only used when projection_type == "combined".
            "sum"    -> project all levels to shared channels, then add.
            "concat" -> concatenate channels, then project once.

    Returns:
        nn.Module. Call it as `head(features, input_size=(H, W))`.
    """
    assert len(feature_channels) == len(output_strides) == 5, (
        "expected exactly 5 FPN levels (feature_channels and output_strides "
        f"had lengths {len(feature_channels)} and {len(output_strides)})"
    )

    if projection_type == "standard":
        projections = [
            nn.Conv2d(in_channels, num_classes, kernel_size=1, stride=1, padding=0)
            for in_channels in feature_channels
        ]
        for projection in projections:
            _init_projection_conv(projection)
        return _PerLevelProjectionHead(
            projections,
            output_strides=output_strides,
            upsample_mode=upsample_mode,
            num_classes=num_classes,
        )

    elif projection_type == "combined":
        return _CombinedProjectionHead(
            feature_channels,
            num_classes,
            output_strides,
            upsample_mode=upsample_mode,
            fusion=fusion,
        )

    raise ValueError(f"Unknown projection_type: {projection_type!r}. Use 'standard' or 'combined'.")


# ---------------------------------------------------------------------------
# Sanity check / usage example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)

    feature_channels = [256, 256, 256, 256, 256]
    output_strides = [4, 8, 16, 32, 64]
    num_classes = 3
    input_size = (512, 512)

    # fake FPN features: level i has spatial size input_size / output_strides[i]
    features = [
        torch.randn(2, c, input_size[0] // s, input_size[1] // s)
        for c, s in zip(feature_channels, output_strides)
    ]

    for projection_type in ("standard", "combined"):
        for upsample_mode in ("bilinear", "deconv"):
            for fusion in ("sum", "concat") if projection_type == "combined" else (None,):
                kwargs = dict(
                    feature_channels=feature_channels,
                    num_classes=num_classes,
                    output_strides=output_strides,
                    projection_type=projection_type,
                    upsample_mode=upsample_mode,
                )
                if fusion is not None:
                    kwargs["fusion"] = fusion

                head = build_projection_head(**kwargs)
                out = head(features, input_size=input_size)

                if projection_type == "standard":
                    shapes = [tuple(o.shape) for o in out]
                    print(f"[{projection_type}, {upsample_mode}] -> {len(out)} maps, shapes: {shapes[0]} (all levels)")
                else:
                    print(f"[{projection_type}, {upsample_mode}, fusion={fusion}] -> shape: {tuple(out.shape)}")