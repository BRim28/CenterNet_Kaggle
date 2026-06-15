'''
This is a version where i tried standard, dynamic, dynamic_gic, cross_scale_attention, and multiscale_fusion projection types for the AROD head. 
The main version of AROD uses the standard projection, but this file contains the other variants for reference and potential future use.
'''

import math
import os
from collections import deque
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import cv2

from detectron2.layers import ShapeSpec
from detectron2.modeling.proposal_generator.build import PROPOSAL_GENERATOR_REGISTRY
from detectron2.structures import Boxes, Instances, pairwise_iou
from detectron2.utils import comm
from detectron2.utils.events import get_event_storage
from projects.CenterNet2_Modified.utils.activation_regulation_loss import containment_loss, spread_loss

__all__ = ["AROD"]

'''
Adding dynamic class-conditioned kernels/prototypes w/ amnd w/o Global Image Context (GIC)
Flow:
(B,C,H,W)
   ↓
Generate K class kernels from prototypes
   ↓
Dot product with features
   ↓
(B,K,H,W)
'''


class DynamicProjection(nn.Module):
    """Generate class-specific kernels from learned prototypes for one feature map."""

    def __init__(self, in_channels, num_classes, proto_dim=128):
        super().__init__()
        self.num_classes = num_classes
        self.class_prototypes = nn.Parameter(torch.randn(num_classes, proto_dim))
        self.kernel_generator = nn.Sequential(
            nn.Linear(proto_dim, proto_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proto_dim, in_channels),
        )

    def forward(self, x):
        """Project a single feature tensor into class logits."""

        kernels = self.kernel_generator(self.class_prototypes)  # (K, C)
        return torch.einsum("kc,bchw->bkhw", kernels, x)


class DynamicProjectionGIC(nn.Module):
    """Context-conditioned projection that adapts class prototypes using global image context."""

    def __init__(
        self,
        in_channels,
        num_classes,
        proto_dim=128
    ):
        super().__init__()

        self.num_classes = num_classes
        self.proto_dim = proto_dim

        self.class_prototypes = nn.Parameter(torch.randn(num_classes, proto_dim))
        self.context_encoder = nn.Sequential(
            nn.Linear(in_channels, proto_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proto_dim, proto_dim),
        )
        self.kernel_generator = nn.Sequential(
            nn.Linear(proto_dim, proto_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proto_dim, in_channels),
        )

    def forward(self, x):
        """Project a single feature tensor into context-aware class logits."""

        context = F.adaptive_avg_pool2d(x, 1).flatten(1)  # (B, C)
        context = self.context_encoder(context)  # (B, D)
        prototypes = self.class_prototypes.unsqueeze(0) + context.unsqueeze(1)  # (B, K, D)
        kernels = self.kernel_generator(prototypes)  # (B, K, C)
        return torch.einsum("bkc,bchw->bkhw", kernels, x)


class PerLevelProjectionHead(nn.Module):
    """Apply one projection per feature level and return a list of logits tensors."""

    def __init__(self, projections: Sequence[nn.Module], output_strides: Sequence[int]):
        super().__init__()
        self.projections = nn.ModuleList(projections)
        self.output_strides = list(output_strides)
        self.num_outputs = len(self.projections)

    def forward(self, features):
        """Project each incoming feature map independently."""

        feature_maps = _ensure_feature_list(features)
        if len(feature_maps) != len(self.projections):
            raise ValueError(f"Expected {len(self.projections)} feature maps, got {len(feature_maps)}")
        return [projection(feature) for projection, feature in zip(self.projections, feature_maps)]


class CrossScaleAttentionProjection(nn.Module):
    """Fuse all feature levels into one class-logit map using learned cross-scale attention."""

    def __init__(self, input_channels: Sequence[int], num_classes: int, ref_stride: int, hidden_channels: int = 256):
        super().__init__()
        self.ref_stride = int(ref_stride)
        self.output_strides = [self.ref_stride]
        self.num_outputs = 1
        self.ref_level = 0

        self.lateral_projections = nn.ModuleList(
            [nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0) for in_channels in input_channels]
        )
        self.attention_mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels // 2, 1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1, stride=1, padding=0)

        for projection in self.lateral_projections:
            _init_projection_conv(projection)
        _init_projection_conv(self.classifier)

    def forward(self, features):
        """Return a single fused logits tensor wrapped in a one-element list."""

        feature_maps = _ensure_feature_list(features)
        if len(feature_maps) != len(self.lateral_projections):
            raise ValueError(
                f"Expected {len(self.lateral_projections)} feature maps, got {len(feature_maps)}"
            )

        ref_height, ref_width = feature_maps[self.ref_level].shape[-2:]
        fused_maps = []
        attention_logits = []

        for feature, projection in zip(feature_maps, self.lateral_projections):
            projected = projection(feature)
            if projected.shape[-2:] != (ref_height, ref_width):
                projected = F.interpolate(projected, size=(ref_height, ref_width), mode="bilinear", align_corners=False)
            fused_maps.append(projected)
            pooled = F.adaptive_avg_pool2d(projected, 1).flatten(1)
            attention_logits.append(self.attention_mlp(pooled))

        weights = torch.softmax(torch.cat(attention_logits, dim=1), dim=1)
        fused = sum(weight[:, None, None, None] * fmap for weight, fmap in zip(weights.unbind(dim=1), fused_maps))
        fused = self.fusion(fused)
        return [self.classifier(fused)]


class MultiScaleFusionProjection(nn.Module):
    """Fuse multiple feature levels into a single 1 x num_classes class-logit map."""

    def __init__(self, input_channels: Sequence[int], num_classes: int, ref_stride: int, hidden_channels: int = 256):
        super().__init__()
        self.ref_stride = int(ref_stride)
        self.output_strides = [self.ref_stride]
        self.num_outputs = 1
        self.ref_level = 0

        self.lateral_projections = nn.ModuleList(
            [nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0) for in_channels in input_channels]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * len(input_channels), hidden_channels, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1, stride=1, padding=0)

        for projection in self.lateral_projections:
            _init_projection_conv(projection)
        _init_projection_conv(self.classifier)

    def forward(self, features):
        """Project several feature maps into one fused logits tensor."""

        feature_maps = _ensure_feature_list(features)
        if len(feature_maps) != len(self.lateral_projections):
            raise ValueError(
                f"Expected {len(self.lateral_projections)} feature maps, got {len(feature_maps)}"
            )

        ref_height, ref_width = feature_maps[self.ref_level].shape[-2:]
        fused_maps = []
        for feature, projection in zip(feature_maps, self.lateral_projections):
            projected = projection(feature)
            if projected.shape[-2:] != (ref_height, ref_width):
                projected = F.interpolate(projected, size=(ref_height, ref_width), mode="bilinear", align_corners=False)
            fused_maps.append(projected)

        fused = torch.cat(fused_maps, dim=1)
        fused = self.fusion(fused)
        return [self.classifier(fused)]


def _init_projection_conv(projection: nn.Conv2d, prior_prob: Optional[float] = None) -> None:
    """Initialize a class-logit projection layer with a low-confidence bias prior."""

    nn.init.normal_(projection.weight, std=0.01)
    if projection.bias is not None:
        if prior_prob is None:
            prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(projection.bias, bias_value)


def build_projection(
    input_shape: Dict[str, ShapeSpec],
    in_features: Sequence[str],
    num_classes: int,
    projection_type: str = "standard",
    proto_dim: int = 128,
    hidden_channels: int = 256,
    output_strides: Optional[Sequence[int]] = None,
):
    """Build the projection head used to turn FPN features into class logits."""

    feature_channels = [int(input_shape[name].channels) for name in in_features]
    if output_strides is None:
        output_strides = [int(getattr(input_shape[name], "stride", 1) or 1) for name in in_features]
    else:
        output_strides = list(output_strides)

    projection_type = projection_type.lower()

    if projection_type == "standard":
        projections = [nn.Conv2d(in_channels, num_classes, kernel_size=1, stride=1, padding=0) for in_channels in feature_channels]
        for projection in projections:
            _init_projection_conv(projection)
        return PerLevelProjectionHead(projections, output_strides=output_strides)

    if projection_type == "dynamic":
        projections = [DynamicProjection(in_channels, num_classes, proto_dim=proto_dim) for in_channels in feature_channels]
        return PerLevelProjectionHead(projections, output_strides=output_strides)

    if projection_type == "dynamic_gic":
        projections = [DynamicProjectionGIC(in_channels, num_classes, proto_dim=proto_dim) for in_channels in feature_channels]
        return PerLevelProjectionHead(projections, output_strides=output_strides)

    if projection_type in {"cross_scale_attention", "attention_fusion"}:
        return CrossScaleAttentionProjection(
            input_channels=feature_channels,
            num_classes=num_classes,
            ref_stride=min(output_strides),
            hidden_channels=hidden_channels,
        )

    if projection_type in {"multiscale_fusion", "many_to_one", "fused"}:
        return MultiScaleFusionProjection(
            input_channels=feature_channels,
            num_classes=num_classes,
            ref_stride=min(output_strides),
            hidden_channels=hidden_channels,
        )

    raise ValueError(f"Unsupported projection type: {projection_type}")



def _ensure_feature_list(features, feature_names: Optional[Sequence[str]] = None):
    if isinstance(features, dict):
        if feature_names is not None:
            return [features[name] for name in feature_names]
        return [features[name] for name in sorted(features.keys())]
    if isinstance(features, (list, tuple)):
        return list(features)
    raise TypeError(f"Unsupported feature container type: {type(features)}")


def _connected_components(mask: np.ndarray) -> List[np.ndarray]:
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D, got {mask.shape}")
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: List[np.ndarray] = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            queue = deque([(y, x)])
            visited[y, x] = True
            coords = []
            while queue:
                cy, cx = queue.popleft()
                coords.append((cy, cx))
                for ny in range(max(0, cy - 1), min(height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(width, cx + 2)):
                        if visited[ny, nx] or not mask[ny, nx]:
                            continue
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            components.append(np.asarray(coords, dtype=np.int32))
    return components


def _generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    x1, y1, x2, y2 = boxes1.unbind(dim=1)
    x1g, y1g, x2g, y2g = boxes2.unbind(dim=1)

    xa = torch.max(x1[:, None], x1g[None, :])
    ya = torch.max(y1[:, None], y1g[None, :])
    xb = torch.min(x2[:, None], x2g[None, :])
    yb = torch.min(y2[:, None], y2g[None, :])

    inter_w = (xb - xa).clamp(min=0)
    inter_h = (yb - ya).clamp(min=0)
    inter = inter_w * inter_h

    area1 = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area2 = (x2g - x1g).clamp(min=0) * (y2g - y1g).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / (union + eps)

    xc1 = torch.min(x1[:, None], x1g[None, :])
    yc1 = torch.min(y1[:, None], y1g[None, :])
    xc2 = torch.max(x2[:, None], x2g[None, :])
    yc2 = torch.max(y2[:, None], y2g[None, :])
    c_area = (xc2 - xc1).clamp(min=0) * (yc2 - yc1).clamp(min=0)

    return iou - (c_area - union) / (c_area + eps)


def _clip_boxes(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    boxes = boxes.clone()
    boxes[:, 0].clamp_(min=0, max=max(width - 1, 0))
    boxes[:, 1].clamp_(min=0, max=max(height - 1, 0))
    boxes[:, 2].clamp_(min=0, max=max(width, 0))
    boxes[:, 3].clamp_(min=0, max=max(height, 0))
    boxes[:, 2] = torch.maximum(boxes[:, 2], boxes[:, 0] + 1.0)
    boxes[:, 3] = torch.maximum(boxes[:, 3], boxes[:, 1] + 1.0)
    return boxes


def _expand_scale_ranges(scale_ranges: Sequence[Sequence[float]], num_levels: int) -> List[Tuple[float, float]]:
    ranges = [(float(r[0]), float(r[1])) for r in scale_ranges]
    if len(ranges) == num_levels:
        return ranges
    if len(ranges) == 1:
        return [ranges[0] for _ in range(num_levels)]
    if len(ranges) > num_levels:
        return ranges[:num_levels]
    while len(ranges) < num_levels:
        lo, hi = ranges[-1]
        next_hi = float("inf") if len(ranges) == num_levels - 1 else hi * 2.0
        ranges.append((hi, next_hi))
    return ranges


def _sanitize_filename(text: str, max_length: int = 80) -> str:
    cleaned = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in text)
    cleaned = cleaned.strip("_")
    return cleaned[:max_length] if cleaned else "debug"


def _colorize_map(map_2d: np.ndarray) -> np.ndarray:
    map_2d = np.asarray(map_2d, dtype=np.float32)
    if map_2d.size == 0:
        map_2d = np.zeros((1, 1), dtype=np.float32)
    map_2d = np.nan_to_num(map_2d, nan=0.0, posinf=1.0, neginf=0.0)
    map_2d = map_2d - map_2d.min()
    max_value = float(map_2d.max())
    if max_value > 0:
        map_2d = map_2d / max_value
    map_uint8 = (map_2d * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(map_uint8, cv2.COLORMAP_JET)


def _to_display_image(image_tensor: torch.Tensor, image_size: Tuple[int, int]) -> np.ndarray:
    height, width = image_size
    image = image_tensor.detach().cpu().float()
    if image.ndim == 2:
        image = image.unsqueeze(0)
    image = image[:, :height, :width]
    image = image.permute(1, 2, 0).numpy()

    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)

    image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    min_value = float(image.min()) if image.size else 0.0
    max_value = float(image.max()) if image.size else 0.0

    if max_value <= 1.0 and min_value >= 0.0:
        image = (image * 255.0).clip(0, 255)
    elif max_value > 255.0 or min_value < 0.0:
        image = image - min_value
        range_value = float(image.max())
        if range_value > 0:
            image = image / range_value
        image = (image * 255.0).clip(0, 255)

    return np.ascontiguousarray(image.astype(np.uint8))


@PROPOSAL_GENERATOR_REGISTRY.register()
class AROD(nn.Module):
    """Scale-aware, class-aware proposal generator based on FPN CAMs."""

    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
        super().__init__()
        self.num_classes = int(cfg.MODEL.CENTERNET.NUM_CLASSES)
        self.in_features = list(cfg.MODEL.CENTERNET.IN_FEATURES)
        self.strides = list(cfg.MODEL.CENTERNET.FPN_STRIDES)
        self.projection_type = str(getattr(cfg.MODEL.CENTERNET, "PROJECTION_TYPE", "standard"))

        self.activation_thresh = float(getattr(cfg.MODEL.CENTERNET, "ACTIVATION_TH", cfg.MODEL.CENTERNET.INFERENCE_TH))
        self.inference_thresh = float(getattr(cfg.MODEL.CENTERNET, "INFERENCE_TH", 0.0001))
        self.min_component_size = int(getattr(cfg.MODEL.CENTERNET, "MIN_COMPONENT_SIZE", 1))
        self.box_l1_weight = float(getattr(cfg.MODEL.CENTERNET, "BOX_L1_WEIGHT", 1.0))
        self.box_giou_weight = float(getattr(cfg.MODEL.CENTERNET, "BOX_GIOU_WEIGHT", 1.0))
        self.cls_loss_weight = float(getattr(cfg.MODEL.CENTERNET, "CLS_LOSS_WEIGHT", 1.0))

        self.pre_nms_topk_train = int(cfg.MODEL.CENTERNET.PRE_NMS_TOPK_TRAIN)
        self.pre_nms_topk_test = int(cfg.MODEL.CENTERNET.PRE_NMS_TOPK_TEST)
        self.post_nms_topk_train = int(cfg.MODEL.CENTERNET.POST_NMS_TOPK_TRAIN)
        self.post_nms_topk_test = int(cfg.MODEL.CENTERNET.POST_NMS_TOPK_TEST)
        self.nms_thresh_train = float(cfg.MODEL.CENTERNET.NMS_TH_TRAIN)
        self.nms_thresh_test = float(cfg.MODEL.CENTERNET.NMS_TH_TEST)
        self.debug = bool(getattr(cfg, "RUN_DEBUG", getattr(cfg, "DEBUG", False)))
        self.output_dir = cfg.OUTPUT_DIR
        self._debug_batch_counter = 0
        self.use_containment_loss = bool(getattr(cfg.MODEL.CENTERNET, "USE_CONTAINMENT_LOSS", False))
        self.use_spread_loss = bool(getattr(cfg.MODEL.CENTERNET, "USE_SPREAD_LOSS", False))

        self.projection = build_projection(
            input_shape=input_shape,
            in_features=self.in_features,
            num_classes=self.num_classes,
            projection_type=self.projection_type,
            proto_dim=int(getattr(cfg.MODEL.CENTERNET, "PROJECTION_PROTO_DIM", 128)),
            hidden_channels=int(getattr(cfg.MODEL.CENTERNET, "PROJECTION_HIDDEN_CHANNELS", 256)),
            output_strides=self.strides,
        )
        self.output_strides = list(getattr(self.projection, "output_strides", self.strides))
        self.projection_levels = int(getattr(self.projection, "num_outputs", len(self.output_strides)))
        self.scale_ranges = _expand_scale_ranges(cfg.MODEL.CENTERNET.SOI, self.projection_levels)

        self.bg_class_id = self.num_classes

    def _build_debug_gt_maps(self, level_logits, gt_instances):
        '''For Debugging'''
        gt_maps = []
        scale_ranges = torch.tensor(
            self.scale_ranges,
            device=level_logits[0].device,
            dtype=level_logits[0].dtype,
        )
        low_ranges = scale_ranges[:, 0]
        high_ranges = scale_ranges[:, 1]

        for image_idx, instances in enumerate(gt_instances):
            per_level_maps = [
                level_logits[level_idx][image_idx].new_zeros(level_logits[level_idx][image_idx].shape)
                for level_idx in range(len(level_logits))
            ]
            if instances is None or len(instances) == 0:
                gt_maps.append(per_level_maps)
                continue

            boxes = instances.gt_boxes.tensor.to(level_logits[0].device)
            labels = instances.gt_classes.to(level_logits[0].device)
            sizes = torch.sqrt(instances.gt_boxes.area().to(level_logits[0].device).clamp(min=0))

            level_mask = (sizes[:, None] >= low_ranges[None, :]) & (
                (sizes[:, None] < high_ranges[None, :]) | torch.isinf(high_ranges[None, :])
            )
            level_indices = level_mask.float().argmax(dim=1)

            for box, label, level_index in zip(boxes, labels, level_indices):
                class_id = int(label.item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue

                level_index = int(level_index.item())
                stride = float(self.output_strides[level_index])
                _, height, width = per_level_maps[level_index].shape

                x0 = torch.clamp(torch.floor(box[0] / stride).long(), 0, width - 1)
                y0 = torch.clamp(torch.floor(box[1] / stride).long(), 0, height - 1)
                x1 = torch.clamp(torch.ceil(box[2] / stride).long(), x0 + 1, width)
                y1 = torch.clamp(torch.ceil(box[3] / stride).long(), y0 + 1, height)
                per_level_maps[level_index][class_id, y0:y1, x0:x1] = 1.0

            gt_maps.append(per_level_maps)

        return gt_maps

    def _make_mosaic(self, maps_per_level, title: str, row_labels: List[str], col_labels: List[str], max_tile_side: int = 256):
        '''For Debugging'''
        if len(maps_per_level) == 0:
            return np.zeros((1, 1, 3), dtype=np.uint8)

        num_rows = len(maps_per_level)
        num_cols = len(maps_per_level[0]) if num_rows > 0 else 0
        tile_h, tile_w = maps_per_level[0][0].shape[:2]
        scale = min(1.0, max_tile_side / float(max(tile_h, tile_w)))
        tile_h = max(1, int(round(tile_h * scale)))
        tile_w = max(1, int(round(tile_w * scale)))

        header_h = 56
        header_w = 90
        canvas = np.zeros((header_h + num_rows * tile_h, header_w + num_cols * tile_w, 3), dtype=np.uint8)

        cv2.putText(
            canvas,
            title,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        for col_idx, col_label in enumerate(col_labels):
            x = header_w + col_idx * tile_w + 4
            cv2.putText(
                canvas,
                col_label,
                (x, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        for row_idx, row_label in enumerate(row_labels):
            y = header_h + row_idx * tile_h + max(tile_h // 2, 14)
            cv2.putText(
                canvas,
                row_label,
                (6, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

        for row_idx in range(num_rows):
            for col_idx in range(num_cols):
                tile = maps_per_level[row_idx][col_idx]
                tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
                tile = _colorize_map(tile)
                y0 = header_h + row_idx * tile_h
                x0 = header_w + col_idx * tile_w
                canvas[y0:y0 + tile_h, x0:x0 + tile_w] = tile
                cv2.rectangle(
                    canvas,
                    (x0, y0),
                    (x0 + tile_w - 1, y0 + tile_h - 1),
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return canvas

    def _save_debug_visualization(self, images, level_logits, gt_instances, losses, debug_overlays=None):
        '''For Debugging'''
        if not self.debug:
            return
        if not comm.is_main_process():
            return

        debug_dir = os.path.join(self.output_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)

        try:
            iter_idx = int(get_event_storage().iter)
        except Exception:
            iter_idx = -1

        loss_text = " | ".join(
            f"{name}={float(value.detach().cpu().item()):.4f}"
            for name, value in losses.items()
            if torch.is_tensor(value)
        )
        if not loss_text:
            loss_text = "no_losses"

        gt_maps = self._build_debug_gt_maps(level_logits, gt_instances)
        row_labels = [f"C{class_id}" for class_id in range(self.num_classes)]
        col_labels = [f"L{level_idx}" for level_idx in range(len(level_logits))]

        for image_idx, image_size in enumerate(images.image_sizes):
            pred_maps = []
            gt_maps_image = []
            for class_id in range(self.num_classes):
                pred_row = []
                gt_row = []
                for level_idx in range(len(level_logits)):
                    pred_map = level_logits[level_idx][image_idx, class_id].detach().sigmoid().cpu().numpy()
                    gt_map = gt_maps[image_idx][level_idx][class_id].detach().cpu().numpy()
                    pred_row.append(pred_map)
                    gt_row.append(gt_map)
                pred_maps.append(pred_row)
                gt_maps_image.append(gt_row)

            image_tag = f"iter_{iter_idx:07d}_batch_{self._debug_batch_counter:07d}_img_{image_idx:02d}"
            title_pred = f"PRED {image_tag} | {image_size[0]}x{image_size[1]} | {loss_text}"
            title_gt = f"GT   {image_tag} | {image_size[0]}x{image_size[1]} | {loss_text}"

            pred_canvas = self._make_mosaic(pred_maps, title_pred, row_labels, col_labels)
            gt_canvas = self._make_mosaic(gt_maps_image, title_gt, row_labels, col_labels)
            stacked_canvas = np.concatenate([pred_canvas, gt_canvas], axis=0)

            cv2.imwrite(
                os.path.join(debug_dir, f"{_sanitize_filename(image_tag)}_maps_stacked.jpg"),
                stacked_canvas,
            )

            # if debug_overlays is None or image_idx >= len(debug_overlays):
            #     continue

            # overlay = _to_display_image(images.tensor[image_idx], image_size)

            # gt_color = (80, 220, 120)
            # scaled_color = (80, 180, 255)

            # for record in debug_overlays[image_idx]:
            #     gt_box = record["gt_box"].detach().cpu().numpy().astype(np.float32)
            #     scaled_box = record["scaled_box"].detach().cpu().numpy().astype(np.float32)

            #     gt_box = _clip_boxes(torch.from_numpy(gt_box[None, :]), image_size)[0].numpy()
            #     scaled_box = _clip_boxes(torch.from_numpy(scaled_box[None, :]), image_size)[0].numpy()

            #     gt_pt1 = (int(round(gt_box[0])), int(round(gt_box[1])))
            #     gt_pt2 = (int(round(gt_box[2])), int(round(gt_box[3])))
            #     scaled_pt1 = (int(round(scaled_box[0])), int(round(scaled_box[1])))
            #     scaled_pt2 = (int(round(scaled_box[2])), int(round(scaled_box[3])))

            #     cv2.rectangle(overlay, gt_pt1, gt_pt2, gt_color, 2, cv2.LINE_AA)
            #     cv2.rectangle(overlay, scaled_pt1, scaled_pt2, scaled_color, 2, cv2.LINE_AA)
            #     cv2.putText(
            #         overlay,
            #         f"gt:{record['class_id']}",
            #         (gt_pt1[0], max(0, gt_pt1[1] - 4)),
            #         cv2.FONT_HERSHEY_SIMPLEX,
            #         0.42,
            #         gt_color,
            #         1,
            #         cv2.LINE_AA,
            #     )
            #     cv2.putText(
            #         overlay,
            #         f"scaled:{record['class_id']}",
            #         (scaled_pt1[0], max(0, scaled_pt1[1] - 4)),
            #         cv2.FONT_HERSHEY_SIMPLEX,
            #         0.42,
            #         scaled_color,
            #         1,
            #         cv2.LINE_AA,
            #     )

            # cv2.imwrite(
            #     os.path.join(debug_dir, f"{_sanitize_filename(image_tag)}_image_gt_scaled_boxes.jpg"),
            #     overlay,
            # )
            break

        self._debug_batch_counter += 1

    def _feature_maps(self, features):
        feature_maps = _ensure_feature_list(features, self.in_features)
        if len(feature_maps) != len(self.in_features):
            raise ValueError(f"Expected {len(self.in_features)} FPN levels, got {len(feature_maps)}")
        return feature_maps

    def _assign_scale(self, size: float) -> int:
        for level, (low, high) in enumerate(self.scale_ranges):
            upper_ok = size <= high if level == len(self.scale_ranges) - 1 else size < high
            if size >= low and upper_ok:
                return level
        if size < self.scale_ranges[0][0]:
            return 0
        return len(self.scale_ranges) - 1

    def _build_gt_by_scale_and_class(self, gt_instances):
        batch_targets = []
        for instances in gt_instances:
            per_level = [[list() for _ in range(self.num_classes)] for _ in range(self.projection_levels)]
            if instances is None or len(instances) == 0:
                batch_targets.append(per_level)
                continue

            boxes = instances.gt_boxes.tensor
            labels = instances.gt_classes
            sizes = torch.sqrt(instances.gt_boxes.area().clamp(min=0))

            for box, label, size in zip(boxes, labels, sizes):
                class_id = int(label.item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue
                level = self._assign_scale(float(size.item()))
                per_level[level][class_id].append(box.detach())
            batch_targets.append(per_level)
        return batch_targets

    def _empty_instances(self, image_size: Tuple[int, int]):
        device = next(self.projection.parameters()).device
        instances = Instances(image_size)
        empty_boxes = Boxes(torch.zeros((0, 4), device=device))
        instances.pred_boxes = empty_boxes
        instances.scores = torch.zeros((0,), device=device)
        instances.pred_classes = torch.zeros((0,), dtype=torch.long, device=device)
        instances.proposal_boxes = empty_boxes
        instances.objectness_logits = torch.zeros((0,), device=device)
        return instances

    def _pool_logits_for_box(self, level_logits: torch.Tensor, box_xyxy: torch.Tensor, stride: int) -> torch.Tensor:
        channels, height, width = level_logits.shape
        x1, y1, x2, y2 = box_xyxy.tolist()
        x0 = max(0, min(width - 1, int(math.floor(x1 / stride))))
        y0 = max(0, min(height - 1, int(math.floor(y1 / stride))))
        x1i = max(x0 + 1, min(width, int(math.ceil(x2 / stride))))
        y1i = max(y0 + 1, min(height, int(math.ceil(y2 / stride))))
        region = level_logits[:, y0:y1i, x0:x1i]
        if region.numel() == 0:
            return level_logits.new_zeros((channels,))
        return region.mean(dim=(1, 2))

    def _connected_component_boxes(
        self,
        level_logits: torch.Tensor,
        image_size: Tuple[int, int],
        level_index: int,
        threshold: float,
    ) -> List[dict]:
        stride = int(self.output_strides[level_index])
        class_probs = level_logits.sigmoid().detach().cpu().numpy()
        detections = []

        for class_id in range(class_probs.shape[0]):
            class_detections = []
            mask = class_probs[class_id] >= threshold
            components = _connected_components(mask)
            for coords in components:
                if coords.shape[0] < self.min_component_size:
                    continue
                ys = coords[:, 0]
                xs = coords[:, 1]
                x0 = float(xs.min() * stride)
                y0 = float(ys.min() * stride)
                x1 = float((xs.max() + 1) * stride)
                y1 = float((ys.max() + 1) * stride)
                bbox = torch.tensor([x0, y0, x1, y1], device=level_logits.device, dtype=level_logits.dtype)
                bbox = _clip_boxes(bbox[None, :], image_size)[0]
                pooled_logits = self._pool_logits_for_box(level_logits, bbox, stride)
                class_logits = torch.cat([pooled_logits, pooled_logits.new_zeros(1)], dim=0)
                class_probs_box = F.softmax(class_logits, dim=0)
                score = float(class_probs_box[class_id].item())
                class_detections.append(
                    {
                        "bbox": bbox,
                        "class_id": class_id,
                        "score": score,
                        "class_logits": pooled_logits,
                        "level": level_index,
                    }
                )

            flat_index = int(class_probs[class_id].argmax())
            peak_y, peak_x = divmod(flat_index, class_probs.shape[-1])
            radius = max(1, int(round(stride * 1.5)))
            x0 = float(max(0, peak_x * stride - radius))
            y0 = float(max(0, peak_y * stride - radius))
            x1 = float(min(image_size[1], (peak_x + 1) * stride + radius))
            y1 = float(min(image_size[0], (peak_y + 1) * stride + radius))
            bbox = torch.tensor([x0, y0, x1, y1], device=level_logits.device, dtype=level_logits.dtype)
            bbox = _clip_boxes(bbox[None, :], image_size)[0]
            pooled_logits = self._pool_logits_for_box(level_logits, bbox, stride)
            score = float(torch.sigmoid(level_logits[class_id].reshape(-1)[flat_index]).item())
            class_detections.append(
                {
                    "bbox": bbox,
                    "class_id": class_id,
                    "score": score,
                    "class_logits": pooled_logits,
                    "level": level_index,
                }
            )

            detections.extend(class_detections)

        detections.sort(key=lambda item: item["score"], reverse=True)
        topk = self.pre_nms_topk_train if self.training else self.pre_nms_topk_test
        if topk > 0:
            detections = detections[:topk]
        return detections

    def generate_boxes_from_activation_map(self, level_logits: torch.Tensor, image_size: Tuple[int, int], level_index: int):
        threshold = self.activation_thresh if self.training else self.inference_thresh
        return self._connected_component_boxes(level_logits, image_size, level_index, threshold)

    def _match_boxes(self, pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> List[Tuple[int, int, float]]:
        if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
            return []
        ious = pairwise_iou(Boxes(pred_boxes), Boxes(gt_boxes))
        used_preds = torch.zeros((ious.shape[0],), dtype=torch.bool, device=ious.device)
        used_gts = torch.zeros((ious.shape[1],), dtype=torch.bool, device=ious.device)
        matches = []
        while True:
            masked = ious.masked_fill(used_preds[:, None] | used_gts[None, :], -1.0)
            max_iou, flat_index = masked.reshape(-1).max(dim=0)
            if float(max_iou.item()) <= 0:
                break
            pred_idx = int((flat_index // ious.shape[1]).item())
            gt_idx = int((flat_index % ious.shape[1]).item())
            used_preds[pred_idx] = True
            used_gts[gt_idx] = True
            matches.append((pred_idx, gt_idx, float(max_iou.item())))
        return matches

    def _build_instances(self, image_size: Tuple[int, int], detections: List[dict]):
        if len(detections) == 0:
            device = next(self.projection.parameters()).device
            instances = Instances(image_size)
            empty_boxes = Boxes(torch.zeros((0, 4), device=device))
            instances.pred_boxes = empty_boxes
            instances.scores = torch.zeros((0,), device=device)
            instances.pred_classes = torch.zeros((0,), dtype=torch.long, device=device)
            instances.proposal_boxes = empty_boxes
            instances.objectness_logits = torch.zeros((0,), device=device)
            return instances

        boxes = torch.stack([d["bbox"] for d in detections], dim=0)
        scores = torch.tensor([d["score"] for d in detections], device=boxes.device, dtype=boxes.dtype)
        classes = torch.tensor([d["class_id"] for d in detections], device=boxes.device, dtype=torch.long)

        from detectron2.layers import batched_nms

        nms_thresh = self.nms_thresh_train if self.training else self.nms_thresh_test
        keep = batched_nms(boxes, scores, classes, nms_thresh)
        post_nms_topk = self.post_nms_topk_train if self.training else self.post_nms_topk_test
        if post_nms_topk > 0:
            keep = keep[:post_nms_topk]

        boxes = boxes[keep]
        scores = scores[keep]
        classes = classes[keep]

        instances = Instances(image_size)
        instances.pred_boxes = Boxes(boxes)
        instances.scores = scores
        instances.pred_classes = classes
        instances.proposal_boxes = Boxes(boxes.clone())
        instances.objectness_logits = scores.clone()
        return instances

    def _collect_inference_detections(self, level_logits_per_level, image_size):
        detections = []
        for level_index, level_logits in enumerate(level_logits_per_level):
            level_detections = self.generate_boxes_from_activation_map(level_logits, image_size, level_index)
            detections.extend(level_detections)
        return detections

    def _compute_losses(self, proposals_per_image, gt_by_scale_and_class):
        device = None
        cls_losses = []
        giou_losses = []
        l1_losses = []

        for image_idx, image_proposals in enumerate(proposals_per_image):
            for level_index, per_class_proposals in enumerate(image_proposals):
                for class_id, records in enumerate(per_class_proposals):
                    gt_boxes_list = gt_by_scale_and_class[image_idx][level_index][class_id]
                    if len(records) == 0 and len(gt_boxes_list) == 0:
                        continue

                    if len(records) > 0:
                        if device is None:
                            device = records[0]["bbox"].device
                        pred_boxes = torch.stack([r["bbox"] for r in records], dim=0)
                        pred_logits = torch.stack([r["class_logits"] for r in records], dim=0)
                        bg_logits = pred_logits.new_zeros((pred_logits.shape[0], 1))
                        all_logits = torch.cat([pred_logits, bg_logits], dim=1)
                    else:
                        pred_boxes = gt_boxes_list[0].new_zeros((0, 4)) if len(gt_boxes_list) > 0 else torch.zeros((0, 4))
                        all_logits = None

                    if len(gt_boxes_list) > 0:
                        gt_device = pred_boxes.device if pred_boxes.numel() else gt_boxes_list[0].device
                        gt_boxes = torch.stack([g.to(gt_device) for g in gt_boxes_list], dim=0)
                    else:
                        gt_boxes = pred_boxes.new_zeros((0, 4))

                    matches = self._match_boxes(pred_boxes, gt_boxes)
                    matched_pred = {pred_idx for pred_idx, _, _ in matches}

                    if all_logits is not None and all_logits.numel() > 0:
                        targets = torch.full((all_logits.shape[0],), self.bg_class_id, device=all_logits.device, dtype=torch.long)
                        for pred_idx, gt_idx, _ in matches:
                            targets[pred_idx] = class_id
                        cls_losses.append(F.cross_entropy(all_logits, targets, reduction="mean") * self.cls_loss_weight)

                    if len(matches) > 0:
                        matched_pred_boxes = torch.stack([pred_boxes[pred_idx] for pred_idx, _, _ in matches], dim=0)
                        matched_gt_boxes = torch.stack([gt_boxes[gt_idx] for _, gt_idx, _ in matches], dim=0)
                        giou = _generalized_box_iou(matched_pred_boxes, matched_gt_boxes)
                        giou_losses.append((1.0 - torch.diag(giou)).mean() * self.box_giou_weight)
                        if self.box_l1_weight > 0:
                            l1_losses.append(F.l1_loss(matched_pred_boxes, matched_gt_boxes, reduction="mean") * self.box_l1_weight)

                    if all_logits is not None and all_logits.shape[0] > len(matches):
                        unmatched = [idx for idx in range(all_logits.shape[0]) if idx not in matched_pred]
                        if len(unmatched) > 0:
                            cls_losses.append(
                                F.cross_entropy(
                                    all_logits[unmatched],
                                    torch.full((len(unmatched),), self.bg_class_id, device=all_logits.device, dtype=torch.long),
                                    reduction="mean",
                                ) * self.cls_loss_weight
                            )

        if len(cls_losses) == 0:
            zero = torch.tensor(0.0, device=device if device is not None else torch.device("cpu"))
            return {"loss_cls": zero, "loss_giou": zero, "loss_l1": zero}

        return {
            "loss_cls": torch.stack(cls_losses).mean(),
            "loss_giou": torch.stack(giou_losses).mean() if len(giou_losses) else cls_losses[0].new_tensor(0.0),
            "loss_l1": torch.stack(l1_losses).mean() if len(l1_losses) else cls_losses[0].new_tensor(0.0),
        }

    def _forward_single_image(self, level_logits_per_level, image_size):
        raw_detections = self._collect_inference_detections(level_logits_per_level, image_size)
        instances = self._build_instances(image_size, raw_detections)
        return instances, raw_detections


    def save_target_maps_grid(target_maps, output_dir, images):
        """
        target_maps: list of tensors, each [B, 1, H, W]
        Saves a B x num_scales grid image.
        """
        debug_dir = os.path.join(output_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)

        B = target_maps[0].shape[0]
        H0, W0 = target_maps[0].shape[-2:]

        # Resize all scales to the largest resolution
        resized = [
            torch.nn.functional.interpolate(
                t.float(), size=(H0, W0), mode="nearest"
            ).squeeze(1)  # [B, H0, W0]
            for t in target_maps
        ]

        rows = []
        for b in range(B):
            cols = []
            for s in range(len(resized)):
                # img = resized[s][b].cpu().numpy()
                # img = (img * 255).clip(0, 255).astype(np.uint8)
                # img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                # cols.append(img)
                img = images.tensor[b].permute(1, 2, 0).cpu().numpy()

                # normalize image for visualization
                img = img - img.min()
                img = img / max(img.max(), 1e-6)
                img = (img * 255).astype(np.uint8)

                heat = resized[s][b].cpu().numpy()
                heat = (heat * 255).clip(0, 255).astype(np.uint8)
                heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

                heat = cv2.resize(
                    heat,
                    (img.shape[1], img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

                overlay = cv2.addWeighted(img, 0.6, heat, 0.4, 0)
                cols.append(overlay)
            rows.append(np.concatenate(cols, axis=1))

        grid = np.concatenate(rows, axis=0)

        cv2.imwrite(
            os.path.join(debug_dir, "target_maps_grid.png"),
            grid,
        )

    def _compute_training_losses(self, images, level_logits, gt_instances):
        device = level_logits[0].device
        target_maps = [logits.new_zeros(logits.shape) for logits in level_logits]
        box_l1_losses = []
        box_giou_losses = []
        debug_overlays = [[] for _ in gt_instances] if self.debug else None

        scale_ranges = torch.tensor(self.scale_ranges, device=device, dtype=level_logits[0].dtype)
        low_ranges = scale_ranges[:, 0]
        high_ranges = scale_ranges[:, 1]

        for image_idx, instances in enumerate(gt_instances):
            if instances is None or len(instances) == 0:
                continue

            boxes = instances.gt_boxes.tensor.to(device)
            labels = instances.gt_classes.to(device)
            #FIXME wrt CVLR: This assumes roughly square boxes, which may not hold for all datasets. Consider using max(box_w, box_h) or a more sophisticated approach.
            sizes = torch.sqrt(instances.gt_boxes.area().to(device).clamp(min=0))
            image_height, image_width = images.image_sizes[image_idx]
            image_scale = boxes.new_tensor([image_width, image_height, image_width, image_height])

            level_mask = (sizes[:, None] >= low_ranges[None, :]) & (
                (sizes[:, None] < high_ranges[None, :]) | torch.isinf(high_ranges[None, :])
            )
            level_indices = level_mask.float().argmax(dim=1)

            for obj_idx in range(boxes.shape[0]):
                class_id = int(labels[obj_idx].item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue

                level_index = int(level_indices[obj_idx].item())
                stride = float(self.output_strides[level_index])
                _, height, width = level_logits[level_index][image_idx].shape
                box = boxes[obj_idx]
                #FIXME wrt CVLR: Make sure that the stride-based scaling is correct
                x0 = torch.clamp(torch.floor(box[0] / stride).long(), 0, width - 1)
                y0 = torch.clamp(torch.floor(box[1] / stride).long(), 0, height - 1)
                x1 = torch.clamp(torch.ceil(box[2] / stride).long(), x0 + 1, width)
                y1 = torch.clamp(torch.ceil(box[3] / stride).long(), y0 + 1, height)

                target_maps[level_index][image_idx, class_id, y0:y1, x0:x1] = 1.0

        #         if debug_overlays is not None:
        #             debug_overlays[image_idx].append(
        #                 {
        #                     "class_id": class_id,
        #                     "gt_box": box.detach().cpu(),
        #                     "scaled_box": torch.tensor(
        #                         [
        #                             float(x0.item()) * stride,
        #                             float(y0.item()) * stride,
        #                             float(x1.item()) * stride,
        #                             float(y1.item()) * stride,
        #                         ],
        #                         dtype=box.dtype,
        #                     ),
        #                 }
        #             )

        #         logits = level_logits[level_index][image_idx, class_id]
        #         probs = logits.sigmoid()[y0:y1, x0:x1]
        #         prob_sum = probs.sum().clamp(min=1e-6)

        #         grid_y = (torch.arange(y0, y1, device=device, dtype=box.dtype) + 0.5) * stride
        #         grid_x = (torch.arange(x0, x1, device=device, dtype=box.dtype) + 0.5) * stride
        #         yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        #         weights = probs / prob_sum

        #         pred_cx = (weights * xx).sum()
        #         pred_cy = (weights * yy).sum()
        #         var_x = (weights * (xx - pred_cx).pow(2)).sum().clamp(min=1e-6)
        #         var_y = (weights * (yy - pred_cy).pow(2)).sum().clamp(min=1e-6)
        #         pred_w = torch.sqrt(var_x * 12.0)
        #         pred_h = torch.sqrt(var_y * 12.0)

        #         pred_box = torch.stack([
        #             pred_cx - 0.5 * pred_w,
        #             pred_cy - 0.5 * pred_h,
        #             pred_cx + 0.5 * pred_w,
        #             pred_cy + 0.5 * pred_h,
        #         ])

        #         pred_box_norm = pred_box / image_scale
        #         box_norm = box / image_scale

        #         box_l1_losses.append(F.smooth_l1_loss(pred_box_norm, box_norm, reduction="mean"))
        #         box_giou_losses.append(1.0 - _generalized_box_iou(pred_box.unsqueeze(0), box.unsqueeze(0))[0, 0])

        # cls_losses = [
        #     F.binary_cross_entropy_with_logits(logits, target_maps[level_index], reduction="mean")
        #     for level_index, logits in enumerate(level_logits)
        # ]

        zero = level_logits[0].new_tensor(0.0)
        # losses = {
        #     "loss_cls": torch.stack(cls_losses).mean() if len(cls_losses) else zero,
        #     "loss_giou": torch.stack(box_giou_losses).mean() if len(box_giou_losses) else zero,
        #     "loss_l1": torch.stack(box_l1_losses).mean() if len(box_l1_losses) else zero,
        # }
        losses = {}
        if self.use_containment_loss:
            # print([
            #     (target_maps[level_index].shape, level_logits[level_index].shape)
            #     for level_index in range(len(level_logits))
            # ])
            # [(torch.Size([8, 1, 72, 88]), torch.Size([8, 1, 72, 88])), (torch.Size([8, 1, 36, 44]), torch.Size([8, 1, 36, 44])), (torch.Size([8, 1, 18, 22]), torch.Size([8, 1, 18, 22])), (torch.Size([8, 1, 9, 11]), torch.Size([8, 1, 9, 11])), (torch.Size([8, 1, 5, 6]), torch.Size([8, 1, 5, 6]))]
            # save_target_maps_grid(target_maps, self.output_dir, images)
            containment_losses = [
                containment_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid")
                for level_index in range(len(level_logits))
            ]
            losses["loss_containment"] = (
                torch.stack(containment_losses).mean() if len(containment_losses) else zero
            )

        if self.use_spread_loss:
            spread_losses = [
                spread_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid")
                for level_index in range(len(level_logits))
            ]
            losses["loss_spread"] = torch.stack(spread_losses).mean() if len(spread_losses) else zero

        if self.debug:
            self._debug_overlays = debug_overlays

        return losses

    def forward(self, images, features, gt_instances):
        feature_maps = self._feature_maps(features)
        level_logits = self.projection(feature_maps)

        if self.training and gt_instances is not None:
            losses = self._compute_training_losses(images, level_logits, gt_instances)
            if self.debug:
                self._save_debug_visualization(
                    images,
                    level_logits,
                    gt_instances,
                    losses,
                    getattr(self, "_debug_overlays", None),
                )

            proposals = [self._empty_instances(image_size) for image_size in images.image_sizes]
            return proposals, losses

        #FIXME wrt CVLR: I guess the inference flow is different form the training flow. Especially the box generation. Refer _compute_training_losses() for more comparison.
        proposals = []
        for image_idx, image_size in enumerate(images.image_sizes):
            per_image_level_logits = [lvl_logits[image_idx] for lvl_logits in level_logits]
            instances, _ = self._forward_single_image(per_image_level_logits, image_size)
            proposals.append(instances)

        if gt_instances is None:
            return proposals, {}

        losses = self._compute_training_losses(images, level_logits, gt_instances)

        return proposals, losses
