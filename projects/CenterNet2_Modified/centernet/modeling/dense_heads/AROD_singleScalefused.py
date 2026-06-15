'''This version has single fused feature map implemenetation'''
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
from projects.CenterNet2_Modified.utils.activation_regulation_loss import containment_loss, spread_loss, activation_mass_loss

__all__ = ["AROD"]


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


# ----------------------------
# Utility init
# ----------------------------
def _init_projection_conv(projection: nn.Conv2d, prior_prob: Optional[float] = None):
    nn.init.normal_(projection.weight, std=0.01)
    if projection.bias is not None:
        if prior_prob is None:
            prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(projection.bias, bias_value)

# ----------------------------
# Baseline Standard Projection
# ----------------------------
class PerLevelProjectionHead(nn.Module):

    def __init__(
        self,
        projections: Sequence[nn.Module],
        output_strides: Sequence[int],
    ):
        super().__init__()
        self.projections = nn.ModuleList(projections)
        self.output_strides = list(output_strides)

    def forward(self, features):
        feature_maps = _ensure_feature_list(features)

        if len(feature_maps) != len(self.projections):
            raise ValueError(
                f"Expected {len(self.projections)} feature maps, got {len(feature_maps)}"
            )

        return [proj(f) for (proj, f) in zip(self.projections, feature_maps)]


class CrossScaleFusionHead(nn.Module):
    """
    Produces a single class activation map by fusing all FPN levels.
    Output: (B, num_classes, H, W)
    """

    def __init__(
        self,
        in_channels_list,
        num_classes,
        use_3x3=False
    ):
        # in_channels_list = in_channels_list[0:1]
        super().__init__()
        self.num_levels = len(in_channels_list)
        self.projections = nn.ModuleList()
        self.output_strides = [1]
        self.num_outputs = 1

        for in_ch in in_channels_list:

            layers = []

            if use_3x3:
                layers.append(nn.Conv2d(in_ch, in_ch, 3, padding=1))
                layers.append(nn.ReLU(inplace=True))

            layers.append(nn.Conv2d(in_ch, num_classes, 1))

            self.projections.append(nn.Sequential(*layers))

        # learnable fusion over scales
        self.fusion_weights = nn.Parameter(torch.ones(self.num_levels))

    def forward(self, features):

        feature_maps = _ensure_feature_list(features)

        target_size = feature_maps[0].shape[-2:]  # highest resolution (usually P2)

        fused = 0

        weights = torch.softmax(self.fusion_weights, dim=0)

        for i, (feat, proj) in enumerate(zip(feature_maps, self.projections)):

            x = proj(feat)  # (B,C,Hi,Wi)

            x = F.interpolate(
                x,
                size=target_size,
                mode="bilinear",
                align_corners=False
            )

            fused = fused + weights[i] * x

        return fused

def build_projection(
    input_shape: Dict,
    in_features: Sequence[str],
    num_classes: int,
    projection_type: str = "standard",
    proto_dim: int = 128,
    hidden_channels: int = 256,
    output_strides: Optional[Sequence[int]] = None,
    use_3x3: bool = False,
):
    feature_channels = [
        int(input_shape[n].channels)
        for n in in_features
    ]

    if output_strides is None:
        output_strides = [
            int(getattr(input_shape[n], "stride", 1) or 1)
            for n in in_features
        ]

    projection_type = projection_type.lower()

    # --------------------------------------------------
    # NEW: Cross-scale fusion head
    # --------------------------------------------------
    if projection_type == "cross_scale_fusion":

        return CrossScaleFusionHead(
            in_channels_list=feature_channels,
            num_classes=num_classes,
            use_3x3=use_3x3,
        )

    # --------------------------------------------------
    # Existing per-level heads
    # --------------------------------------------------
    projections = []

    for in_channels in feature_channels:

        if projection_type == "standard":

            conv = nn.Conv2d(
                in_channels,
                num_classes,
                kernel_size=1,
            )

            _init_projection_conv(conv)

            projections.append(conv)

        else:
            raise ValueError(
                f"Unknown projection type: {projection_type}"
            )

    return PerLevelProjectionHead(
        projections,
        output_strides
    )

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

    def _compute_training_losses(self, images, level_logits, gt_instances):
        is_fused = not isinstance(level_logits, (list, tuple))
        device = level_logits[0].device
        
        if is_fused:
            target_maps = level_logits.new_zeros(level_logits.shape)
        else:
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
            if not is_fused:
                level_mask = (sizes[:, None] >= low_ranges[None, :]) & (
                    (sizes[:, None] < high_ranges[None, :]) | torch.isinf(high_ranges[None, :])
                )
                level_indices = level_mask.float().argmax(dim=1)

            for obj_idx in range(boxes.shape[0]):
                class_id = int(labels[obj_idx].item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue
                if is_fused:
                    level_index = 0
                    _, height, width = level_logits[image_idx].shape
                    stride_x = image_width / width
                    stride_y = image_height / height
                else:
                    level_index = int(level_indices[obj_idx].item())
                    stride = float(self.output_strides[level_index])
                    _, height, width = level_logits[level_index][image_idx].shape
                box = boxes[obj_idx]
                #FIXME wrt CVLR: Make sure that the stride-based scaling is correct
                if is_fused:
                    x0 = torch.clamp(torch.floor(box[0] / stride_x).long(),0,width - 1)
                    y0 = torch.clamp(torch.floor(box[1] / stride_y).long(),0,height - 1)
                    x1 = torch.clamp(torch.ceil(box[2] / stride_x).long(),x0 + 1,width)
                    y1 = torch.clamp(torch.ceil(box[3] / stride_y).long(),y0 + 1,height)
                    target_maps[image_idx, class_id, y0:y1, x0:x1] = 1.0
                else:
                    x0 = torch.clamp(torch.floor(box[0] / stride).long(), 0, width - 1)
                    y0 = torch.clamp(torch.floor(box[1] / stride).long(), 0, height - 1)
                    x1 = torch.clamp(torch.ceil(box[2] / stride).long(), x0 + 1, width)
                    y1 = torch.clamp(torch.ceil(box[3] / stride).long(), y0 + 1, height)
                    target_maps[level_index][image_idx, class_id, y0:y1, x0:x1] = 1.0

        zero = level_logits[0].new_tensor(0.0)

        losses = {}
        if self.use_containment_loss:
            if is_fused:
                losses["loss_containment"] = containment_loss(target_maps,level_logits,activation="sigmoid",debug=self.output_dir+"/debug/", quantile =0.2, weight=1.0)
            else:
                containment_losses = [
                    containment_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid")
                    for level_index in range(len(level_logits))
                ]
                losses["loss_containment"] = (
                    torch.stack(containment_losses).mean() if len(containment_losses) else zero
                )

        if self.use_spread_loss:
            if is_fused:
                losses["loss_spread"] = spread_loss(target_maps,level_logits,activation="sigmoid", quantile=0.2, weight=1.0)
            else:
                spread_losses = [
                    spread_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid")
                    for level_index in range(len(level_logits))
                ]
                losses["loss_spread"] = torch.stack(spread_losses).mean() if len(spread_losses) else zero

        # losses["loss_activation_mass"] = activation_mass_loss(target_maps, level_logits)

        return losses


    def forward(self, images, features, gt_instances):
        feature_maps = self._feature_maps(features)
        level_logits = self.projection(feature_maps)

        if self.training and gt_instances is not None:
            losses = self._compute_training_losses(images, level_logits, gt_instances)
            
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
