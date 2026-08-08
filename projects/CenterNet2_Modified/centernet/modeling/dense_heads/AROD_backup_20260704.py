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
from projects.CenterNet2_Modified.utils.activation_regulation_loss import containment_loss, spread_loss, multiscale_seg_loss

from centernet.modeling.projections.reverse_conv_proj_head import _PerLevelProjectionHead, _init_projection_conv, _CombinedProjectionHead
from centernet.modeling.projections.standard_proj_head import PerLevelProjectionHead, init_projection_conv, _ensure_feature_list

import matplotlib.pyplot as plt

__all__ = ["AROD"]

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
            init_projection_conv(projection)
        return PerLevelProjectionHead(projections, output_strides=output_strides)

    elif projection_type == "deconcombined":
        return _CombinedProjectionHead(
            feature_channels,
            num_classes,
            output_strides,
            upsample_mode="deconv",
            fusion="sum",
        )

    elif projection_type == "deconvolution":
        # projections = [nn.Conv2d(in_channels, num_classes, kernel_size=1, stride=1, padding=0) for in_channels in feature_channels]
        # for projection in projections:
        #     _init_projection_conv(projection)
        # return _PerLevelProjectionHead(projections, output_strides=output_strides, upsample_mode="deconv", num_classes=num_classes)
        projections = [nn.Conv2d(c, num_classes, 1) for c in feature_channels]
        for p in projections: _init_projection_conv(p)
        return _PerLevelProjectionHead(projections,output_strides=output_strides,upsample_mode="deconv")

    elif projection_type == "bilinear":
        projections = [nn.Conv2d(c, num_classes, 1) for c in feature_channels]
        for p in projections: _init_projection_conv(p)
        return _PerLevelProjectionHead(projections,output_strides=output_strides,upsample_mode="bilinear")

    raise ValueError(f"Unsupported projection type: {projection_type}")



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
        self.use_saliency_loss = bool(getattr(cfg.MODEL.CENTERNET, "SALIENCY_LOSS", False))
        self.gt_mode = str(getattr(cfg.MODEL.CENTERNET, "GT_MODE", "split")).lower()
        self.scale_loss_weight = list(getattr(cfg.MODEL.CENTERNET, "SCALE_LOSS_WEIGHT", [0.9, 0.8, 0.7, 0.6, 0.1]))
        self.proposal_size = int(getattr(cfg.MODEL.CENTERNET, "PROPOSAL_SIZE", 3))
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

    def _draw_center_mask(self,target_map, image_idx, class_id, cx, cy, mask_size):
        _, height, width = target_map[image_idx].shape

        radius = mask_size // 2

        x0 = max(cx - radius, 0)
        y0 = max(cy - radius, 0)
        x1 = min(cx + radius + 1, width)
        y1 = min(cy + radius + 1, height)

        target_map[image_idx, class_id, y0:y1, x0:x1] = 1.0

    def compute_recall(self, level_logits, gt_instances):
        """Build GT target maps in either split or resize mode."""
        target_maps = [logits.new_zeros(logits.shape) for logits in level_logits]

        if self.gt_mode == "split":
            scale_ranges = torch.tensor(
                self.scale_ranges,
                device=level_logits[0].device,
                dtype=level_logits[0].dtype,
            )
            low_ranges = scale_ranges[:, 0]
            high_ranges = scale_ranges[:, 1]
            batch_total = 0
            batch_detected = 0
            batch_recall = 0
            image_recall = []
            for image_idx, instances in enumerate(gt_instances):
                image_total = 0
                image_detected = 0
                
                if instances is None or len(instances) == 0:
                    continue

                boxes = instances.gt_boxes.tensor.to(level_logits[0].device)
                labels = instances.gt_classes.to(level_logits[0].device)
                sizes = torch.sqrt(instances.gt_boxes.area().to(level_logits[0].device).clamp(min=0))

                level_mask = (sizes[:, None] >= low_ranges[None, :]) & (
                    (sizes[:, None] < high_ranges[None, :]) | torch.isinf(high_ranges[None, :])
                )
                level_indices = level_mask.float().argmax(dim=1)

                for box, label, level_index in zip(boxes, labels, level_indices):
                    image_total += 1
                    class_id = int(label.item())
                    if class_id < 0 or class_id >= self.num_classes:
                        continue

                    level_index = int(level_index.item())
                    stride = float(self.output_strides[level_index])
                    _, height, width = target_maps[level_index][image_idx].shape

                    x0 = torch.clamp(torch.floor(box[0] / stride).long(), 0, width - 1)
                    y0 = torch.clamp(torch.floor(box[1] / stride).long(), 0, height - 1)
                    x1 = torch.clamp(torch.ceil(box[2] / stride).long(), x0 + 1, width)
                    y1 = torch.clamp(torch.ceil(box[3] / stride).long(), y0 + 1, height)
                    if level_logits[level_index][image_idx, class_id, y0:y1, x0:x1].max() >= 0.6:
                        image_detected += 1
                    image_recall.append(image_detected / image_total if image_total > 0 else 0)
                batch_total += image_total
                batch_detected += image_detected
            # print(f"Image Recall: {np.mean(image_recall)}")
            batch_recall = batch_detected / batch_total if batch_total > 0 else 0
            # print(f"Batch Recall: {batch_recall}")
            return batch_recall
        
        if self.gt_mode == "resize":
            print("Recall computation not implemented for resize mode")
            return
            base_stride = float(self.output_strides[0])
            base_height, base_width = target_maps[0].shape[-2:]
            base_map = target_maps[0]

            for image_idx, instances in enumerate(gt_instances):
                if instances is None or len(instances) == 0:
                    continue

                boxes = instances.gt_boxes.tensor.to(level_logits[0].device)
                labels = instances.gt_classes.to(level_logits[0].device)

                for box, label in zip(boxes, labels):
                    class_id = int(label.item())
                    if class_id < 0 or class_id >= self.num_classes:
                        continue
                
                x0 = torch.clamp(torch.floor(box[0] / base_stride).long(), 0, base_width - 1)
                y0 = torch.clamp(torch.floor(box[1] / base_stride).long(), 0, base_height - 1)
                x1 = torch.clamp(torch.ceil(box[2] / base_stride).long(), x0 + 1, base_width)
                y1 = torch.clamp(torch.ceil(box[3] / base_stride).long(), y0 + 1, base_height)

                base_map[image_idx, class_id, y0:y1, x0:x1] = 1.0

            for level_index in range(1, len(level_logits)):
                level_shape = target_maps[level_index].shape[-2:]
                if level_shape == base_map.shape[-2:]:
                    target_maps[level_index] = base_map.clone()
                else:
                    target_maps[level_index] = F.interpolate(base_map.float(), size=level_shape, mode="nearest").to(base_map.dtype)


    def _build_full_size_gt_map(self,images,gt_instances):
        """
        Build full-resolution GT maps containing binary masks for all GT boxes.
        Returns:
            gt_maps: Tensor of shape [B, C, H, W]
        """
        device = gt_instances[0].gt_boxes.tensor.device
        # Use padded batch image size from ImageList tensor
        batch_size, _, height, width = images.tensor.shape
        gt_maps = torch.zeros((batch_size, self.num_classes, height, width),device=device,dtype=torch.float32)
        for image_idx, instances in enumerate(gt_instances):
            if instances is None or len(instances) == 0:
                continue
            boxes = instances.gt_boxes.tensor
            labels = instances.gt_classes
            # Original image size (before padding)
            img_h, img_w = images.image_sizes[image_idx]
            for box, label in zip(boxes, labels):
                class_id = int(label.item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue
                x0 = torch.clamp(torch.floor(box[0]).long(), 0, img_w - 1)
                y0 = torch.clamp(torch.floor(box[1]).long(), 0, img_h - 1)
                x1 = torch.clamp(torch.ceil(box[2]).long(), x0 + 1, img_w)
                y1 = torch.clamp(torch.ceil(box[3]).long(), y0 + 1, img_h)
                gt_maps[image_idx, class_id, y0:y1, x0:x1] = 1.0
        return gt_maps


    def _build_target_maps(self, level_logits, gt_instances, proposals=True, proposal_size=3, unisize=True):
        """Build GT target maps in either split or resize mode."""

        target_maps = [logits.new_zeros(logits.shape) for logits in level_logits]
        if self.gt_mode not in {"split", "resize"}:
            raise ValueError(f"Unsupported GT mode: {self.gt_mode}")

        if self.gt_mode == "split":

            scale_ranges = torch.tensor(
                self.scale_ranges,
                device=level_logits[0].device,
                dtype=level_logits[0].dtype,
            )
            low_ranges = scale_ranges[:, 0]
            high_ranges = scale_ranges[:, 1]

            for image_idx, instances in enumerate(gt_instances):
                if instances is None or len(instances) == 0:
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
                    if unisize:
                        stride = 1
                    else:
                        stride = float(self.output_strides[level_index])
                    level_index = int(level_index.item())
                    _, height, width = target_maps[level_index][image_idx].shape
                    x0 = torch.clamp(torch.floor(box[0]/stride).long(), 0, width - 1)
                    y0 = torch.clamp(torch.floor(box[1]/stride).long(), 0, height - 1)
                    x1 = torch.clamp(torch.ceil(box[2]/stride).long(), x0 + 1, width)
                    y1 = torch.clamp(torch.ceil(box[3]/stride).long(), y0 + 1, height)
                    if proposals:
                        cx = int(torch.floor((box[0] + box[2])/stride * 0.5).item())
                        cy = int(torch.floor((box[1] + box[3])/stride * 0.5).item())
                        self._draw_center_mask(target_maps[level_index], image_idx, class_id, cx, cy, proposal_size)
                    else:
                        target_maps[level_index][image_idx, class_id, y0:y1, x0:x1] = 1.0
            return target_maps

        elif self.gt_mode == "resize":
            if unisize:
                base_stride = 1.0
            else:
                base_stride = float(self.output_strides[0])
            base_height, base_width = target_maps[0].shape[-2:]
            base_map = target_maps[0]

            if proposals:
                for image_idx, instances in enumerate(gt_instances):
                    if instances is None or len(instances) == 0:
                        continue

                    boxes = instances.gt_boxes.tensor.to(level_logits[0].device)
                    labels = instances.gt_classes.to(level_logits[0].device)

                    for box, label in zip(boxes, labels):
                        class_id = int(label.item())
                        if class_id < 0 or class_id >= self.num_classes:
                            continue

                        for level_index in range(len(target_maps)):
                            stride = float(self.output_strides[level_index])
                            cx = int(torch.floor((box[0] + box[2])/base_stride * 0.5).item())
                            cy = int(torch.floor((box[1] + box[3])/base_stride * 0.5).item())
                            self._draw_center_mask(target_maps[level_index], image_idx, class_id, cx, cy, proposal_size)

                return target_maps
            
            for image_idx, instances in enumerate(gt_instances):
                if instances is None or len(instances) == 0:
                    continue

                boxes = instances.gt_boxes.tensor.to(level_logits[0].device)
                labels = instances.gt_classes.to(level_logits[0].device)

                for box, label in zip(boxes, labels):
                    class_id = int(label.item())
                    if class_id < 0 or class_id >= self.num_classes:
                        continue
                
                    if proposals:
                        cx = int(torch.floor((box[0] + box[2])/base_stride * 0.5).item())
                        cy = int(torch.floor((box[1] + box[3])/base_stride * 0.5).item())
                        self._draw_center_mask(base_map,image_idx,class_id,cx,cy,proposal_size)
                    else:
                        x0 = torch.clamp(torch.floor(box[0]/base_stride).long(), 0, base_width - 1)
                        y0 = torch.clamp(torch.floor(box[1]/base_stride).long(), 0, base_height - 1)
                        x1 = torch.clamp(torch.ceil(box[2]/base_stride).long(), x0 + 1, base_width)
                        y1 = torch.clamp(torch.ceil(box[3]/base_stride).long(), y0 + 1, base_height)
                        base_map[image_idx, class_id, y0:y1, x0:x1] = 1.0

            for level_index in range(1, len(level_logits)):
                level_shape = target_maps[level_index].shape[-2:]
                if level_shape == base_map.shape[-2:]:
                    target_maps[level_index] = base_map.clone()
                else:
                    target_maps[level_index] = F.interpolate(base_map.float(), size=level_shape, mode="nearest").to(base_map.dtype)

            return target_maps
    
    def _build_saliency_outputs(self, images, level_logits, level_features, threshold=1e-6, outpath=None,q=0.99):
        level_logits = [ torch.where( x >= torch.quantile(x.flatten(1), q, dim=1, keepdim=True).view(-1, 1, 1, 1), x, torch.full_like(x, -float("inf")), ) for x in level_logits ]
        # stats = [
        #     {
        #         "non_inf": torch.isfinite(x).sum().item(),
        #         "total": x.numel(),
        #         "min": x[x != -float("inf")].min().item(),
        #         "max": x[x != -float("inf")].max().item(),
        #         "mean": x[x != -float("inf")].mean().item(),
        #     }
        #     for x in level_logits
        # ]

        # print("in saliency:\n",stats)
        try:
            iter_idx = int(get_event_storage().iter)
        except Exception:
            iter_idx = -1
        if iter_idx %10 != 0:
            return None

        os.makedirs(outpath, exist_ok=True)
        saliency_maps = []
        level_logits = [x.sigmoid() for x in level_logits]

        for image_idx, image_size in enumerate(images.image_sizes):
            H, W = image_size
            img = _to_display_image(images.tensor[image_idx], image_size)
            image_maps = []
            image_box_canvas = []
            image_cam_canvas = []
            for level_index, logits in enumerate(level_logits):
                level_feature = level_features[level_index]
                level_maps = []                
                # get image specific logits and features
                probs = logits[image_idx]
                feature_i = level_feature[image_idx:image_idx+1]
                # Processing each class map
                level_box_canvas = []
                level_cam_canvas = []
                for class_id in range(probs.shape[0]):
                    # canvases
                    cam_canvas = np.zeros((H, W), dtype=np.float32)
                    box_canvas = img.copy()
                    class_map = probs[class_id]
                    mask = class_map > threshold
                    if not mask.any():
                        continue
                    pixel_locations = torch.nonzero(mask, as_tuple=False)
                    cam_accum = None
                    class_boxes = []
                    # Getting gradcam for each active pixel/proposal
                    for y, x in pixel_locations:
                        score = logits[image_idx, class_id, y, x]
                        grads = torch.autograd.grad(score,level_feature,retain_graph=True,allow_unused=True)[0]
                        if grads is None:
                            continue
                        grads_i = grads[image_idx:image_idx+1]
                        weights = grads_i.mean(dim=(2,3), keepdim=True)
                        cam = torch.relu((weights * feature_i).sum(dim=1, keepdim=True))
                        cam = cam - cam.amin(dim=(2,3), keepdim=True)
                        cam = cam / cam.amax(dim=(2,3), keepdim=True).clamp(min=1e-6)
                        cam = F.interpolate(cam,size=image_size,mode="bilinear",align_corners=False)[0,0]
                        cam_np = cam.detach().cpu().numpy()
                        cam_accum = cam_np if cam_accum is None else np.maximum(cam_accum, cam_np)
                        #FIXME: Using same threshold value here. Need to define a separate one.
                        cam_mask = cam_np > threshold
                        components = _connected_components(cam_mask)
                        for coords in components:
                            if coords.shape[0] < self.min_component_size:
                                continue
                            ys, xs = coords[:, 0], coords[:, 1]
                            x0, y0 = int(xs.min()), int(ys.min())
                            x1, y1 = int(xs.max()), int(ys.max())
                            class_boxes.append({"bbox": [x0, y0, x1, y1],"class_id": class_id,"score": float(score.detach().cpu().item())})
                            width = x1 - x0 + 1
                            height = y1 - y0 + 1
                            area = width * height
                            label = f"score:{score.item():.3f}"
                            cv2.rectangle(box_canvas,(x0, y0),(x1, y1),(0, 0, 255),2)
                            cv2.putText(box_canvas,label,(x0, max(y0 - 5, 15)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 0, 255),1,cv2.LINE_AA)
                    
                    # store per-class info
                    saliency_maps.append({"iter_id": iter_idx, "level_id": level_index, "image_id": image_idx, "class_id": class_id, "num_active_pixels": len(pixel_locations), "pixel_locations": pixel_locations.detach().cpu().tolist(), "num_boxes": len(class_boxes), "boxes": class_boxes})
                    if cam_accum is None or len(class_boxes)==0:
                        continue
                    cam_canvas = np.maximum(cam_canvas, cam_accum)
                    cam_color = cv2.applyColorMap(np.uint8(255 * cam_canvas),cv2.COLORMAP_JET)
                    cam_color = cv2.cvtColor(cam_color, cv2.COLOR_BGR2RGB)
                    cam_overlay = cv2.addWeighted(img, 0.6, cam_color, 0.4, 0)
                    level_box_canvas.append(box_canvas)
                    level_cam_canvas.append(cam_overlay)
                level_box_canvas = np.hstack(level_box_canvas) if level_box_canvas else np.zeros((H, W, 3), dtype=np.uint8)
                level_cam_canvas = np.hstack(level_cam_canvas) if level_cam_canvas else np.zeros((H, W, 3), dtype=np.uint8)
                image_box_canvas.append(level_box_canvas)
                image_cam_canvas.append(level_cam_canvas)
            image_box_canvas = np.vstack(image_box_canvas) if image_box_canvas else np.zeros((H, W, 3), dtype=np.uint8)
            image_cam_canvas = np.vstack(image_cam_canvas) if image_cam_canvas else np.zeros((H, W, 3), dtype=np.uint8)



            fig, axs = plt.subplots(1, 2, figsize=(10*probs.shape[0], 5*len(level_logits)))
            axs[0].imshow(image_box_canvas)
            axs[0].set_title("Predicted Boxes")
            axs[0].axis("off")
            axs[1].imshow(image_cam_canvas)
            axs[1].set_title("CAM Overlay")
            axs[1].axis("off")
            plt.tight_layout()
            save_path = os.path.join(outpath,f"iter_{iter_idx}_L_{level_index}_I_{image_idx}_C_{class_id}.png")
            plt.savefig(save_path, dpi=200)
            plt.close()
            break
        return saliency_maps
    
    def _save_debug_visualization(
        self,
        images,
        level_logits,
        target_maps,
        debug_overlays=None,
        normalize_logits=True,
    ):
#         print([x.shape for x in level_logits])
#         print([x.shape for x in target_maps])
#         [torch.Size([1, 1, 64, 80]), torch.Size([1, 1, 32, 40]), torch.Size([1, 1, 16, 20]), torch.Size([1, 1, 8, 10]), torch.Size([1, 1, 4, 5])]
#         [torch.Size([1, 1, 64, 80]), torch.Size([1, 1, 32, 40]), torch.Size([1, 1, 16, 20]), torch.Size([1, 1, 8, 10]), torch.Size([1, 1, 4, 5])]
#         [torch.Size([1, 1, 72, 88]), torch.Size([1, 1, 36, 44]), torch.Size([1, 1, 18, 22]), torch.Size([1, 1, 9, 11]), torch.Size([1, 1, 5, 6])]
#         [torch.Size([1, 1, 72, 88]), torch.Size([1, 1, 36, 44]), torch.Size([1, 1, 18, 22]), torch.Size([1, 1, 9, 11]), torch.Size([1, 1, 5, 6])]
        
        try:
            iter_idx = int(get_event_storage().iter)+1
        except Exception:
            iter_idx = -1
        if iter_idx %10 != 0:
            return None
        
        save_dir = os.path.join(self.output_dir, "debug")
        os.makedirs(save_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, len(level_logits), figsize=(4 * len(level_logits), 8), squeeze=False)

        overlay = (
            debug_overlays[0].detach().cpu().permute(1, 2, 0).float().numpy()
            if debug_overlays is not None
            else images[0].detach().cpu().permute(1, 2, 0).float().numpy()
        )

        overlay = (overlay - overlay.min()) / (overlay.max() - overlay.min() + 1e-6)
        overlay_h, overlay_w, _ = overlay.shape
        for i, (pred, gt) in enumerate(zip(level_logits, target_maps)):
            pred = pred[0, 0].detach().float().cpu()
            gt = gt[0, 0].detach().float().cpu()

            if normalize_logits:
                pred = torch.sigmoid(pred)

            # Resize to match overlay size
            pred_resized = F.interpolate(pred.unsqueeze(0).unsqueeze(0),
                                        size=(overlay_h, overlay_w),
                                        mode="nearest")[0,0]
            gt_resized = F.interpolate(gt.unsqueeze(0).unsqueeze(0),
                                    size=(overlay_h, overlay_w),
                                    mode="nearest")[0,0]

            # Convert to numpy
            pred = pred_resized.numpy()
            gt = gt_resized.numpy()
            

            # GT overlay
            axes[0, i].imshow(overlay)
            axes[0, i].imshow(gt, cmap="Reds", alpha=0.5)
            axes[0, i].set_title(f"GT L{i}")
            axes[0, i].axis("off")

            # Pred overlay
            axes[1, i].imshow(overlay)
            axes[1, i].imshow(pred, cmap="jet", alpha=0.5)
            axes[1, i].set_title(f"Pred L{i}")
            axes[1, i].axis("off")

        plt.tight_layout()

        path = save_dir+f"/debug_iter_{iter_idx:06d}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close(fig)
        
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


    def compute_saliency_box_recall(self, images,level_logits,gt_instances,threshold=1e-6,debug=False,normalize_logits=True, q=0.99):
        H, W = images.tensor.shape[-2:]
        level_logits = [ torch.where( x >= torch.quantile(x.flatten(1), q, dim=1, keepdim=True).view(-1, 1, 1, 1), x, torch.full_like(x, -float("inf")), ) for x in level_logits ]
        # stats = [
        #     {
        #         "non_inf": torch.isfinite(x).sum().item(),
        #         "total": x.numel(),
        #         "min": x[x != -float("inf")].min().item(),
        #         "max": x[x != -float("inf")].max().item(),
        #         "mean": x[x != -float("inf")].mean().item(),
        #     }
        #     for x in level_logits
        # ]

        # print("in recall:\n",stats)
        
        if normalize_logits:
            level_logits = [x.sigmoid() for x in level_logits]
        resized = [F.interpolate(F.relu(x), (H, W), mode="bilinear", align_corners=False) for x in level_logits]
        recall_count, total_count = 0, 0
        per_image_recall = []
        for i, instances in enumerate(gt_instances):
            if instances is None or len(instances) == 0:
                per_image_recall.append(0.0)
                continue
            img_h, img_w = images.image_sizes[i]
            img_recall, img_total = 0, 0
            for box, label in zip(instances.gt_boxes.tensor, instances.gt_classes):
                cid = int(label.item())
                if cid < 0:
                    continue
                x0 = torch.clamp(torch.floor(box[0]).long(), 0, img_w - 1)
                y0 = torch.clamp(torch.floor(box[1]).long(), 0, img_h - 1)
                x1 = torch.clamp(torch.ceil(box[2]).long(), x0 + 1, img_w)
                y1 = torch.clamp(torch.ceil(box[3]).long(), y0 + 1, img_h)
                # print()
                # print([m[i, cid, y0:y1, x0:x1].max() for m in resized])
                # print([m[i, cid, y0:y1, x0:x1].min() for m in resized])
                # print([m[i, cid, :, :].max() for m in resized])
                # print([m[i, cid, :, :].min() for m in resized])
                hit = any(torch.any(m[i, cid, y0:y1, x0:x1] > threshold) for m in resized if cid < m.shape[1])
                img_total += 1
                total_count += 1
                if hit:
                    img_recall += 1
                    recall_count += 1
            per_image_recall.append(img_recall / max(img_total, 1))
        batch_recall = recall_count / max(total_count, 1)
        
        if debug:
            try:
                iter_idx = int(get_event_storage().iter) + 1
            except Exception:
                iter_idx = -1
            if iter_idx % 10 != 0:
                return None
            debug_dir = self.output_dir + "/debug/proposal_recall/"
            os.makedirs(debug_dir, exist_ok=True)
            overlay = images.tensor[0].detach().cpu().permute(1, 2, 0).float().numpy()
            overlay = (overlay - overlay.min()) / (overlay.max() - overlay.min() + 1e-6)
            overlay_h, overlay_w, _ = overlay.shape
            instances = gt_instances[0]
            fig, axes = plt.subplots(1,len(resized),figsize=(5 * len(resized), 5),squeeze=False)
            for lvl, fmap in enumerate(resized):
                sal = fmap[0].max(dim=0)[0].detach().float().cpu()
                sal = F.interpolate(sal.unsqueeze(0).unsqueeze(0),size=(overlay_h, overlay_w),mode="nearest")[0, 0]
                sal = sal.numpy()
                axes[0, lvl].imshow(overlay)
                axes[0, lvl].imshow(sal, cmap="jet", alpha=0.5)
                if instances is not None and len(instances) > 0:
                    for box in instances.gt_boxes.tensor.cpu().numpy():
                        x0, y0, x1, y1 = box.astype(np.int32)
                        rect = plt.Rectangle((x0, y0),x1 - x0,y1 - y0,fill=False,edgecolor="lime",linewidth=2)
                        axes[0, lvl].add_patch(rect)
                axes[0, lvl].set_title(f"L{lvl} Recall {recall_count}/{total_count} ({batch_recall:.3f})")
                axes[0, lvl].axis("off")
            plt.tight_layout()
            path = os.path.join(debug_dir,f"debug_iter_{iter_idx:06d}.png")
            plt.savefig(path, bbox_inches="tight")
            plt.close(fig)

        return {"recall_count": recall_count,"total_count": total_count,"batch_recall": batch_recall,"per_image_recall": per_image_recall}


    def _compute_training_losses(self, images, level_logits, gt_instances, level_features=None):
        unisize = False if self.projection_type == "standard" else True
        target_maps = self._build_target_maps(level_logits, gt_instances, proposals=True, proposal_size=self.proposal_size, unisize=unisize)
        # batch_recall = self.compute_recall(level_logits, gt_instances)
        
        # full_scale_gt_maps = self._build_full_size_gt_map(images, gt_instances)

        proposal_recall_stats = self.compute_saliency_box_recall(images, level_logits, gt_instances, threshold=1e-6, debug=self.debug)

        zero = level_logits[0].new_tensor(0.0)
        losses = {}

        bce_dice_loss = multiscale_seg_loss(level_logits, target_maps, pos_weight=1, dice_weight=0)
        losses["bce_loss"] = bce_dice_loss

        if self.debug:
            self._save_debug_visualization(
                images,
                level_logits,
                target_maps
            )
        if self.use_saliency_loss:
            if level_features is None:
                raise ValueError("level_features is required when SALIENCY_LOSS is enabled")
            saliency_maps = self._build_saliency_outputs(
                images,
                level_logits,
                level_features=level_features,
                threshold=1e-6,
                outpath=os.path.join(self.output_dir, "debug", "saliency")
            )
            self._last_saliency_maps = saliency_maps
            losses["loss_saliency"] = zero
            # print(sum([saliency_mapping[x][0]['num_active_pixels'] for x in range(len(saliency_mapping))]))
            
        

        if self.use_containment_loss:
            containment_losses = [containment_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid", quantile=0.2, weight=1.0) * self.scale_loss_weight[level_index] for level_index in range(len(level_logits))]
            losses["loss_containment"] = (torch.stack(containment_losses).mean() if len(containment_losses) else zero)

        if self.use_spread_loss:
            spread_losses = [spread_loss(target_maps[level_index], level_logits[level_index], activation="sigmoid", quantile=0.2, weight=0.2) for level_index in range(len(level_logits))]
            losses["loss_spread"] = torch.stack(spread_losses).mean() if len(spread_losses) else zero

        self._last_target_maps = target_maps
        
        return losses

    def forward(self, images, features, gt_instances):
        feature_maps = self._feature_maps(features)[:1]
        level_logits = self.projection(feature_maps, input_size=images.tensor.shape[-2:])
        if self.training and gt_instances is not None:
            losses = self._compute_training_losses(images, level_logits, gt_instances, level_features=feature_maps)
            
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

        losses = self._compute_training_losses(images, level_logits, gt_instances, level_features=feature_maps)

        return proposals, losses
