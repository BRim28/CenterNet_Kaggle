'''
Changes:
1. Updated the `_build_target_maps` method in the `AROD` class and also included a `level_offset` parameter
2. 
'''

import json
import os
import tempfile
from collections import deque
from typing import Dict, List, Sequence, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch import gt, nn
from torch.nn import functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detectron2.layers import ShapeSpec, batched_nms
from detectron2.modeling.proposal_generator.build import PROPOSAL_GENERATOR_REGISTRY
from detectron2.structures import Boxes, Instances, pairwise_iou
from detectron2.utils import comm
from detectron2.utils.events import get_event_storage
from projects.CenterNet2_Modified.utils.activation_regulation_loss import containment_loss, spread_loss, multiscale_bce_loss, saliency_regulation_loss

from centernet.modeling.projections.reverse_conv_proj_head import _PerLevelProjectionHead, _init_projection_conv, _CombinedProjectionHead
from centernet.modeling.projections.standard_proj_head import PerLevelProjectionHead, init_projection_conv, _ensure_feature_list
from centernet.modeling.instance_projection.instance_projection_head import instance_projection_module

import matplotlib.pyplot as plt
from centernet.modeling.proposal_heads.proposal_heads import ProposalHeads
from centernet.modeling.proposal_heads.dynamic_mask_head import build_dynamic_mask_head
from centernet.modeling.proposal_heads.mask_branch import build_mask_branch

# from evidence.evidence_target_generator import EvidenceTargetGenerator

# from evidence_head import EvidenceHead
from ..evidence_head.evidence_head import EvidenceHead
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
        # 1. pixel wise classification of FPN features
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
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.num_classes = int(cfg.MODEL.CENTERNET.NUM_CLASSES)
        self.in_features = list(cfg.MODEL.CENTERNET.IN_FEATURES)
        self.strides = list(cfg.MODEL.CENTERNET.FPN_STRIDES)
        self.projection_type = str(getattr(cfg.MODEL.CENTERNET, "PROJECTION_TYPE", "standard"))

        self.activation_thresh = float(getattr(cfg.MODEL.CENTERNET, "ACTIVATION_TH", cfg.MODEL.CENTERNET.INFERENCE_TH))
        self.inference_thresh = float(getattr(cfg.MODEL.CENTERNET, "INFERENCE_TH", 0.0001))
        self.min_component_size = int(getattr(cfg.MODEL.CENTERNET, "MIN_COMPONENT_SIZE", 1))
        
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
        self.classification_loss = str(getattr(cfg.MODEL.CENTERNET, "CLASSIFICATION_LOSS", "focal")).lower()

        self.box_l1_weight = float(getattr(cfg.MODEL.CENTERNET, "BOX_L1_WEIGHT", 1.0))
        self.box_giou_weight = float(getattr(cfg.MODEL.CENTERNET, "BOX_GIOU_WEIGHT", 1.0))
        self.cls_loss_weight = float(getattr(cfg.MODEL.CENTERNET, "CLASSIFICATION_LOSS_WEIGHT", 1.0))
        self.inst_sim_loss_weight = float(getattr(cfg.MODEL.CENTERNET, "INSTANCE_SIM_LOSS_WEIGHT", 1.0))
        self.retrieval_loss_weight = float(getattr(cfg.MODEL.CENTERNET, "RETRIEVAL_LOSS_WEIGHT", 1.0))
        self.instance_embedding_dim = int(getattr(cfg.MODEL.CENTERNET, "INSTANCE_EMBEDDING_DIM", 64))

        self.bg_class_id = self.num_classes
        self.inference_counter = 0
        self.instance_projection = nn.ModuleList([
            instance_projection_module(256),   # P3
            instance_projection_module(256),   # P4
            instance_projection_module(256),   # P5
            instance_projection_module(256),   # P6
            instance_projection_module(256),   # P7
        ])
        loss_weights = {"classification": self.cls_loss_weight, "inst_similarity": self.inst_sim_loss_weight, "retrieval": self.retrieval_loss_weight}
        self.evidence_head = EvidenceHead(num_classes=self.num_classes, strides=self.strides, classification_loss=self.classification_loss, output_dir=self.output_dir, is_training=self.training, loss_weights=loss_weights, instance_embedding_dim=self.instance_embedding_dim)

        # Below are additional changes wrt the newly added proposal heads
        self.proposal_head = ProposalHeads(cfg, input_shape)
        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        self.mask_head = build_dynamic_mask_head(cfg)
        # self.mask_branch = build_mask_branch(cfg, self.backbone.output_shape())

        self.controller = nn.Conv2d(
            self.proposal_head.in_channels_to_top_module, self.mask_head.num_gen_params,
            kernel_size=3, stride=1, padding=1
        )
        torch.nn.init.normal_(self.controller.weight, std=0.01)
        torch.nn.init.constant_(self.controller.bias, 0)


    def _draw_center_mask(self,target_map, image_idx, class_id, cx, cy, mask_size):
        _, height, width = target_map[image_idx].shape

        radius = mask_size // 2

        x0 = max(cx - radius, 0)
        y0 = max(cy - radius, 0)
        x1 = min(cx + radius + 1, width)
        y1 = min(cy + radius + 1, height)

        target_map[image_idx, class_id, y0:y1, x0:x1] = 1.0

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


    def _build_target_maps(self,level_logits,gt_instances,center_only=True,level_offset=0):
        """
        Args
        ----
        level_logits : list[(B,C,H,W)]
        gt_instances : list[COCO-style annotations] or Detectron2 Instances
        center_only : bool
            True  -> mark only the feature cell containing box center.
            False -> mark every feature cell overlapped by the box.
        level_offset : int
            0 : only assigned level
            1 : assigned level ±1
            2 : assigned level ±2

        Returns
        -------
        target_maps : list[(B,num_classes,H,W)]
        """
        #FIXME: Check if 2 objects are being mapped to same cell and design a method to resolve this conflict

        scale_ranges = torch.tensor(self.scale_ranges,device=level_logits[0].device,dtype=level_logits[0].dtype)
        target_maps = [logits.new_zeros(logits.shape[0],self.num_classes,logits.shape[2],logits.shape[3]) for logits in level_logits]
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
            proposal_centers = torch.zeros((len(instances), 2), dtype=torch.long, device=boxes.device)
            proposal_levels = level_indices.clone()


            for obj_idx, (box, label, level) in enumerate(zip(boxes, labels, level_indices)):
                class_id = int(label.item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue

                level = int(level.item())

                for level_index in range(
                    max(0, level - level_offset),
                    min(len(target_maps), level + level_offset + 1),
                ):

                    stride = float(self.output_strides[level_index])

                    _, height, width = target_maps[level_index][image_idx].shape

                    if center_only:
                        cx = torch.clamp(torch.floor((box[0] + box[2]) / (2 * stride)).long(), 0, width - 1)
                        cy = torch.clamp(torch.floor((box[1] + box[3]) / (2 * stride)).long(),0, height - 1)
                        target_maps[level_index][image_idx, class_id, cy, cx] = 1.0
                        if level_index == level:
                            proposal_centers[obj_idx] = torch.stack([cx, cy])

                    else:
                        x0 = torch.clamp(torch.floor(box[0] / stride).long(), 0, width - 1)
                        y0 = torch.clamp(torch.floor(box[1] / stride).long(), 0, height - 1)
                        x1 = torch.clamp(torch.ceil(box[2] / stride).long(), x0 + 1, width)
                        y1 = torch.clamp(torch.ceil(box[3] / stride).long(), y0 + 1, height)
                        target_maps[level_index][image_idx, class_id, y0:y1, x0:x1] = 1.0

            
            instances.proposal_levels = proposal_levels
            instances.proposal_centers = proposal_centers

        return target_maps

    def _build_saliency_outputs(self, images, level_logits, level_features, threshold=1e-6, outpath=None, q=0.99, box_threshold=None):
        self.inference_counter += 1
        device = level_logits[0].device
        # Select the proposals greater than threshold
        level_logits = [
            torch.where(
                x >= threshold,
                x,
                torch.full_like(x, -float("inf")),
            )
            for x in level_logits
        ]

        os.makedirs(outpath, exist_ok=True)
        saliency_maps = []
        saliency_predictions = []
        # level_logits = [x.sigmoid() for x in level_logits]
        box_threshold = threshold if box_threshold is None else float(box_threshold)

        for image_idx, image_size in enumerate(images.image_sizes):
            H, W = image_size
            img = _to_display_image(images.tensor[image_idx], image_size)
            image_box_canvas = []
            image_cam_canvas = []
            for level_index, logits in enumerate(level_logits):
                level_feature = level_features[level_index]
                probs = logits[image_idx]
                feature_i = level_feature[image_idx:image_idx + 1]
                level_box_canvas = []
                level_cam_canvas = []
                for class_id in range(probs.shape[0]):
                    cam_canvas = np.zeros((H, W), dtype=np.float32)
                    box_canvas = img.copy()
                    class_map = probs[class_id]
                    #FIXME: i guess the below line is not required
                    mask = class_map > threshold
                    if not mask.any():
                        continue
                    pixel_locations = torch.nonzero(mask, as_tuple=False)
                    cam_accum = None
                    class_boxes = []
                    #FIXME: Check if we can do the backprop outside the loop to speed up the process
                    for y, x in pixel_locations:
                        score = logits[image_idx, class_id, y, x]
                        if score.requires_grad and feature_i.requires_grad:
                            with torch.enable_grad():
                                grads = torch.autograd.grad(score, level_feature, retain_graph=True, allow_unused=True)[0]
                            if grads is None:
                                grads_i = torch.zeros_like(feature_i)
                            else:
                                grads_i = grads[image_idx:image_idx + 1]
                        else:
                            grads_i = torch.zeros_like(feature_i)
                        weights = grads_i.mean(dim=(2, 3), keepdim=True)
                        raw_cam = (weights * feature_i).sum(dim=1, keepdim=True)
                        
                        # THIS
                        # cam = F.interpolate(raw_cam, size=image_size, mode="bilinear", align_corners=False)[0, 0]
                        # cam = torch.sigmoid(cam)
                    
                        cam = torch.relu(raw_cam)
                        cam = cam - cam.amin(dim=(2,3), keepdim=True)
                        cam = cam / cam.amax(dim=(2,3), keepdim=True).clamp(min=1e-6)
                        cam = F.interpolate(cam,size=image_size,mode="bilinear",align_corners=False)[0,0]
                        
                        cam_np = cam.detach().cpu().numpy()
                        cam_mask = cam_np > box_threshold
                        cam_accum = cam_np*cam_mask if cam_accum is None else np.maximum(cam_accum, cam_np*cam_mask)
                        components = _connected_components(cam_mask)
                        for coords in components:
                            if coords.shape[0] < self.min_component_size:
                                continue
                            ys, xs = coords[:, 0], coords[:, 1]
                            x0, y0 = int(xs.min()), int(ys.min())
                            x1, y1 = int(xs.max()), int(ys.max())
                            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
                            if x1 < x0 or y1 < y0:
                                continue
                            class_boxes.append({
                                "bbox": [x0, y0, x1, y1],
                                "class_id": class_id,
                                "score": float(score.detach().cpu().item()),
                                "image_id": image_idx,
                                "level_id": level_index,
                            })
                            label = f"s:{score.item():.3f}"
                            cv2.rectangle(box_canvas, (x0, y0), (x1, y1), (0, 0, 255), 2)
                            cv2.putText(box_canvas, label, (x0, max(y0 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

                    saliency_maps.append({
                        "iter_id": self.inference_counter,
                        "level_id": level_index,
                        "image_id": image_idx,
                        "class_id": class_id,
                        "num_active_pixels": len(pixel_locations),
                        "pixel_locations": pixel_locations.detach().cpu().tolist(),
                        "num_boxes": len(class_boxes),
                        "boxes": class_boxes,
                    })
                    saliency_predictions.extend(class_boxes)
                    if cam_accum is None or len(class_boxes) == 0:
                        continue
                    cam_canvas = np.maximum(cam_canvas, cam_accum)
                    cam_color = cv2.applyColorMap(np.uint8(255 * cam_canvas), cv2.COLORMAP_JET)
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

            fig, axs = plt.subplots(1, 2, figsize=(10 * max(1, probs.shape[0]), 5 * len(level_logits)))
            axs[0].imshow(image_box_canvas)
            axs[0].set_title("Predicted Boxes")
            axs[0].axis("off")
            axs[1].imshow(image_cam_canvas)
            axs[1].set_title("CAM Overlay")
            axs[1].axis("off")
            plt.tight_layout()
            save_path = os.path.join(outpath, f"iter_{self.inference_counter}_image_{image_idx}_device_{device}.png")
            plt.savefig(save_path, dpi=200)
            plt.close()
        return saliency_maps, saliency_predictions

    def _match_saliency_predictions_to_gt(self, predictions, gt_instances, iou_threshold=0.5):
        rows = []
        for image_idx, instances in enumerate(gt_instances):
            image_predictions = [p for p in predictions if int(p.get("image_id", image_idx)) == image_idx]
            if instances is None or len(instances) == 0:
                gt_boxes = torch.empty((0, 4), dtype=torch.float32)
                gt_classes = torch.empty((0,), dtype=torch.long)
            else:
                gt_boxes = instances.gt_boxes.tensor.detach().cpu().float()
                gt_classes = instances.gt_classes.detach().cpu().long()

            if image_predictions:
                pred_boxes = torch.tensor([p["bbox"] for p in image_predictions], dtype=torch.float32)
                pred_scores = torch.tensor([p["score"] for p in image_predictions], dtype=torch.float32)
                pred_classes = torch.tensor([p["class_id"] for p in image_predictions], dtype=torch.long)
            else:
                pred_boxes = torch.empty((0, 4), dtype=torch.float32)
                pred_scores = torch.empty((0,), dtype=torch.float32)
                pred_classes = torch.empty((0,), dtype=torch.long)

            matched_gt = set()
            matched_pred = set()
            if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                pred_boxes_detectron = Boxes(pred_boxes)
                gt_boxes_detectron = Boxes(gt_boxes)
                ious = pairwise_iou(pred_boxes_detectron, gt_boxes_detectron).cpu()
                pred_order = sorted(range(len(image_predictions)), key=lambda idx: image_predictions[idx].get("score", 0.0), reverse=True)
                for pred_pos in pred_order:
                    if pred_pos in matched_pred:
                        continue
                    best_gt_idx = None
                    best_iou = 0.0
                    for gt_idx in range(len(gt_boxes)):
                        if gt_idx in matched_gt:
                            continue
                        current_iou = float(ious[pred_pos, gt_idx].item())
                        if current_iou >= iou_threshold and current_iou > best_iou:
                            best_iou = current_iou
                            best_gt_idx = gt_idx
                    if best_gt_idx is not None:
                        matched_pred.add(pred_pos)
                        matched_gt.add(best_gt_idx)
                        rows.append({
                            "image_id": image_idx,
                            "source": "pred",
                            "matched": True,
                            "class_id": int(pred_classes[pred_pos].item()),
                            "score": float(pred_scores[pred_pos].item()),
                            "bbox": [float(v) for v in pred_boxes[pred_pos].tolist()],
                            "gt_class_id": int(gt_classes[best_gt_idx].item()),
                            "gt_bbox": [float(v) for v in gt_boxes[best_gt_idx].tolist()],
                            "iou": best_iou,
                        })

            for pred_pos, pred in enumerate(image_predictions):
                if pred_pos in matched_pred:
                    continue
                rows.append({
                    "image_id": image_idx,
                    "source": "pred",
                    "matched": False,
                    "class_id": int(pred.get("class_id", -1)),
                    "score": float(pred.get("score", 0.0)),
                    "bbox": [float(v) for v in pred["bbox"]],
                    "gt_class_id": None,
                    "gt_bbox": None,
                    "iou": 0.0,
                })

            for gt_idx in range(len(gt_boxes)):
                if gt_idx in matched_gt:
                    continue
                rows.append({
                    "image_id": image_idx,
                    "source": "gt",
                    "matched": False,
                    "class_id": int(gt_classes[gt_idx].item()),
                    "score": None,
                    "bbox": [float(v) for v in gt_boxes[gt_idx].tolist()],
                    "gt_class_id": int(gt_classes[gt_idx].item()),
                    "gt_bbox": [float(v) for v in gt_boxes[gt_idx].tolist()],
                    "iou": 0.0,
                })
        return rows

    def _evaluate_coco_style(self, predictions, gt_instances, image_sizes, output_dir, iter_idx=None):
        if not predictions:
            return None
        categories = [{"id": idx, "name": f"class_{idx}"} for idx in range(self.num_classes)]
        image_records = [
            {"id": image_idx, "width": int(img_w), "height": int(img_h)}
            for image_idx, (img_h, img_w) in enumerate(image_sizes)
        ]
        annotation_records = []
        for image_idx, instances in enumerate(gt_instances):
            if instances is None or len(instances) == 0:
                continue
            for gt_idx, (box, label) in enumerate(zip(instances.gt_boxes.tensor, instances.gt_classes)):
                class_id = int(label.item())
                if class_id < 0 or class_id >= self.num_classes:
                    continue
                x0, y0, x1, y1 = [float(v) for v in box.tolist()]
                width = max(0.0, x1 - x0)
                height = max(0.0, y1 - y0)
                annotation_records.append({
                    "id": len(annotation_records) + 1,
                    "image_id": image_idx,
                    "category_id": class_id,
                    "bbox": [x0, y0, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                })

        prediction_records = []
        for pred in predictions:
            image_id = int(pred.get("image_id", 0))
            score = float(pred.get("score", 0.0))
            class_id = int(pred.get("class_id", 0))
            x0, y0, x1, y1 = [float(v) for v in pred["bbox"]]
            width = max(0.0, x1 - x0)
            height = max(0.0, y1 - y0)
            prediction_records.append({
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [x0, y0, width, height],
                "score": score,
            })

        coco_data = {
            "images": image_records,
            "annotations": annotation_records,
            "categories": categories,
        }
        coco_gt = COCO()
        coco_gt.dataset = coco_data
        coco_gt.createIndex()

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(prediction_records, handle)
            res_path = handle.name

        coco_dt = coco_gt.loadRes(res_path)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        metrics = {
            "AP": float(coco_eval.stats[0]),
            "AP50": float(coco_eval.stats[1]),
            "AP75": float(coco_eval.stats[2]),
            "APs": float(coco_eval.stats[3]),
            "APm": float(coco_eval.stats[4]),
            "APl": float(coco_eval.stats[5]),
            "AR1": float(coco_eval.stats[6]),
            "AR10": float(coco_eval.stats[7]),
            "AR100": float(coco_eval.stats[8]),
            "ARs": float(coco_eval.stats[9]),
            "ARm": float(coco_eval.stats[10]),
            "ARl": float(coco_eval.stats[11]),
        }
        os.makedirs(output_dir, exist_ok=True)
        if iter_idx is None:
            iter_idx = 0
        with open(os.path.join(output_dir, f"coco_metrics_iter_{iter_idx:06d}.json"), "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
        os.remove(res_path)
        return metrics

    def _save_saliency_excel(self, predictions, gt_instances, output_dir, iter_idx=None):
        rows = self._match_saliency_predictions_to_gt(predictions, gt_instances)
        if not rows:
            return None
        os.makedirs(output_dir, exist_ok=True)
        if iter_idx is None:
            iter_idx = 0
        df = pd.DataFrame(rows)
        path = os.path.join(output_dir, f"saliency_boxes_iter_{iter_idx:06d}.xlsx")
        df.to_excel(path, index=False)
        return path
    
    def _save_debug_visualization(
        self,
        images,
        level_logits,
        target_maps,
        debug_overlays=None,
        normalize_logits=True,
        iter_idx=-1
    ):
        if iter_idx % 100 != 0:
            return None
        # print([x.shape for x in level_logits])
        # print([x.shape for x in target_maps])
        # [torch.Size([1, 1, 64, 80]), torch.Size([1, 1, 32, 40]), torch.Size([1, 1, 16, 20]), torch.Size([1, 1, 8, 10]), torch.Size([1, 1, 4, 5])]
        # [torch.Size([1, 1, 64, 80]), torch.Size([1, 1, 32, 40]), torch.Size([1, 1, 16, 20]), torch.Size([1, 1, 8, 10]), torch.Size([1, 1, 4, 5])]
        # [torch.Size([1, 1, 72, 88]), torch.Size([1, 1, 36, 44]), torch.Size([1, 1, 18, 22]), torch.Size([1, 1, 9, 11]), torch.Size([1, 1, 5, 6])]
        # [torch.Size([1, 1, 72, 88]), torch.Size([1, 1, 36, 44]), torch.Size([1, 1, 18, 22]), torch.Size([1, 1, 9, 11]), torch.Size([1, 1, 5, 6])]
        
        
        save_dir = os.path.join(self.output_dir, "debug/proposals")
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

            # if normalize_logits:
            #     pred = torch.sigmoid(pred)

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
            axes[0, i].imshow(gt, cmap="Reds", alpha=0.5, vmin=0, vmax=1)
            axes[0, i].set_title(f"GT L{i}")
            axes[0, i].axis("off")

            # Pred overlay
            axes[1, i].imshow(overlay)
            axes[1, i].imshow(pred, cmap="jet", alpha=0.5, vmin=0, vmax=1)
            axes[1, i].set_title(f"Pred L{i}")
            axes[1, i].axis("off")

        plt.tight_layout()

        path = save_dir+f"/debug_iter_{iter_idx:06d}.png"
        plt.savefig(path, bbox_inches="tight")
        plt.close(fig)
        
    def _feature_maps(self, features):
        feature_maps = _ensure_feature_list(features, self.in_features)
        # if len(feature_maps) != len(self.in_features):
        #     raise ValueError(f"Expected {len(self.in_features)} FPN levels, got {len(feature_maps)}")
        return feature_maps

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

    def _build_inference_detections(self, saliency_predictions, img_sizes):
        proposals = []
        for image_idx, image_size in enumerate(img_sizes):
            detections = []
            for pred in saliency_predictions:
                if int(pred.get("image_id", image_idx)) != image_idx:
                    continue
                bbox = pred.get("bbox", None)
                if bbox is None:
                    continue
                detections.append({
                    "bbox": torch.tensor(bbox, dtype=torch.float32),
                    "class_id": int(pred.get("class_id", 0)),
                    "score": float(pred.get("score", 0.0)),
                    "level": int(pred.get("level_id", 0)),
                })

            if not detections:
                proposals.append(self._build_inference_instances(image_size, []))
                continue

            detections.sort(key=lambda item: item["score"], reverse=True)
            topk = self.pre_nms_topk_test if not self.training else self.pre_nms_topk_train
            if topk > 0:
                detections = detections[:topk]

            boxes = torch.stack([d["bbox"] for d in detections], dim=0)
            scores = torch.tensor([d["score"] for d in detections], dtype=boxes.dtype)
            classes = torch.tensor([d["class_id"] for d in detections], dtype=torch.long)
            keep = batched_nms(boxes, scores, classes, self.nms_thresh_test if not self.training else self.nms_thresh_train)
            post_nms_topk = self.post_nms_topk_test if not self.training else self.post_nms_topk_train
            if post_nms_topk > 0:
                keep = keep[:post_nms_topk]

            filtered = [detections[idx] for idx in keep.tolist()]

            proposals.append(self._build_inference_instances(image_size, filtered))
        return proposals
        

    def _build_inference_instances(self, image_size: Tuple[int, int], detections):
        if not detections:
            return self._empty_instances(image_size)

        boxes = torch.stack([d["bbox"] for d in detections], dim=0)
        scores = torch.tensor([d["score"] for d in detections], dtype=boxes.dtype)
        classes = torch.tensor([d["class_id"] for d in detections], dtype=torch.long)

        instances = Instances(image_size)
        instances.pred_boxes = Boxes(boxes)
        instances.scores = scores
        instances.pred_classes = classes
        instances.proposal_boxes = Boxes(boxes.clone())
        instances.objectness_logits = scores.clone()
        return instances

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
        
        # if normalize_logits:
        #     level_logits = [x.sigmoid() for x in level_logits]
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
        # 0. Initialize a few variables
        zero = level_logits[0].new_tensor(0.0)
        losses = {}
        try:
            iter_idx = int(get_event_storage().iter)+1
        except Exception:
            iter_idx = -1

        # 1. generate the target maps
        target_maps = self._build_target_maps(level_logits, gt_instances, center_only=True,level_offset=0)
        # full_scale_gt_maps = self._build_full_size_gt_map(images, gt_instances)

        # 2. Computing the objectness and classification loss using BCE 
        bce_loss = multiscale_bce_loss(level_logits, target_maps, pos_weight=1)
        losses["loss_bce"] = bce_loss
        
        # 3. Normalizing the level logits for the downstream loss calculations
        level_logits = [x.sigmoid() for x in level_logits]
        
        if self.debug:
            self._save_debug_visualization(images,level_logits,target_maps,iter_idx=iter_idx)
        
        # 4. Computing the saliency loss if enabled
        if self.use_saliency_loss:
            if level_features is None:
                raise ValueError("level_features is required when SALIENCY_LOSS is enabled")
            loss_falseNeg, loss_containment, loss_spread = saliency_regulation_loss(
                target_maps,
                level_logits,
                level_features=level_features,
                images=images,
                gt_instances=gt_instances,
                threshold=0.3,
                outpath=os.path.join(self.output_dir, "debug", "saliency_regulation") if self.debug else None,
                iter_idx=iter_idx,
                num_classes=self.num_classes,
                quantile=0.0,
                projection_module=self.instance_projection,
                instance_projection_method="cross_attention",
            )
            losses["loss_falseNeg"] = loss_falseNeg
            losses["loss_containment"] = loss_containment
            losses["loss_spread"] = loss_spread
            # self._last_saliency_maps = saliency_maps
            # self._last_saliency_predictions = saliency_predictions
            # self._last_saliency_eval_metrics = self._evaluate_coco_style(
            #     saliency_predictions,
            #     gt_instances,
            #     images.image_sizes,
            #     output_dir=os.path.join(self.output_dir, "debug", "saliency"),
            #     iter_idx=int(get_event_storage().iter) + 1 if hasattr(get_event_storage(), "iter") else 0,
            # )
            # self._last_saliency_excel_path = self._save_saliency_excel(
            #     saliency_predictions,
            #     gt_instances,
            #     output_dir=os.path.join(self.output_dir, "debug", "saliency"),
            #     iter_idx=int(get_event_storage().iter) + 1 if hasattr(get_event_storage(), "iter") else 0,
            # )

        # if self.use_containment_loss:
        #     containment_losses = [containment_loss(target_maps[level_index], level_logits[level_index], activation=None, quantile=0.2, weight=1.0) * self.scale_loss_weight[level_index] for level_index in range(len(level_logits))]
        #     losses["loss_containment"] = (torch.stack(containment_losses).mean() if len(containment_losses) else zero)

        # if self.use_spread_loss:
        #     spread_losses = [spread_loss(target_maps[level_index], level_logits[level_index], activation=None, quantile=0.2, weight=0.2) for level_index in range(len(level_logits))]
        #     losses["loss_spread"] = torch.stack(spread_losses).mean() if len(spread_losses) else zero

        # self._last_target_maps = target_maps
        
        return losses

    def forward(self, images, features, gt_instances):
        feature_maps = self._feature_maps(features)
        if not any(fm.requires_grad for fm in feature_maps):
            feature_maps = [fm.requires_grad_(True) for fm in feature_maps]
        proposals, losses = self.evidence_head(images, gt_instances,feature_maps)
        return proposals, losses




        