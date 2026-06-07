# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import os
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn
import cv2

from detectron2.config import configurable
from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.structures import ImageList, Instances
from detectron2.utils import comm
from detectron2.utils.events import get_event_storage
from detectron2.utils.logger import log_first_n

from ..backbone import Backbone, build_backbone
from ..postprocessing import detector_postprocess
from ..proposal_generator import build_proposal_generator
from ..roi_heads import build_roi_heads
from .build import META_ARCH_REGISTRY

__all__ = ["GeneralizedRCNN", "ProposalNetwork"]


@META_ARCH_REGISTRY.register()
class GeneralizedRCNN(nn.Module):
    """
    Generalized R-CNN. Any models that contains the following three components:
    1. Per-image feature extraction (aka backbone)
    2. Region proposal generation
    3. Per-region feature extraction and prediction
    """

    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        proposal_generator: nn.Module,
        roi_heads: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        input_format: Optional[str] = None,
        vis_period: int = 0,
        run_debug: bool = False,
        output_dir: str = "./output",
        use_proposal_generator_classes: bool = False,
    ):
        """
        NOTE: this interface is experimental.

        Args:
            backbone: a backbone module, must follow detectron2's backbone interface
            proposal_generator: a module that generates proposals using backbone features
            roi_heads: a ROI head that performs per-region computation
            pixel_mean, pixel_std: list or tuple with #channels element,
                representing the per-channel mean and std to be used to normalize
                the input image
            input_format: describe the meaning of channels of input. Needed by visualization
            vis_period: the period to run visualization. Set to 0 to disable.
        """
        super().__init__()
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.roi_heads = roi_heads

        self.input_format = input_format
        self.vis_period = vis_period
        if vis_period > 0:
            assert input_format is not None, "input_format is required for visualization!"
        self.run_debug = run_debug
        self.output_dir = output_dir
        self.use_proposal_generator_classes = use_proposal_generator_classes
        self._debug_batch_counter = 0

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        assert (
            self.pixel_mean.shape == self.pixel_std.shape
        ), f"{self.pixel_mean} and {self.pixel_std} have different shapes!"

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        return {
            "backbone": backbone,
            "proposal_generator": build_proposal_generator(cfg, backbone.output_shape()),
            "roi_heads": build_roi_heads(cfg, backbone.output_shape()),
            "input_format": cfg.INPUT.FORMAT,
            "vis_period": cfg.VIS_PERIOD,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "run_debug": bool(getattr(cfg, "RUN_DEBUG", getattr(cfg, "DEBUG", False))),
            "output_dir": cfg.OUTPUT_DIR,
            "use_proposal_generator_classes": bool(
                getattr(cfg.MODEL.PROPOSAL_GENERATOR, "NAME", "") == "AROD"
            ),
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def visualize_training(self, batched_inputs, proposals):
        """
        A function used to visualize images and proposals. It shows ground truth
        bounding boxes on the original image and up to 20 top-scoring predicted
        object proposals on the original image. Users can implement different
        visualization functions for different models.

        Args:
            batched_inputs (list): a list that contains input to the model.
            proposals (list): a list that contains predicted proposals. Both
                batched_inputs and proposals should have the same length.
        """
        from detectron2.utils.visualizer import Visualizer

        storage = get_event_storage()
        max_vis_prop = 20

        for input, prop in zip(batched_inputs, proposals):
            img = input["image"]
            img = convert_image_to_rgb(img.permute(1, 2, 0), self.input_format)
            v_gt = Visualizer(img, None)
            v_gt = v_gt.overlay_instances(boxes=input["instances"].gt_boxes)
            anno_img = v_gt.get_image()
            box_size = min(len(prop.proposal_boxes), max_vis_prop)
            v_pred = Visualizer(img, None)
            v_pred = v_pred.overlay_instances(
                boxes=prop.proposal_boxes[0:box_size].tensor.cpu().numpy()
            )
            prop_img = v_pred.get_image()
            vis_img = np.concatenate((anno_img, prop_img), axis=1)
            vis_img = vis_img.transpose(2, 0, 1)
            vis_name = "Left: GT bounding boxes;  Right: Predicted proposals"
            storage.put_image(vis_name, vis_img)
            break  # only visualize one image in a batch

    def _save_debug_batch(self, batched_inputs, proposals, proposal_losses):
        if not self.run_debug:
            return
        if not comm.is_main_process():
            return

        debug_dir = os.path.join(self.output_dir, "debug")
        os.makedirs(debug_dir, exist_ok=True)

        storage = get_event_storage()
        try:
            iter_idx = int(storage.iter)
        except Exception:
            iter_idx = -1

        metrics_caption = []
        for name, value in proposal_losses.items():
            if torch.is_tensor(value):
                val = float(value.detach().cpu().item())
            else:
                val = float(value)
            metrics_caption.append(f"{name}={val:.4f}")
        metrics_caption = " | ".join(metrics_caption) if metrics_caption else "no_losses"

        max_props_to_draw = 30
        for img_idx, (inp, prop) in enumerate(zip(batched_inputs, proposals)):
            file_name = inp.get("file_name", "")
            file_stem = os.path.splitext(os.path.basename(file_name))[0] if file_name else "unknown"
            file_stem = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in file_stem)
            file_stem = file_stem[:80] if file_stem else "unknown"

            img = inp["image"]
            img = convert_image_to_rgb(img.permute(1, 2, 0), self.input_format)
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            vis_img = img.copy()

            gt_inst = inp.get("instances", None)
            if gt_inst is not None and gt_inst.has("gt_boxes"):
                gt_boxes = gt_inst.gt_boxes.tensor.detach().cpu().numpy().astype(np.int32)
                gt_classes = (
                    gt_inst.gt_classes.detach().cpu().tolist()
                    if gt_inst.has("gt_classes")
                    else [None] * len(gt_boxes)
                )
                for box, cls_id in zip(gt_boxes, gt_classes):
                    x1, y1, x2, y2 = box.tolist()
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    gt_text = "gt" if cls_id is None else f"gt:{int(cls_id)}"
                    cv2.putText(
                        vis_img,
                        gt_text,
                        (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

            prop_boxes = prop.proposal_boxes.tensor.detach().cpu().numpy().astype(np.int32)
            if prop.has("pred_classes"):
                pred_classes = prop.pred_classes.detach().cpu().tolist()
            else:
                pred_classes = [None] * len(prop_boxes)

            if prop.has("objectness_logits"):
                scores = prop.objectness_logits.detach().cpu().sigmoid().numpy().tolist()
            elif prop.has("scores"):
                scores = prop.scores.detach().cpu().numpy().tolist()
            else:
                scores = [0.0] * len(prop_boxes)

            draw_count = min(len(prop_boxes), max_props_to_draw)
            for box, score, cls_id in zip(prop_boxes[:draw_count], scores[:draw_count], pred_classes[:draw_count]):
                x1, y1, x2, y2 = box.tolist()
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 128, 0), 1)
                pred_cls_txt = "proposal" if cls_id is None else f"pred:{int(cls_id)}"
                pred_text = f"{pred_cls_txt} {score:.2f}"
                cv2.putText(
                    vis_img,
                    pred_text,
                    (x1, min(y2 + 12, vis_img.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 128, 0),
                    1,
                    cv2.LINE_AA,
                )

            gt_count = int(len(gt_inst.gt_boxes)) if gt_inst is not None and gt_inst.has("gt_boxes") else 0
            avg_score = float(np.mean(scores[:draw_count])) if draw_count > 0 else 0.0
            caption = (
                f"iter={iter_idx} batch={self._debug_batch_counter} img={img_idx} "
                f"gt={gt_count} props={len(prop_boxes)} topk={draw_count} avg_obj={avg_score:.3f}"
            )
            caption2 = (f"file={file_stem} | {metrics_caption}" if file_stem else metrics_caption)[:220]

            top_pad = 42
            vis_img = cv2.copyMakeBorder(
                vis_img, top_pad, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            cv2.putText(
                vis_img,
                caption,
                (8, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_img,
                caption2,
                (8, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            out_name = (
                f"iter_{iter_idx:07d}_batch_{self._debug_batch_counter:07d}_img_{img_idx:02d}_{file_stem}.jpg"
            )
            cv2.imwrite(os.path.join(debug_dir, out_name), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

        self._debug_batch_counter += 1

    def forward(self, batched_inputs: Tuple[Dict[str, torch.Tensor]]):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper` .
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:

                * image: Tensor, image in (C, H, W) format.
                * instances (optional): groundtruth :class:`Instances`
                * proposals (optional): :class:`Instances`, precomputed proposals.

                Other information that's included in the original dicts, such as:

                * "height", "width" (int): the output resolution of the model, used in inference.
                  See :meth:`postprocess` for details.

        Returns:
            list[dict]:
                Each dict is the output for one input image.
                The dict contains one key "instances" whose value is a :class:`Instances`.
                The :class:`Instances` object has the following keys:
                "pred_boxes", "pred_classes", "scores", "pred_masks", "pred_keypoints"
        """
        if not self.training:
            return self.inference(batched_inputs)

        # print([x["image"].shape for x in batched_inputs])
        # [torch.Size([3, 768, 938]), torch.Size([3, 640, 782]), torch.Size([3, 800, 978]), torch.Size([3, 800, 978]), torch.Size([3, 800, 978]), torch.Size([3, 800, 978]), torch.Size([3, 768, 938]), torch.Size([3, 640, 782])] 
        
        images = self.preprocess_image(batched_inputs)
        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None

        features = self.backbone(images.tensor)
        # dict_keys(['p3', 'p4', 'p5', 'p6', 'p7'])
        # features:  [torch.Size([8, 256, 100, 124]), torch.Size([8, 256, 50, 62]), torch.Size([8, 256, 25, 31]), torch.Size([8, 256, 13, 16]), torch.Size([8, 256, 7, 8])]

        # B x instance_objects
        # [Instances(num_instances=1, image_height=800, image_width=978, fields=[gt_boxes: Boxes(tensor([[682.8491, 568.7500, 697.8568, 588.7500]], device='cuda:1')), gt_classes: tensor([0], device='cuda:1')]), ...]
        
        if self.proposal_generator is not None:
            proposals, proposal_losses = self.proposal_generator(images, features, gt_instances)
        else:
            assert "proposals" in batched_inputs[0]
            proposals = [x["proposals"].to(self.device) for x in batched_inputs]
            proposal_losses = {}

        if self.run_debug and gt_instances is not None:
            # self._save_debug_batch(batched_inputs, proposals, proposal_losses)
            pass

        # _, detector_losses = self.roi_heads(images, features, proposals, gt_instances)
        # if self.vis_period > 0:
        #     storage = get_event_storage()
        #     if storage.iter % self.vis_period == 0:
        #         self.visualize_training(batched_inputs, proposals)
        # print(proposals)
        # Instances(num_instances=2000, image_height=640, image_width=782, fields=[proposal_boxes: Boxes(tensor([[584.5568, 134.9851, 824.0469, 397.7304],...
        # [100.4378,  57.0681, 358.0609, 311.8534]], device='cuda:1',
        # grad_fn=<IndexBackward0>)), objectness_logits: tensor([0.1684, 0.1480, 0.1473,  ..., 0.1042, 0.1042, 0.1042], device='cuda:1',
        # grad_fn=<IndexBackward0>)])]
        losses = {}
        # losses.update(detector_losses)
        losses.update(proposal_losses)
        # import sys; sys.exit()
        return losses

    def inference(
        self,
        batched_inputs: Tuple[Dict[str, torch.Tensor]],
        detected_instances: Optional[List[Instances]] = None,
        do_postprocess: bool = True,
    ):
        """
        Run inference on the given inputs.

        Args:
            batched_inputs (list[dict]): same as in :meth:`forward`
            detected_instances (None or list[Instances]): if not None, it
                contains an `Instances` object per image. The `Instances`
                object contains "pred_boxes" and "pred_classes" which are
                known boxes in the image.
                The inference will then skip the detection of bounding boxes,
                and only predict other per-ROI outputs.
            do_postprocess (bool): whether to apply post-processing on the outputs.

        Returns:
            When do_postprocess=True, same as in :meth:`forward`.
            Otherwise, a list[Instances] containing raw network outputs.
        """
        assert not self.training

        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)

        if detected_instances is None:
            if self.proposal_generator is not None:
                proposals, _ = self.proposal_generator(images, features, None)
            else:
                assert "proposals" in batched_inputs[0]
                proposals = [x["proposals"].to(self.device) for x in batched_inputs]

            use_generator_results = (
                self.use_proposal_generator_classes
                and len(proposals) > 0
                and proposals[0].has("pred_classes")
                and proposals[0].has("pred_boxes")
                and proposals[0].has("scores")
            )
            if use_generator_results:
                results = proposals
            else:
                results, _ = self.roi_heads(images, features, proposals, None)
        else:
            detected_instances = [x.to(self.device) for x in detected_instances]
            results = self.roi_heads.forward_with_given_boxes(features, detected_instances)

        if do_postprocess:
            assert not torch.jit.is_scripting(), "Scripting is not supported for postprocess."
            return GeneralizedRCNN._postprocess(results, batched_inputs, images.image_sizes)
        else:
            return results

    def preprocess_image(self, batched_inputs: Tuple[Dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        return images

    @staticmethod
    def _postprocess(instances, batched_inputs: Tuple[Dict[str, torch.Tensor]], image_sizes):
        """
        Rescale the output instances to the target size.
        """
        # note: private function; subject to changes
        processed_results = []
        for results_per_image, input_per_image, image_size in zip(
            instances, batched_inputs, image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            r = detector_postprocess(results_per_image, height, width)
            processed_results.append({"instances": r})
        return processed_results


@META_ARCH_REGISTRY.register()
class ProposalNetwork(nn.Module):
    """
    A meta architecture that only predicts object proposals.
    """

    def __init__(self, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg)
        self.proposal_generator = build_proposal_generator(cfg, self.backbone.output_shape())

        self.register_buffer("pixel_mean", torch.Tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1))
        self.register_buffer("pixel_std", torch.Tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1))

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        """
        Args:
            Same as in :class:`GeneralizedRCNN.forward`

        Returns:
            list[dict]:
                Each dict is the output for one input image.
                The dict contains one key "proposals" whose value is a
                :class:`Instances` with keys "proposal_boxes" and "objectness_logits".
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.backbone.size_divisibility)
        features = self.backbone(images.tensor)

        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        elif "targets" in batched_inputs[0]:
            log_first_n(
                logging.WARN, "'targets' in the model inputs is now renamed to 'instances'!", n=10
            )
            gt_instances = [x["targets"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None
        proposals, proposal_losses = self.proposal_generator(images, features, gt_instances)
        # In training, the proposals are not useful at all but we generate them anyway.
        # This makes RPN-only models about 5% slower.
        if self.training:
            return proposal_losses

        processed_results = []
        for results_per_image, input_per_image, image_size in zip(
            proposals, batched_inputs, images.image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            r = detector_postprocess(results_per_image, height, width)
            processed_results.append({"proposals": r})
        return processed_results
