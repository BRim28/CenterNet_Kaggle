"""
Evidence instance prediction head.

Produces one instance evidence logit map per FPN level with shape:

    (B, 1, H, W)
"""

from __future__ import annotations

from typing import List, Literal, Any

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from .layers import Scale, initialize_conv
from .towers import SharedTower

from collections import defaultdict


class CosineSimilarityWithTemperature(nn.Module):
    """Computes cosine similarity scaled by a learnable temperature (tau)."""
    def __init__(self, init_tau: float = 0.07) -> None:
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(torch.log(torch.tensor(init_tau))))

    def forward(self, query_vectors: Tensor, key_maps: Tensor) -> Tensor:
        # L2-normalize queries (N, C) and key maps (N, C, H, W)
        query_norm = F.normalize(query_vectors, p=2, dim=1)
        key_norm = F.normalize(key_maps, p=2, dim=1)

        # Batch cosine similarity
        cosine_sim = torch.einsum("nc, nchw -> nhw", query_norm, key_norm).unsqueeze(1)

        # Scale by temperature
        tau = torch.exp(self.log_tau).clamp(min=1e-4)
        return cosine_sim / tau


    
class EvidenceInstanceHead(nn.Module):
    """
    Evidence instance prediction head.

    A shared convolutional tower is applied independently to every FPN level,
    followed by a single-channel prediction layer.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        instance_embedding_dim: int = 64,
        init_tau: float = 0.07,
    ) -> None:
        super().__init__()

        self.tower = SharedTower(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
        )

        self.predictor = nn.Conv2d(
            feat_channels,
            instance_embedding_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        self.scale = Scale(1.0)

        initialize_conv(self.predictor)

        self.similarity_fn = CosineSimilarityWithTemperature(init_tau=init_tau)
        
        # Projections shared across all FPN feature levels
        self.query_proj = nn.Linear(instance_embedding_dim, instance_embedding_dim)
        self.key_proj = nn.Conv2d(instance_embedding_dim, instance_embedding_dim, kernel_size=1)
                
    def get_instance_centres_from_map(self, class_maps: List[Tensor], threshold: float = 0.5) -> List[Instances]:
        """
        Extract instance centers from class maps.

        Parameters
        ----------
        class_maps:
            List of class probability maps for each FPN level.
        Returns list of Instances with attributes: image_index, feature_x, feature_y, level
        """
        instances = []
        for level_idx, class_map in enumerate(class_maps):
            class_map = torch.sigmoid(class_map)  # Apply sigmoid to get probabilities
            # Assuming class_map shape is (B, C, H, W)
            B, C, H, W = class_map.shape
            for b in range(B):
                for c in range(C):
                    # Get the binary mask of the class map
                    mask = class_map[b, c] > threshold
                    ys, xs = torch.where(mask)
                    for y, x in zip(ys.tolist(), xs.tolist()):
                        inst = {
                            'level': level_idx,
                            'image_index': b,
                            'feature_y': y,
                            'feature_x': x,
                            'class_id': c,
                        }
                        instances.append(inst)
        return instances
    
    def generate_instance_predictions(
            self,
            embeddings: List[Tensor],  # List of FPN feature tensors, e.g. [Tensor(B, C, H0, W0), Tensor(B, C, H1, W1), ...]
            instance_centres: List[dict],       # List of ground truth instances (where inst.level is an integer index: 0, 1, 2, ...)
        ) -> Tensor:
        all_pred_instances = []
        if not instance_centres:
            return all_pred_instances
        
        # Step 1: Project key maps once per list level
        # Efficient 1x1 conv across each level tensor in the list
        projected_fpn = [self.key_proj(f_map) for f_map in embeddings]

        # Step 2: Group instances by their FPN level index (integer 0, 1, 2, ...)
        level_groups = defaultdict(list)
        for inst in instance_centres:
            level_groups[inst['level']].append(inst)

        # Step 3: Process each FPN level index independently in vectorized batches
        for level_idx, level_insts in level_groups.items():
            pred_instances = []
            key_maps = []
            raw_queries = []

            for inst in level_insts:
                b_idx = inst['image_index']
                y, x = inst['feature_y'], inst['feature_x']

                # Access pre-projected key map by integer list index
                k_map = projected_fpn[level_idx][b_idx]  # Shape: (C, H_lvl, W_lvl)
                q_vec = k_map[:, y, x]                   # Shape: (C,)

                key_maps.append(k_map)
                raw_queries.append(q_vec)

                single_pred = {
                    'level': level_idx,
                    'image_index': b_idx,
                    'feature_y': y,
                    'feature_x': x,
                    'class_id': inst['class_id']
                }
                pred_instances.append(single_pred)

            # Stack tensors—safe because all items inside this level share identical (C, H_lvl, W_lvl)
            batch_key_maps = torch.stack(key_maps, dim=0)       # (N_lvl, C, H_lvl, W_lvl)
            batch_raw_queries = torch.stack(raw_queries, dim=0) # (N_lvl, C)
            
            # Query linear transformation
            batch_queries = self.query_proj(batch_raw_queries)

            # Compute similarity logits for this level group
            sim_logits = self.similarity_fn(batch_queries, batch_key_maps)  # (N_lvl, 1, H_lvl, W_lvl)

            # sim_probs = torch.sigmoid(sim_logits)
            # print(len(raw_queries), len(batch_raw_queries), sim_probs.shape, len(pred_instances), len(level_insts))
            assert sim_logits.shape[0] == len(pred_instances), f"Mismatch between similarity probabilities and pred instance count {sim_probs.shape[0]} vs {len(pred_instances)}."
            for idx, inst in enumerate(pred_instances):
                inst['similarity_map'] = sim_logits[idx]  # Assign the corresponding similarity map to each instance

            all_pred_instances.extend(pred_instances)
        return all_pred_instances

    def forward(
        self,
        features: List[Tensor],
        gt_instances = None, 
        class_maps: List[Tensor] = None, 
        is_training: bool = True,
    ) -> List[Tensor]:
        """
        Compute instance evidence logits for all FPN levels.

        Parameters
        ----------
        features:
            List of FPN feature maps.

        Returns
        -------
        List[Tensor]
            Per-level instance logits, each with shape (B, 1, H, W).
        """
        tower_features = self.tower(features)

        pred_inst_embeddings: List[Tensor] = []

        for feature in tower_features:
            pred_inst_embeddings.append(
                self.scale(
                    self.predictor(feature)
                )
            )

        if is_training and gt_instances is not None:
            instance_centre_gts = [
                {
                    'level': inst.level,
                    'image_index': inst.image_index,
                    'feature_y': inst.feature_y,
                    'feature_x': inst.feature_x,
                    'class_id': inst.class_id,
                }
                for inst in gt_instances
            ]
            pred_instances = self.generate_instance_predictions(
                embeddings=pred_inst_embeddings,
                instance_centres=instance_centre_gts,
            )
        # '''Below is a crucial path for debugging to analyse individual performance of cls or inst head'''
        # elif not is_training and gt_instances is not None:
        #     print("Using GT Centres during Eval!")
        #     instance_centre_gts = [
        #         {
        #             'level': inst.level,
        #             'image_index': inst.image_index,
        #             'feature_y': inst.feature_y,
        #             'feature_x': inst.feature_x,
        #             'class_id': inst.class_id,
        #         }
        #         for inst in gt_instances
        #     ]
        #     pred_instances = self.generate_instance_predictions(
        #         embeddings=pred_inst_embeddings,
        #         instance_centres=instance_centre_gts,
        #     )

        elif not is_training and class_maps is not None:
            instance_centre_preds = self.get_instance_centres_from_map(class_maps, threshold=0.1)
            pred_instances = self.generate_instance_predictions(
                embeddings=pred_inst_embeddings,
                instance_centres=instance_centre_preds,
            )
        
        # pred_instances is a list of Instances objects, each containing the predicted instance information and the similarity maps.
        return pred_instances, pred_inst_embeddings


__all__ = [
    "EvidenceInstanceHead",
]