# =============================================================================
# FILE: pipeline.py
# CATEGORY: ARCH
# PURPOSE: End-to-end TriFoodNet orchestration for inference, checkpoint I/O, and joint loss wiring.
# DEPENDENCIES: item_processing.py, losses.py, stage1_qwen.py, stage2_sam.py, stage3_icl.py
# USED BY: benchmark_runtime.py, check_trainable.py, run_dev_inference.py, run_single_inference.py, train_joint.py, validate_pipeline_contracts.py, visualize_val_predictions.py
# KEY CLASSES/FUNCTIONS: PriceLookup, FoodItem, PipelineOutput, TriFoodNet, _ms, _trainable_state_dict, _load_compatible_state_dict
# LAST MODIFIED: 2026-03-21T14:36:20.391748+00:00
# SNAPSHOT NOTES: no major inline issues detected during snapshot generation
# =============================================================================
"""
trifoodnet/models/pipeline.py
──────────────────────────────
TriFoodNet — Full three-stage end-to-end pipeline.

  Stage 1 (QwenGrounder)   → bounding boxes + coarse labels
  Stage 2 (SAMSegmenter)   → pixel masks per box
  Stage 3 (FoodClassifier or official PictSure wrapper)
                        → fine-grained class + price lookup

The pipeline supports:
  • Independent inference (call stage-by-stage)
  • End-to-end inference (call pipeline.run())
  • Joint training (pipeline.forward() returns all losses)
  • Curriculum learning for Stage 2 (GT boxes vs predicted boxes)
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image

from item_processing import masked_crop_from_pil

try:
    from .stage1_qwen import QwenGrounder, parse_detections
    from .stage2_sam import SAM3Segmenter
    from .stage3_icl import FoodClassifier
except ImportError:
    from stage1_qwen import QwenGrounder, parse_detections
    from stage2_sam import SAM3Segmenter
    from stage3_icl import FoodClassifier
try:
    from .losses import Stage3Loss
except ImportError:
    from losses import Stage3Loss


# ──────────────────────────────────────────────────────────────────────────────
# Price lookup  (configurable at runtime)
# ──────────────────────────────────────────────────────────────────────────────

class PriceLookup:
    """Simple dict-backed price table.  Load from JSON or set programmatically."""

    def __init__(self, price_table: Optional[Dict[str, float]] = None):
        self._table: Dict[str, float] = price_table or {}

    def get_price(self, class_name: str, default: Optional[float] = None) -> float:
        """Price of a class. With a price table loaded, a missing class is an error."""
        if class_name in self._table:
            return self._table[class_name]
        if default is not None:
            return default
        if not self._table:
            return 0.0      # no table loaded: the pipeline is only being used for detection
        raise KeyError(f"no price for class {class_name!r}")

    def load_json(self, path: str):
        import json
        with open(path) as f:
            self._table = json.load(f)

    def set_price(self, class_name: str, price: float):
        self._table[class_name] = price


# ──────────────────────────────────────────────────────────────────────────────
# Output dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FoodItem:
    box:        List[float]
    mask:       Optional[torch.Tensor]   # [H, W] bool
    label:      str
    confidence: float
    price:      float = 0.0
    # Diagnostic: classes the Stage 3 cosine retriever surfaced for this query
    # before the transformer made its pick. Populated by pipeline.run when the
    # underlying FoodClassifier exposes last_candidate_class_names. Used by
    # eval_harness to compute stage3_retrieval_recall@K vs stage3_acc separately.
    candidate_classes: List[str] = field(default_factory=list)

@dataclass
class PipelineOutput:
    items:            List[FoodItem]
    total_price:      float
    latency_ms:       Dict[str, float]   # {"stage1": ..., "stage2": ..., "stage3": ..., "total": ...}
    raw_detections:   List[Dict]         # Stage 1 raw output
    image_id:         Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

# --- Snapshot note: Top-level orchestrator that chains the three stages for inference and joint loss computation. ---
class TriFoodNet(nn.Module):
    """
    Full TriFoodNet inference + training pipeline.

    Parameters
    ----------
    stage1       : QwenGrounder
    stage2       : SAM3Segmenter
    stage3       : FoodClassifier
    price_lookup : PriceLookup (optional)
    """

    def __init__(
        self,
        stage1:       QwenGrounder,
        stage2:       SAM3Segmenter,
        stage3:       FoodClassifier,
        price_lookup: Optional[PriceLookup] = None,
        debug:        bool = False,
    ):
        super().__init__()
        self.stage1       = stage1
        self.stage2       = stage2
        self.stage3       = stage3
        self.price_lookup = price_lookup or PriceLookup()
        self.debug        = bool(debug)
        # NaN/Inf accounting. Train mode counts and zeros; eval mode (strict_finite=True)
        # raises so dev/test metrics are never silently corrupted.
        self._nan_counts: Dict[str, int] = {
            "stage1": 0,
            "stage2": 0,
            "stage2_internal": 0,  # propagated from segmentation_loss zero-fill events
            "stage3": 0,
            "total": 0,
        }
        self._strict_finite: bool = False

    def reset_nan_counts(self):
        for key in self._nan_counts:
            self._nan_counts[key] = 0

    def get_nan_counts(self) -> Dict[str, int]:
        return dict(self._nan_counts)

    def _safe_loss(self, loss: torch.Tensor, name: str) -> torch.Tensor:
        if torch.isfinite(loss).all():
            return loss
        self._nan_counts[name] = self._nan_counts.get(name, 0) + 1
        if self._strict_finite:
            raise RuntimeError(
                f"Non-finite {name} loss in strict mode (loss={loss.detach().cpu()}). "
                "Eval/test runs must hard-fail on NaN — fix the upstream cause."
            )
        return loss.detach().new_zeros(())

    # ── single-image inference ────────────────────────────────────────────────

    @torch.inference_mode()
    def run(
        self,
        pil_image:         Image.Image,
        nms_iou_threshold: float = 0.5,
        score_threshold:   float = 0.5,
        top_k_classes:     int   = 1,
        image_id:          Optional[str] = None,
    ) -> PipelineOutput:
        """
        Full end-to-end inference on one PIL dish image.
        Target < 2000ms total latency.
        """
        t0 = time.perf_counter()

        # ── Stage 1: Visual grounding ──────────────────────────────────────
        t1_start = time.perf_counter()
        detections_list = self.stage1.generate_detections([pil_image])
        detections = detections_list[0] if detections_list else []
        t1_end = time.perf_counter()

        if not detections:
            if self.debug:
                print("[Pipeline Debug] Zero detections from Stage 1.")
            return PipelineOutput(
                items=[], total_price=0.0,
                latency_ms={"stage1": _ms(t1_start, t1_end), "stage2": 0, "stage3": 0,
                            "total": _ms(t0, t1_end)},
                raw_detections=[],
                image_id=image_id,
            )

        # ── Stage 2: Segmentation ─────────────────────────────────────────
        t2_start = time.perf_counter()

        import numpy as np
        img_np = np.array(pil_image)
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(next(self.stage2.parameters()).device)

        boxes = torch.tensor(
            [d["box"] for d in detections], dtype=torch.float32
        ).to(img_tensor.device)

        seg_output = self.stage2.predict(
            img_tensor, [boxes],
            nms_iou_threshold=nms_iou_threshold,
            score_threshold=score_threshold,
        )
        masks = seg_output["pred_masks"][0]    # list of [H,W] bool tensors
        kept_indices = seg_output.get("kept_indices", [[]])[0]
        t2_end = time.perf_counter()

        # ── Stage 3: Classification ───────────────────────────────────────
        t3_start = time.perf_counter()
        items: List[FoodItem] = []

        detection_mask_pairs = []
        if masks and kept_indices:
            for det_idx, mask in zip(kept_indices, masks):
                if det_idx < len(detections):
                    detection_mask_pairs.append((detections[det_idx], mask.detach().cpu()))

        # Fallback: if SAM3 filtered everything out but Stage 1 had boxes, 
        # we MUST still classify the Stage 1 boxes (no-mask fallback).
        if not detection_mask_pairs and detections:
            if self.debug:
                print(f"[Pipeline Debug] SAM3 returned 0 kept_indices for {len(detections)} detections. Falling back to all boxes.")
            detection_mask_pairs = [(det, None) for det in detections]

        for det, mask in detection_mask_pairs:
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            crop = (
                masked_crop_from_pil(pil_image, mask, det["box"])
                if mask is not None
                else pil_image.crop((x1, y1, x2, y2))
            )

            preds = self.stage3.classify(
                crop,
                device=img_tensor.device.type,
                top_k=top_k_classes,
            )
            best_class, confidence = preds[0] if preds else (det.get("label", "unknown"), 0.0)
            price = self.price_lookup.get_price(best_class)
            # Read the per-query candidate-class list the cosine retriever
            # populated inside stage3.classify(). Empty list (default) is fine
            # — eval_harness silently skips the diagnostic when it's empty.
            candidate_classes = list(getattr(self.stage3, "last_candidate_class_names", []) or [])

            items.append(FoodItem(
                box=det["box"],
                mask=mask,
                label=best_class,
                confidence=confidence,
                price=price,
                candidate_classes=candidate_classes,
            ))

        t3_end = time.perf_counter()
        total_price = sum(it.price for it in items)

        return PipelineOutput(
            items=items,
            total_price=total_price,
            latency_ms={
                "stage1": _ms(t1_start, t1_end),
                "stage2": _ms(t2_start, t2_end),
                "stage3": _ms(t3_start, t3_end),
                "total":  _ms(t0, t3_end),
            },
            raw_detections=detections,
            image_id=image_id,
        )

    # ── batched inference for dev eval ────────────────────────────────────────

    @torch.inference_mode()
    def run_batched(
        self,
        pil_images: List[Image.Image],
        image_ids: Optional[List[Optional[str]]] = None,
        nms_iou_threshold: float = 0.5,
        score_threshold: float = 0.5,
        top_k_classes: int = 1,
        stage1_chunk_size: int = 8,
    ) -> List[PipelineOutput]:
        """Batched end-to-end inference. Main win: Stage 1 (Qwen autoregressive
        generation) runs on chunks of `stage1_chunk_size` images at once instead
        of per-image. Per-call overhead is amortized → ~5× speedup on dev eval.

        Stages 2 + 3 stay per-image because each image has variable detection
        counts and the per-image cost is already small relative to Stage 1.

        Returns one PipelineOutput per input image, in the same order.
        """
        if image_ids is None:
            image_ids = [None] * len(pil_images)
        assert len(image_ids) == len(pil_images), \
            f"len(image_ids)={len(image_ids)} != len(pil_images)={len(pil_images)}"

        # ── Stage 1 BATCHED: chunk through Qwen.generate ─────────────────────
        t1_start = time.perf_counter()
        all_detections: List[List[Dict]] = []
        for chunk_start in range(0, len(pil_images), stage1_chunk_size):
            chunk = pil_images[chunk_start : chunk_start + stage1_chunk_size]
            chunk_dets = self.stage1.generate_detections(chunk)
            all_detections.extend(chunk_dets)
        t1_total_sec = time.perf_counter() - t1_start
        # Amortize stage1 latency across all images for per-image latency reporting.
        stage1_per_image_ms = (t1_total_sec * 1000.0) / max(len(pil_images), 1)

        # ── Stages 2 + 3 PER-IMAGE ───────────────────────────────────────────
        outputs: List[PipelineOutput] = []
        import numpy as np
        for pil_image, detections, image_id in zip(pil_images, all_detections, image_ids):
            if not detections:
                outputs.append(PipelineOutput(
                    items=[], total_price=0.0,
                    latency_ms={"stage1": stage1_per_image_ms, "stage2": 0, "stage3": 0,
                                "total": stage1_per_image_ms},
                    raw_detections=[], image_id=image_id,
                ))
                continue

            # Stage 2
            t2_start = time.perf_counter()
            img_np = np.array(pil_image)
            img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float() / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(next(self.stage2.parameters()).device)
            boxes = torch.tensor([d["box"] for d in detections], dtype=torch.float32).to(img_tensor.device)
            seg_output = self.stage2.predict(
                img_tensor, [boxes],
                nms_iou_threshold=nms_iou_threshold,
                score_threshold=score_threshold,
            )
            masks = seg_output["pred_masks"][0]
            kept_indices = seg_output.get("kept_indices", [[]])[0]
            t2_end = time.perf_counter()

            # Stage 3
            t3_start = time.perf_counter()
            detection_mask_pairs = []
            if masks and kept_indices:
                for det_idx, mask in zip(kept_indices, masks):
                    if det_idx < len(detections):
                        detection_mask_pairs.append((detections[det_idx], mask.detach().cpu()))
            if not detection_mask_pairs and detections:
                detection_mask_pairs = [(det, None) for det in detections]

            items: List[FoodItem] = []
            for det, mask in detection_mask_pairs:
                x1, y1, x2, y2 = [int(v) for v in det["box"]]
                crop = (
                    masked_crop_from_pil(pil_image, mask, det["box"])
                    if mask is not None
                    else pil_image.crop((x1, y1, x2, y2))
                )
                preds = self.stage3.classify(
                    crop, device=img_tensor.device.type, top_k=top_k_classes,
                )
                best_class, confidence = preds[0] if preds else (det.get("label", "unknown"), 0.0)
                price = self.price_lookup.get_price(best_class)
                candidate_classes = list(getattr(self.stage3, "last_candidate_class_names", []) or [])
                items.append(FoodItem(
                    box=det["box"], mask=mask, label=best_class,
                    confidence=confidence, price=price,
                    candidate_classes=candidate_classes,
                ))
            t3_end = time.perf_counter()

            outputs.append(PipelineOutput(
                items=items, total_price=sum(it.price for it in items),
                latency_ms={
                    "stage1": stage1_per_image_ms,
                    "stage2": _ms(t2_start, t2_end),
                    "stage3": _ms(t3_start, t3_end),
                    "total":  stage1_per_image_ms + _ms(t2_start, t3_end),
                },
                raw_detections=detections, image_id=image_id,
            ))

        return outputs

    # ── joint training forward ────────────────────────────────────────────────

    def forward(
        self,
        batch:         dict,
        use_gt_boxes:  bool = True,
        loss_weights:  Tuple[float, float, float] = (1.0, 1.0, 1.0),
        stage3_loss_fn: Optional[Stage3Loss] = None,
        strict_finite: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Joint training forward pass.

        Parameters
        ----------
        batch         : collated batch from FoodDataset("full")
        use_gt_boxes  : True  → use GT boxes as SAM prompts (curriculum epoch 1)
                        False → use Stage 1 predicted boxes
        loss_weights  : (lambda1, lambda2, lambda3)
        strict_finite : True → raise on any non-finite per-stage or total loss
                        (use for dev/test eval). False → swallow + count
                        (use for train so a single bad batch doesn't kill the run).

        Returns
        -------
        dict with keys: loss_stage1, loss_stage2, loss_stage3, loss_total
        """
        self._strict_finite = bool(strict_finite)
        try:
            lam1, lam2, lam3 = loss_weights
            loss_device = batch["images"].device if "images" in batch else next(self.stage2.parameters()).device

            # Stage 1 forward (returns HF loss)
            s1_out = self.stage1(
                input_ids      = batch["input_ids"],
                attention_mask = batch["attention_mask"],
                pixel_values   = batch.get("pixel_values"),
                image_grid_thw = batch.get("image_grid_thw"),
                video_grid_thw = batch.get("video_grid_thw"),
                labels         = batch.get("s1_labels"),
            )
            loss1 = s1_out.loss if s1_out.loss is not None else torch.zeros((), device=loss_device)
            loss1 = self._safe_loss(loss1, "stage1")
            stage1_metrics = {"stage1/lm_loss": float(loss1.detach().item())}

            # Teacher forcing uses GT boxes during training. Inference/eval can switch
            # to Qwen-generated boxes by setting use_gt_boxes=False — but in that
            # case the predicted boxes are NOT aligned with the GT mask order, so
            # the per-mask loss in stage2_sam.forward would zip predictions against
            # mismatched GT masks. We pass gt_masks=None in that case so Stage 2
            # runs forward-only (returns predictions for the predicted boxes, no
            # supervised loss on them). This avoids a real correctness bug found
            # in code review.
            if use_gt_boxes:
                prompt_boxes = batch["boxes"]
                s2_gt_masks = batch.get("masks")
            else:
                prompt_boxes = self._stage1_prompt_boxes(batch["pil_images"], batch["boxes"])
                s2_gt_masks = None
            s2_out = self.stage2(
                pixel_values = batch["images"],
                input_boxes  = prompt_boxes,
                gt_masks     = s2_gt_masks,
            )
            loss2 = self._safe_loss(s2_out["loss"], "stage2")
            stage2_loss_info = s2_out.get("loss_info", {})
            # Surface internal NaN events from segmentation_loss (which zero-fills per-mask)
            self._nan_counts["stage2_internal"] = self._nan_counts.get("stage2_internal", 0) + int(
                stage2_loss_info.get("nonfinite_count", 0) or 0
            )
            stage2_metrics = {
                "stage2/bce_loss": float(stage2_loss_info.get("bce", 0.0)),
                "stage2/dice_loss": float(stage2_loss_info.get("dice", 0.0)),
                "stage2/loss": float(loss2.detach().item()),
            }

            # Stage 3 forward (episodic — only if episode data present)
            loss3 = torch.zeros((), device=loss_device)
            stage3_metrics = {
                "stage3/ce_loss": 0.0,
                "stage3/acc": 0.0,
            }
            if "support_images" in batch and "support_labels" in batch:
                logits = self.stage3(
                    support_images = batch["support_images"],
                    query_images   = batch["query_images"],
                    support_labels = batch["support_labels"],
                )
                if stage3_loss_fn is not None:
                    loss3, stage3_loss_info = stage3_loss_fn(
                        logits,
                        batch["query_labels"],
                        sample_per_class=batch.get("episode_class_counts"),
                    )
                    loss3 = self._safe_loss(loss3, "stage3")
                    stage3_metrics = {
                        "stage3/ce_loss": float(stage3_loss_info["ce"]),
                        "stage3/acc": float(stage3_loss_info["acc"]),
                    }
                else:
                    import torch.nn.functional as F
                    loss3 = F.cross_entropy(logits, batch["query_labels"])
                    loss3 = self._safe_loss(loss3, "stage3")
                    stage3_metrics = {
                        "stage3/ce_loss": float(loss3.detach().item()),
                        "stage3/acc": float((logits.argmax(dim=-1) == batch["query_labels"]).float().mean().item()),
                    }

            loss_total = self._safe_loss(lam1 * loss1 + lam2 * loss2 + lam3 * loss3, "total")
            metrics = {
                **stage1_metrics,
                **stage2_metrics,
                **stage3_metrics,
                "joint/loss": float(loss_total.detach().item()),
            }

            return {
                "loss_stage1": loss1,
                "loss_stage2": loss2,
                "loss_stage3": loss3,
                "loss_total":  loss_total,
                "metrics": metrics,
            }
        finally:
            self._strict_finite = False

    # ── serialization ─────────────────────────────────────────────────────────

    def save(self, checkpoint_dir: str):
        import os
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.stage1.save_lora(os.path.join(checkpoint_dir, "stage1_lora"))
        torch.save(
            _trainable_state_dict(self.stage2),
            os.path.join(checkpoint_dir, "stage2.pt"),
        )
        torch.save(
            _trainable_state_dict(self.stage3),
            os.path.join(checkpoint_dir, "stage3.pt"),
        )
        print(f"[TriFoodNet] Checkpoint saved to {checkpoint_dir}")

    def load(self, checkpoint_dir: str):
        import os
        # Load Stage 1 LoRA (safe for quantized base)
        s1_path = os.path.join(checkpoint_dir, "stage1_lora")
        if os.path.exists(s1_path):
            self.stage1.load_lora(s1_path)
            
        # Load Stage 2 (Selective)
        s2_path = os.path.join(checkpoint_dir, "stage2.pt")
        if os.path.exists(s2_path):
            try:
                s2_state = torch.load(s2_path, map_location="cpu")
                loaded_keys = _load_compatible_state_dict(self.stage2, s2_state)
                if loaded_keys == 0:
                    print("[TriFoodNet] Stage 2 checkpoint had no compatible weights to load.")
            except Exception as e:
                print(f"[TriFoodNet] Skipping Stage 2 weight load (likely quantization mismatch): {e}")
                
        # Load Stage 3 full trainable state when available. Fall back to the
        # older transformer-only checkpoint format for backward compatibility.
        s3_full_path = os.path.join(checkpoint_dir, "stage3.pt")
        if os.path.exists(s3_full_path):
            try:
                s3_state = torch.load(s3_full_path, map_location="cpu")
                loaded_keys = _load_compatible_state_dict(self.stage3, s3_state)
                if loaded_keys == 0:
                    print("[TriFoodNet] Stage 3 checkpoint had no compatible weights to load.")
            except Exception as e:
                print(f"[TriFoodNet] Skipping Stage 3 weight load: {e}")
        s3_path = os.path.join(checkpoint_dir, "stage3_icl.pt")
        if os.path.exists(s3_path):
            try:
                stage3_icl = getattr(self.stage3.icl, "_orig_mod", self.stage3.icl)
                s3_state = torch.load(s3_path, map_location="cpu")
                loaded_keys = _load_compatible_state_dict(stage3_icl, s3_state)
                if loaded_keys == 0:
                    print("[TriFoodNet] Stage 3 checkpoint had no compatible weights to load.")
            except Exception as e:
                print(f"[TriFoodNet] Skipping Stage 3 weight load: {e}")
        print(f"[TriFoodNet] Checkpoint load sequence complete from {checkpoint_dir}")

    def _stage1_prompt_boxes(self, pil_images: List[Image.Image], fallback_boxes: List[torch.Tensor]) -> List[torch.Tensor]:
        detections = self.stage1.generate_detections(list(pil_images))
        predicted_boxes: List[torch.Tensor] = []
        for dets, fallback in zip(detections, fallback_boxes):
            if dets:
                predicted_boxes.append(
                    torch.tensor([det["box"] for det in dets], dtype=torch.float32, device=fallback.device)
                )
            else:
                predicted_boxes.append(fallback)
        return predicted_boxes


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _ms(t_start: float, t_end: float) -> float:
    return round((t_end - t_start) * 1000, 2)


def _trainable_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    trainable_names = {
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }
    return {
        name: tensor.detach().cpu()
        for name, tensor in module.state_dict().items()
        if name in trainable_names
    }


def _load_compatible_state_dict(module: nn.Module, state_dict: Dict[str, torch.Tensor]) -> int:
    current_state = module.state_dict()
    compatible = {
        name: tensor
        for name, tensor in state_dict.items()
        if name in current_state and current_state[name].shape == tensor.shape
    }
    if compatible:
        module.load_state_dict(compatible, strict=False)
    return len(compatible)
