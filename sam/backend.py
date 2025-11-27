# sam_backend.py
# Minimal SAM wrapper for rectangles + (positive/negative) point prompts.
from __future__ import annotations
import os
from typing import Optional, Tuple
import numpy as np
class SamEngine:
    def __init__(self, model_type: str = "vit_l", checkpoint_path: str = "checkpoints/vit_l_lm.pth", device: Optional[str] = None):
        # Lazy import to avoid startup lag
        try:
            import torch
            from segment_anything import sam_model_registry, SamPredictor  # type: ignore
        except ImportError as e:
             raise ImportError(
                "Install Segment Anything:\n"
                "  pip install git+https://github.com/facebookresearch/segment-anything.git"
            ) from e

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
        if model_type not in ("vit_b", "vit_l", "vit_h"):
            raise ValueError("model_type must be one of: 'vit_b','vit_l','vit_h'")

        self.device = device
        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device=device)
        self.predictor = SamPredictor(sam)
        self._hw: Optional[Tuple[int, int]] = None

    def set_image(self, rgb: np.ndarray):
        """rgb: uint8 (H,W,3) RGB"""
        self.predictor.set_image(rgb)
        self._hw = rgb.shape[:2]

    def predict(
        self,
        boxes_xyxy: np.ndarray,                 # (N,4) float32 [x0,y0,x1,y1]
        pts_xy: Optional[np.ndarray] = None,    # (K,2) float32 [x,y]
        pts_labels: Optional[np.ndarray] = None,# (K,) int {1=pos,0=neg}
        multimask_output: bool = False
    ) -> np.ndarray:
        """Returns a boolean union mask from all prompts."""
        if self._hw is None:
            raise RuntimeError("Image not set in SAM engine.")
        H, W = self._hw
        have_boxes = boxes_xyxy is not None and boxes_xyxy.size > 0
        have_pts   = pts_xy is not None and pts_labels is not None and pts_xy.size > 0

        if not have_boxes and not have_pts:
            return np.zeros((H, W), dtype=bool)

        union = None

        def _accum(m: np.ndarray):
            nonlocal union
            union = m if union is None else np.logical_or(union, m)

        if have_boxes:
            for i in range(boxes_xyxy.shape[0]):
                box = boxes_xyxy[i][None, :]
                masks, scores, _ = self.predictor.predict(
                    point_coords=(pts_xy if have_pts else None),
                    point_labels=(pts_labels if have_pts else None),
                    box=box,
                    multimask_output=multimask_output
                )
                m = masks[0] if not multimask_output else masks[np.argmax(scores)]
                _accum(m)
        else:
            masks, scores, _ = self.predictor.predict(
                point_coords=pts_xy, point_labels=pts_labels, box=None, multimask_output=multimask_output
            )
            m = masks[0] if not multimask_output else masks[np.argmax(scores)]
            _accum(m)

        return union if union is not None else np.zeros((H, W), dtype=bool)
