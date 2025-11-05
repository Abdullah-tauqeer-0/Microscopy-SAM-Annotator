from __future__ import annotations
import os, json, math, time
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None

# Try multiple SAM backends gracefully
_SamPredictor = None
try:
    from segment_anything import SamPredictor as _SamPredictor  # type: ignore
except Exception:
    pass

# Fallback OpenCV is used for color-space features
import cv2

from .session import ensure_session_dirs, read_cfg, write_cfg
from .seed_store import SeedStore

def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img]*3, axis=-1)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    # Assume BGR commonly from cv2.imread
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def _resize_mask(mask: np.ndarray, shape_hw: Tuple[int,int]) -> np.ndarray:
    H, W = shape_hw
    if mask.shape[:2] == (H, W):
        return (mask > 0).astype('uint8')
    m = cv2.resize((mask>0).astype('uint8'), (W, H), interpolation=cv2.INTER_NEAREST)
    return (m>0).astype('uint8')

class _TinyHead(nn.Module):
    def __init__(self, in_ch: int = 256):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, kernel_size=1)
    def forward(self, x):
        return self.conv(x)

class HfbaEngine:
    """Lightweight HFBA engine: seeds -> zero-shot prototype -> optional tiny head finetune."""
    def __init__(self, output_dir: str, session_name: Optional[str] = None, device: Optional[str] = None):
        self.paths = ensure_session_dirs(output_dir, session_name)
        self.seed_store = SeedStore(self.paths['seeds_dir'])
        self.prototype = None  # (C,) prototype in feature space
        self.bg_prototype = None
        self._head = None  # torch.nn.Module
        self._head_path = None
        self._sam_predictor = None  # optional, if available
        self._embed_cache = {}  # image_path -> (feat_tensor [1,C,h,w], H, W)
        self._device = device or ('cuda' if (torch and torch.cuda.is_available()) else 'cpu')
        self._feat_dim = 256  # assume SAM ViT-B embedding channels; will adapt on first use
        self._last_feat_hw = None

    # --------- SAM predictor plumbing ----------
    def set_sam_predictor(self, predictor):
        self._sam_predictor = predictor

    def _get_sam_predictor(self):
        return self._sam_predictor

    def _get_image_features(self, image_rgb: np.ndarray, image_path: Optional[str] = None):
        """Return (feat, H, W) where feat is torch tensor [1,C,h,w]; upsample will be handled outside.
        Fallback to simple Lab color features if SAM predictor/torch is not available.
        """
        use_sam = (torch is not None) and (_SamPredictor is not None) and (self._sam_predictor is not None)
        H, W = image_rgb.shape[:2]
        if use_sam:
            key = image_path or f"mem:{id(image_rgb)}"
            if key in self._embed_cache:
                return self._embed_cache[key]
            self._sam_predictor.set_image(image_rgb)
            try:
                emb = self._sam_predictor.get_image_embedding()  # [1,C,h,w]
            except Exception:
                # some forks: predictor.features; fallback: not available
                emb = None
            if emb is not None and torch is not None:
                self._feat_dim = emb.shape[1]
                self._last_feat_hw = (emb.shape[2], emb.shape[3])
                self._embed_cache[key] = (emb.detach().to(self._device), H, W)
                return self._embed_cache[key]
        # Fallback: Lab+xy features in numpy -> torch tensor [1,C,h,w]
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        ys /= max(H, 1); xs /= max(W, 1)
        feat_np = np.dstack([lab, xs, ys])  # [H,W,5]
        if torch is None:
            # last resort: return numpy packaged like torch
            feat = feat_np.transpose(2,0,1)[None, ...]  # [1,5,H,W]
            self._feat_dim = feat.shape[1]
            self._last_feat_hw = (H, W)
            return feat, H, W
        feat = torch.from_numpy(feat_np.transpose(2,0,1))[None, ...].to(self._device)
        self._feat_dim = feat.shape[1]
        self._last_feat_hw = (H, W)
        return feat, H, W

    # --------- Prototypes (zero-shot) ----------
    def compute_prototypes(self) -> bool:
        seeds = self.seed_store.load_all()
        if not seeds:
            self.prototype = None; self.bg_prototype = None
            return False
        vecs, vecs_bg = [], []
        for image_path, mask, _ in seeds:
            if not os.path.exists(image_path):
                continue
            bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if bgr is None: 
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat, H, W = self._get_image_features(rgb, image_path=image_path)
            if torch is None:
                # numpy path
                m = _resize_mask(mask, (H,W)).astype(bool)
                f = feat[0, :, :, :]  # [C,H,W]
                fg = f[:, m].mean(axis=1)
                bg = f[:, ~m].mean(axis=1) if (~m).any() else None
            else:
                m = torch.from_numpy(_resize_mask(mask, (H,W))).to(feat.device).bool()
                f = feat[0]  # [C,h,w] potentially lower-res; upsample to H,W if needed
                if f.shape[1:] != m.shape:
                    f = F.interpolate(f[None, ...], size=m.shape, mode='bilinear', align_corners=False)[0]
                fg = f[:, m].mean(dim=1)
                bg = f[:, ~m].mean(dim=1) if (~m).any() else None
                fg = fg.detach().cpu().numpy()
                bg = bg.detach().cpu().numpy() if bg is not None else None
            vecs.append(fg)
            if bg is not None: vecs_bg.append(bg)
        if not vecs:
            self.prototype = None; self.bg_prototype = None
            return False
        self.prototype = np.mean(np.stack(vecs, axis=0), axis=0)
        self.bg_prototype = np.mean(np.stack(vecs_bg, axis=0), axis=0) if vecs_bg else None
        return True

    def predict_zero_shot(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        PerSAM-style self-prompting zero-shot:
        1) build a prototype-based heatmap,
        2) generate positive/negative points (+ box),
        3) run SAM's mask decoder with those prompts.
        Falls back to prototype-thresholding if SAM predictor isn't available.
        """
        pred = self._get_sam_predictor()
        try:
            heat = self._heatmap_from_prototype(image_rgb)
        except Exception:
            heat = None

        if pred is not None and heat is not None:
            try:
                # Ensure the predictor has the current image
                pred.set_image(image_rgb)
                box, pts, labs = self._self_prompt_from_heatmap(heat, k_pos=8, k_neg=8)
                masks, scores, logits = pred.predict(
                    point_coords=pts if len(pts) else None,
                    point_labels=labs if len(pts) else None,
                    box=box if len(box) else None,
                    multimask_output=True
                )
                if masks is None or len(masks) == 0:
                    raise RuntimeError("SAM returned no masks")
                # pick the mask that best aligns with our heatmap
                if heat is not None:
                    quals = [float(heat[m > 0].mean()) if (m > 0).any() else 0.0 for m in masks]
                    best = int(np.argmax(quals))
                else:
                    best = int(np.argmax(scores))
                m = (masks[best] > 0).astype('uint8')
                # small cleanups
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
                return m
            except Exception:
                # fall back to prototype-thresholding
                pass

        # --- Fallback: original prototype thresholding path ---
        if heat is None:
            # last resort: reuse the old branch
            return super(HfbaEngine, self).predict_zero_shot(image_rgb)  # if you kept it; else inline the old code
        m = (heat > 0.5).astype('uint8')
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        return m

        if self.prototype is None:
            ok = self.compute_prototypes()
            if not ok:
                raise RuntimeError("No seeds available to compute prototypes.")
        feat, H, W = self._get_image_features(image_rgb, image_path=None)
        if torch is None:
            f = feat[0]  # [C,H,W]
            C, HH, WW = f.shape
            proto = self.prototype.reshape(C,1,1)
            sim = (f * proto).sum(axis=0) / (np.linalg.norm(f, axis=0) * (np.linalg.norm(self.prototype) + 1e-6) + 1e-6)
            sim = (sim - sim.min()) / (sim.max() - sim.min() + 1e-6)
            mask = (sim > 0.5).astype('uint8')
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
            return mask
        else:
            f = feat[0]  # [C,h,w]
            C, hh, ww = f.shape
            proto = torch.from_numpy(self.prototype).to(f.device).float().view(C,1,1)
            # cosine similarity
            f_n = F.normalize(f, dim=0)
            p_n = F.normalize(proto, dim=0)
            sim = (f_n * p_n).sum(dim=0, keepdim=True)  # [1,h,w]
            sim_up = F.interpolate(sim[None, ...], size=(H,W), mode='bilinear', align_corners=False)[0,0]
            sim_up = (sim_up - sim_up.min()) / (sim_up.max() - sim_up.min() + 1e-6)
            mask = (sim_up > 0.5).float()
            mask = mask.detach().cpu().numpy().astype('uint8')
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
            return mask

    # --------- Finetune tiny head (frozen features) ----------
    def _prepare_model(self, in_ch: int) -> None:
        if torch is None:
            return
        if self._head is None:
            self._head = _TinyHead(in_ch).to(self._device)

    def _seed_batches(self, seeds: List[Tuple[str,np.ndarray,Dict[str,Any]]], batch_size: int = 1):
        # Simple generator over seeds -> (feat, mask)
        for image_path, mask, _ in seeds:
            bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat, H, W = self._get_image_features(rgb, image_path=image_path)
            if torch is None:
                continue
            f = feat  # [1,C,h,w]
            C = f.shape[1]
            self._prepare_model(C)
            m = torch.from_numpy(_resize_mask(mask, (H,W))).to(f.device).float()[None, None, :, :]
            f_up = F.interpolate(f, size=(H,W), mode='bilinear', align_corners=False)
            yield f_up, m

    def finetune_head(self, steps: int = 100, lr: float = 1e-3) -> Optional[str]:
        if torch is None:
            return None
        seeds = self.seed_store.load_all()
        if len(seeds) < 3:
            return None
        # Prepare model
        # Peek a feature to get channels
        for image_path, mask, _ in seeds:
            bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat, H, W = self._get_image_features(rgb, image_path=image_path)
            C = feat.shape[1] if torch.is_tensor(feat) else feat.shape[1]
            self._prepare_model(C)
            break
        if self._head is None:
            return None
        opt = torch.optim.Adam(self._head.parameters(), lr=lr)
        def dice_loss(logit, target, eps=1e-6):
            prob = torch.sigmoid(logit)
            num = 2*(prob*target).sum()+eps
            den = prob.sum()+target.sum()+eps
            return 1 - num/den
        bce = nn.BCEWithLogitsLoss()
        step = 0
        for epoch in range(max(1, steps//10)):
            for f_up, m in self._seed_batches(seeds):
                opt.zero_grad()
                logit = self._head(f_up)
                loss = 0.5*dice_loss(logit, m) + 0.5*bce(logit, m)
                loss.backward()
                opt.step()
                step += 1
                if step >= steps:
                    break
            if step >= steps:
                break
        # Save
        models_dir = Path(self.paths['models_dir'])
        models_dir.mkdir(parents=True, exist_ok=True)
        out = models_dir / f"hfba_head_{int(time.time())}.pt"
        torch.save(self._head.state_dict(), out)
        self._head_path = str(out)
        # Update cfg
        cfg = read_cfg(self.paths['cfg_path'])
        cfg['model_path'] = self._head_path
        write_cfg(self.paths['cfg_path'], cfg)
        return self._head_path

    def has_head(self) -> bool:
        return self._head is not None or (self._head_path and os.path.exists(self._head_path))

    def load_head_if_any(self) -> bool:
        if torch is None:
            return False
        if self._head is None and self._head_path and os.path.exists(self._head_path):
            # Try to infer in_ch from stored state dict
            sd = torch.load(self._head_path, map_location=self._device)
            in_ch = None
            for k, v in sd.items():
                if k.endswith("weight") and v.ndim == 4:
                    in_ch = v.shape[1]
                    break
            if in_ch is None:
                return False
            self._prepare_model(in_ch)
            self._head.load_state_dict(sd)
            self._head.eval()
            return True
        return self._head is not None

    def predict_with_head(self, image_rgb: np.ndarray) -> np.ndarray:
        if torch is None:
            # fallback to zero-shot
            return self.predict_zero_shot(image_rgb)
        if not self.load_head_if_any():
            return self.predict_zero_shot(image_rgb)
        feat, H, W = self._get_image_features(image_rgb, image_path=None)
        if not torch.is_tensor(feat):
            return self.predict_zero_shot(image_rgb)
        f_up = F.interpolate(feat, size=(H,W), mode='bilinear', align_corners=False)
        with torch.no_grad():
            logit = self._head(f_up)
            prob = torch.sigmoid(logit)[0,0].cpu().numpy()
        mask = (prob > 0.5).astype('uint8')
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
        return mask

    def update_head_incremental(self, image_path: str, mask: np.ndarray, steps: int = 20, lr: float = 5e-4) -> bool:
        if torch is None:
            return False
        if not self.load_head_if_any():
            return False
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            return False
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        feat, H, W = self._get_image_features(rgb, image_path=image_path)
        if not torch.is_tensor(feat):
            return False
        f_up = F.interpolate(feat, size=(H,W), mode='bilinear', align_corners=False)
        m = torch.from_numpy(mask.astype('float32'))[None,None,:,:].to(f_up.device)
        opt = torch.optim.Adam(self._head.parameters(), lr=lr)
        bce = nn.BCEWithLogitsLoss()
        def dice_loss(logit, target, eps=1e-6):
            prob = torch.sigmoid(logit)
            num = 2*(prob*target).sum()+eps
            den = prob.sum()+target.sum()+eps
            return 1 - num/den
        for i in range(steps):
            opt.zero_grad()
            logit = self._head(f_up)
            loss = 0.5*dice_loss(logit, m) + 0.5*bce(logit, m)
            loss.backward()
            opt.step()
        # Save lightweight checkpoint (overwrite latest path if any)
        models_dir = Path(self.paths['models_dir'])
        models_dir.mkdir(parents=True, exist_ok=True)
        out = Path(self._head_path) if self._head_path else (models_dir / f"hfba_head_inc_{int(time.time())}.pt")
        torch.save(self._head.state_dict(), out)
        self._head_path = str(out)
        return True


    # --- inside HfbaEngine (engine.py) ---

    def _heatmap_from_prototype(self, image_rgb: np.ndarray) -> np.ndarray:
        """Cosine-similarity heatmap in [0,1] at full HxW using our seed prototype."""
        if self.prototype is None:
            ok = self.compute_prototypes()
            if not ok:
                raise RuntimeError("No seeds available to compute prototypes.")
        feat, H, W = self._get_image_features(image_rgb, image_path=None)
        if torch is None or not torch.is_tensor(feat):
            f = feat[0]  # [C,H,W]
            proto = self.prototype.reshape(-1, 1, 1)
            sim = (f * proto).sum(axis=0) / (np.linalg.norm(f, axis=0) * (np.linalg.norm(self.prototype) + 1e-6) + 1e-6)
            sim = (sim - sim.min()) / (sim.max() - sim.min() + 1e-6)
            return sim.astype(np.float32)
        f = feat[0]                               # [C,h,w]
        proto = torch.from_numpy(self.prototype).to(f.device).float().view(-1, 1, 1)
        sim = (F.normalize(f, dim=0) * F.normalize(proto, dim=0)).sum(dim=0, keepdim=True)  # [1,h,w]
        sim_up = F.interpolate(sim[None, ...], size=(H, W), mode='bilinear', align_corners=False)[0, 0]
        sim_up = (sim_up - sim_up.min()) / (sim_up.max() - sim_up.min() + 1e-6)
        return sim_up.detach().cpu().numpy().astype(np.float32)

    def _topk_points(self, bin_mask: np.ndarray, k: int) -> np.ndarray:
        """Pick k far-apart points via distance transform peaks (x,y float32)."""
        k = max(0, int(k))
        if k == 0 or bin_mask.sum() == 0:
            return np.zeros((0, 2), np.float32)
        dt = cv2.distanceTransform((bin_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        idx = np.argpartition(dt.ravel(), -k)[-k:]
        ys, xs = np.unravel_index(idx, dt.shape)
        return np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)

    def _self_prompt_from_heatmap(self, heat: np.ndarray, k_pos: int = 8, k_neg: int = 8):
        """Build SAM prompts (points + optional box) from a similarity heatmap."""
        h = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        thr = max(0.3, float(np.percentile(h, 75)))
        fg = (h >= thr).astype(np.uint8)
        # If too small, relax threshold
        if fg.sum() < 50:
            thr = float(np.percentile(h, 65))
            fg = (h >= thr).astype(np.uint8)

        # Positives: inside largest component, far from boundary
        num_labels, labs = cv2.connectedComponents(fg)
        if num_labels > 1:
            areas = [(labs == i).sum() for i in range(1, num_labels)]
            i_big = 1 + int(np.argmax(areas))
            fg = (labs == i_big).astype(np.uint8)
        pos = self._topk_points(fg, k_pos)

        # Negatives: a ring outside fg; fallback to global background
        dil = cv2.dilate(fg, np.ones((21, 21), np.uint8), iterations=1)
        ring = np.clip(dil - fg, 0, 1).astype(np.uint8)
        neg = self._topk_points(ring if ring.sum() > 0 else (1 - fg), k_neg)

        pts = np.vstack([pos, neg]).astype(np.float32) if len(neg) else pos
        labels = np.array([1] * len(pos) + [0] * len(neg), np.int32) if len(neg) else np.ones((len(pos),), np.int32)

        # Bounding box from fg (helps SAM a lot)
        ys, xs = np.where(fg > 0)
        box = np.zeros((0, 4), np.float32)
        if len(xs):
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            box = np.array([[float(x0), float(y0), float(x1), float(y1)]], np.float32)
        return box, pts, labels
