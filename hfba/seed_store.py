from __future__ import annotations
import os, json, time
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np

class SeedStore:
    def __init__(self, seeds_dir: str):
        self.seeds_dir = Path(seeds_dir)
        self.seeds_dir.mkdir(parents=True, exist_ok=True)

    def _seed_path(self, image_path: str) -> Path:
        stem = Path(image_path).stem
        return self.seeds_dir / f"{stem}.npz"

    def save_seed(self, image_path: str, mask: np.ndarray, prompts_meta: Optional[Dict[str, Any]] = None) -> Path:
        mask = (mask > 0).astype('uint8')
        p = self._seed_path(image_path)
        np.savez_compressed(p, image_path=image_path, mask=mask, prompts_meta=json.dumps(prompts_meta or {}), saved_at=time.time())
        return p

    def list_seeds(self) -> List[str]:
        return sorted([str(p) for p in self.seeds_dir.glob("*.npz")])

    def load_seed(self, seed_npz_path: str) -> Tuple[str, np.ndarray, Dict[str, Any]]:
        z = np.load(seed_npz_path, allow_pickle=True)
        image_path = str(z['image_path'])
        mask = z['mask'].astype('uint8')
        try:
            meta = json.loads(str(z['prompts_meta']))
        except Exception:
            meta = {}
        return image_path, mask, meta

    def load_all(self) -> List[Tuple[str, np.ndarray, Dict[str, Any]]]:
        items = []
        for p in self.list_seeds():
            try:
                items.append(self.load_seed(p))
            except Exception:
                pass
        return items
