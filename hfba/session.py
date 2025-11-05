from __future__ import annotations
import os, json, time
from pathlib import Path
from typing import Optional, Dict, Any

def ensure_session_dirs(output_dir: str, session_name: Optional[str] = None) -> dict:
    base = Path(output_dir) if output_dir else Path.cwd() / "annot_masks"
    base.mkdir(parents=True, exist_ok=True)
    if not session_name:
        session_name = "hfba_default"
    session_dir = base / session_name
    (session_dir / "seeds").mkdir(parents=True, exist_ok=True)
    (session_dir / "models").mkdir(parents=True, exist_ok=True)
    (session_dir / "logs").mkdir(parents=True, exist_ok=True)
    cfg = session_dir / "hfba_session.json"
    if not cfg.exists():
        cfg.write_text(json.dumps({
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "learn_from_seeds": False,
            "continuous_learning": False,
            "model_path": "",
            "seed_count": 0
        }, indent=2))
    return {
        "session_name": session_name,
        "session_dir": str(session_dir),
        "seeds_dir": str(session_dir / "seeds"),
        "models_dir": str(session_dir / "models"),
        "logs_dir": str(session_dir / "logs"),
        "cfg_path": str(cfg),
    }

def read_cfg(cfg_path: str) -> Dict[str, Any]:
    try:
        return json.loads(Path(cfg_path).read_text())
    except Exception:
        return {}

def write_cfg(cfg_path: str, data: Dict[str, Any]) -> None:
    Path(cfg_path).write_text(json.dumps(data, indent=2))
