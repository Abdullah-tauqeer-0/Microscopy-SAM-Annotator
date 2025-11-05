# utils/session_settings.py
from __future__ import annotations
import os, json, hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Any

_SESS_DIR = os.path.join(os.getcwd(), ".annotsessions")
os.makedirs(_SESS_DIR, exist_ok=True)

def _safe_name(name: str) -> str:
    name = (name or "").strip()
    name = "".join(ch for ch in name if ch.isalnum() or ch in "-_. ")
    if not name:
        raise ValueError("Setting name is empty.")
    return name

def _norm_rel(input_dir: str, abs_path: str) -> str:
    # stable across PCs: lower-case, '/' separators
    rp = os.path.relpath(abs_path, input_dir)
    return rp.replace("\\", "/").lower()

def _sha_mod(s: str, m: int) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16) % m

@dataclass
class SessionData:
    name: str
    input_dir: str
    selected_groups: List[str]
    images_per_group: int
    groups_to_use: int
    assigned_rel: List[str] = field(default_factory=list)  # relative paths
    total_users: int = 1
    user_no: int = 1  # 1..total_users
    shard_rel: List[str] = field(default_factory=list)     # relative paths for this user shard
    done_rel: List[str] = field(default_factory=list)      # relative paths marked done

class SettingsStore:
    def __init__(self, root: str = _SESS_DIR):
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    def list_names(self) -> List[str]:
        out = []
        for f in os.listdir(self.root):
            if f.endswith(".json"):
                out.append(os.path.splitext(f)[0])
        return sorted(out)

    def _path(self, name: str) -> str:
        return os.path.join(self.root, _safe_name(name) + ".json")

    def load(self, name: str) -> Dict[str, Any]:
        p = self._path(name)
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def save(self, data: SessionData):
        p = self._path(data.name)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({
                "name": data.name,
                "input_dir": data.input_dir,
                "selected_groups": list(data.selected_groups),
                "images_per_group": int(data.images_per_group),
                "groups_to_use": int(data.groups_to_use),
                "assigned_rel": list(data.assigned_rel),
                "total_users": int(data.total_users),
                "user_no": int(data.user_no),
                "shard_rel": list(data.shard_rel),
                "done_rel": list(data.done_rel),
            }, fh, indent=2)

    def mark_done(self, name: str, relpath: str):
        d = self.load(name)
        relpath = relpath.replace("\\", "/").lower()
        if relpath not in d.get("done_rel", []):
            d.setdefault("done_rel", []).append(relpath)
            with open(self._path(name), "w", encoding="utf-8") as fh:
                json.dump(d, fh, indent=2)

    @staticmethod
    def shard_of(rel_paths: List[str], total_users: int, user_no: int) -> List[str]:
        total_users = max(1, int(total_users))
        user_no = max(1, min(int(user_no), total_users))
        want_mod = user_no - 1
        out = [rp for rp in rel_paths if _sha_mod(rp, total_users) == want_mod]
        # preserve deterministic order
        return sorted(out)

    @staticmethod
    def to_rel_list(input_dir: str, abs_list: List[str]) -> List[str]:
        return [_norm_rel(input_dir, p) for p in abs_list]

    @staticmethod
    def to_abs_list(input_dir: str, rel_list: List[str]) -> List[str]:
        return [os.path.abspath(os.path.join(input_dir, rp)) for rp in rel_list]
