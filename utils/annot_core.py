# annot_core.py
# Helper functions for the polygon annotation GUI (Qt-friendly, no UI widgets here)
from __future__ import annotations
from typing import List, Tuple, Optional
from dataclasses import dataclass
import os, json, hashlib
from pathlib import Path
import numpy as np
import cv2
from PyQt6 import QtCore, QtGui, QtWidgets
from collections import defaultdict
import re

# ---------------- Constants ----------------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_INPUT_DIR = r"\\quantimb.eecs.yorku.ca\data0\data\QuantimBio\MDA-MB-231_Tracking images\250909_130446_MDAMB-new protocol- Abdullah-cytotoxicity--2025.09.09\250909_130446_Plate 1"
_CACHE_DIR = os.path.join(os.getcwd(), ".listcache"); os.makedirs(_CACHE_DIR, exist_ok=True)




def get_sorted_groups(path: str):
    """Group files by A_B_C pattern in names (e.g., A1_1_1_....tif) and return sorted dict."""
    groups = defaultdict(list)
    rx = re.compile(r"([A-Za-z]+)(\d+)")

    # build groups
    for f in os.listdir(path):
        p = f.split("_")
        if len(p) >= 4:
            groups[f"{p[0]}_{p[2]}_{p[3]}"].append(f)

    # sorting key
    def sort_key(k):
        a, b, c = k.split("_")
        g = rx.match(a)
        return int(b), g.group(1).upper(), int(g.group(2)), int(c)

    # sort groups and files inside
    return {k: sorted(v) for k, v in sorted(groups.items(), key=lambda kv: sort_key(kv[0]))}

def _pick_k_indices(n: int, k: int):
    """Evenly pick k indices from range(n) with special cases k=1/2."""
    if n <= 0 or k <= 0: return []
    if k >= n: return list(range(n))
    if k == 1: return [n // 2]
    if k == 2: return [0, n - 1]
    # k >= 3 -> linspace across [0, n-1]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})

def _pick_groups_even(n_total: int, n_want: int):
    """Evenly pick n_want indices from n_total groups."""
    if n_want <= 0 or n_want >= n_total: return list(range(n_total))
    return _pick_k_indices(n_total, n_want)




def list_images(p: str) -> List[str]:
    try:
        p = os.path.abspath(p); st = os.stat(p)
        c = os.path.join(_CACHE_DIR, hashlib.sha1(p.encode()).hexdigest()+".json")
        try:
            d = json.load(open(c))
            if d["p"]==p and d["m"]==st.st_mtime_ns and d["i"]==getattr(st,"st_ino",None):
                pre = p if p.endswith(os.sep) else p+os.sep
                return [pre+n for n in d["n"]]
        except: pass
        n = os.listdir(p); tmp = c+".tmp"
        json.dump({"p":p,"m":st.st_mtime_ns,"i":getattr(st,"st_ino",None),"n":n}, open(tmp,"w")); os.replace(tmp,c)
        pre = p if p.endswith(os.sep) else p+os.sep
        return [pre+x for x in n]
    except: return []



# --------------- File utils ---------------
# def list_images_cached(folder: str) -> List[str]:
#     """Return a list of image file paths in `folder` (non-recursive) with simple mtime-based cache.
#     Filters by IMG_EXTS and ensures result is files only.
#     """
#     try:
#         folder = os.path.abspath(folder)
#         st = os.stat(folder)
#         cache_key = hashlib.sha1(folder.encode()).hexdigest() + ".json"
#         cache_path = os.path.join(_CACHE_DIR, cache_key)
#         if os.path.exists(cache_path):
#             try:
#                 d = json.load(open(cache_path, "r"))
#                 if d.get("p") == folder and d.get("m") == st.st_mtime_ns and d.get("i") == getattr(st, "st_ino", None):
#                     # reconstruct absolute paths and filter again (safety)
#                     pre = folder if folder.endswith(os.sep) else folder + os.sep
#                     cand = [pre + n for n in d.get("n", [])]
#                     return [p for p in cand if os.path.isfile(p) and os.path.splitext(p)[1].lower() in IMG_EXTS]
#             except Exception:
#                 pass
#         names = [e.name for e in os.scandir(folder) if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXTS]
#         tmp = cache_path + ".tmp"
#         json.dump({"p": folder, "m": st.st_mtime_ns, "i": getattr(st, "st_ino", None), "n": names}, open(tmp, "w"))
#         os.replace(tmp, cache_path)
#         pre = folder if folder.endswith(os.sep) else folder + os.sep
#         return [pre + n for n in names]
#     except Exception:
#         return []

# --------------- Geometry utils ---------------
def is_near(a: QtCore.QPointF, b: QtCore.QPointF, tol: float = 8.0) -> bool:
    dx = a.x() - b.x(); dy = a.y() - b.y()
    return (dx*dx + dy*dy) <= tol*tol


def segments_intersect(p1: QtCore.QPointF, p2: QtCore.QPointF,
                       p3: QtCore.QPointF, p4: QtCore.QPointF) -> Tuple[bool, Optional[QtCore.QPointF]]:
    """Proper segment intersection test with optional intersection point."""
    x1, y1 = p1.x(), p1.y(); x2, y2 = p2.x(), p2.y()
    x3, y3 = p3.x(), p3.y(); x4, y4 = p4.x(), p4.y()

    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    o1 = orient(x1, y1, x2, y2, x3, y3)
    o2 = orient(x1, y1, x2, y2, x4, y4)
    o3 = orient(x3, y3, x4, y4, x1, y1)
    o4 = orient(x3, y3, x4, y4, x2, y2)

    if (o1 == 0 and o2 == 0 and o3 == 0 and o4 == 0):
        return False, None  # colinear: ignore to avoid noisy closes

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if denom == 0:
            return True, None
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
        return True, QtCore.QPointF(px, py)
    return False, None


def qpath_from_points(pts: List[QtCore.QPointF], close: bool = False) -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    if pts:
        path.moveTo(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        if close and len(pts) >= 3:
            path.closeSubpath()
    return path

# --------------- Rendering utils ---------------
def rasterize_polygons(polys: List[List[QtCore.QPointF]], size: Tuple[int, int]) -> np.ndarray:
    """Rasterize a list of polygons into a binary mask of shape (H, W) using OpenCV."""
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    for poly in polys:
        if len(poly) >= 3:
            arr = np.array([[p.x(), p.y()] for p in poly], dtype=np.float32)
            arr = np.round(arr).astype(np.int32)
            cv2.fillPoly(mask, [arr], 255)
    return mask


def make_vertex_item(center: QtCore.QPointF, r: int = 4) -> QtWidgets.QGraphicsEllipseItem:
    e = QtWidgets.QGraphicsEllipseItem(center.x() - r, center.y() - r, 2 * r, 2 * r)
    pen = QtGui.QPen(QtGui.QColor(0, 200, 255))
    pen.setCosmetic(True)
    e.setPen(pen)
    e.setBrush(QtGui.QBrush(QtGui.QColor(0, 200, 255)))
    e.setZValue(20)
    return e