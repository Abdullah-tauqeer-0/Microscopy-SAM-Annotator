# app_adapters.py
from __future__ import annotations

from typing import Optional
import numpy as np
import cv2

# --------- QImage → numpy helpers ---------
def _qimage_to_rgb_np(qimg) -> Optional[np.ndarray]:
    """Convert a QImage (any format) to an RGB numpy array."""
    if qimg is None:
        return None
    try:
        qimg = qimg.convertToFormat(qimg.Format.Format_RGBA8888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(h * qimg.bytesPerLine())
        arr = np.frombuffer(ptr, np.uint8).reshape(
            h, qimg.bytesPerLine() // 4, 4
        )[:, :w, :]
        return arr[:, :, :3].copy()  # RGB
    except Exception:
        return None


# --------- Image path / RGB getters ---------
def get_current_image_path(win) -> Optional[str]:
    """Try common attributes to fetch the current image file path from the app."""
    for name in ("current_img_path", "curr_img_path", "image_path"):
        p = getattr(win, name, None)
        if isinstance(p, str) and p:
            return p
    media = getattr(win, "media", None)
    if media:
        p = getattr(media, "current_img_path", None)
        if isinstance(p, str) and p:
            return p
    return None


def get_current_rgb_from_view(win) -> Optional[np.ndarray]:
    """
    Try to obtain the currently displayed image as an RGB numpy array.
    Order:
      1) QImage from view (qimage/image/current_qimage/toQImage/_qimage)
      2) Cached numpy on the view (_image_np/image_np/rgb/_rgb)
      3) Fallback: read from current image path with OpenCV (BGR→RGB)
    """
    view = (
        getattr(win, "image_view", None)
        or getattr(win, "view", None)
        or getattr(win, "canvas", None)
    )

    # 1) QImage / pixmap route
    if view is not None:
        for getter in ("qimage", "image", "current_qimage", "toQImage"):
            fn = getattr(view, getter, None)
            if callable(fn):
                qimg = fn()
                rgb = _qimage_to_rgb_np(qimg)
                if rgb is not None:
                    return rgb

        qimg = getattr(view, "_qimage", None)
        if qimg is not None:
            rgb = _qimage_to_rgb_np(qimg)
            if rgb is not None:
                return rgb

        # 2) cached numpy on the view
        for attr in ("_image_np", "image_np", "rgb", "_rgb"):
            arr = getattr(view, attr, None)
            if isinstance(arr, np.ndarray):
                if arr.ndim == 3 and arr.shape[2] in (3, 4):
                    return arr[..., :3].copy()

    # 3) fallback: read from disk
    p = get_current_image_path(win)
    if p:
        try:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is not None:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

    return None


# --------- Overlay hook ---------
def set_hfba_overlay(win, mask: Optional[np.ndarray]) -> None:
    """
    Call the host window's overlay setter if available.
    """
    overlay_fn = getattr(win, "set_hfba_overlay", None)
    if callable(overlay_fn):
        overlay_fn(mask)
    # Otherwise, no-op (safe)
