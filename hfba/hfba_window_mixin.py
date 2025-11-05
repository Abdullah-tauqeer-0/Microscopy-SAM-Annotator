# hfba_window_mixin.py
from __future__ import annotations
from typing import Optional
import numpy as np
import cv2
from PyQt6 import QtGui, QtCore, QtWidgets


class HfbaWindowMixin:
    """
    Mixin providing:
      - set_hfba_overlay(mask)
      - _append_polygons_from_mask(mask_bool, ...)
    Mix into your MainWindow:
      class MainWindow(QtWidgets.QMainWindow, MediaMixin, AnnotSamMixin, HfbaWindowMixin):
          ...
    """

    # ---- internal: build a translucent red pixmap from a boolean mask ----
    def _mask_to_overlay_pixmap(self, mask_bool: np.ndarray) -> QtGui.QPixmap:
        if mask_bool.dtype != np.bool_:
            mask_bool = mask_bool.astype(bool)
        h, w = mask_bool.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[mask_bool] = (255, 0, 0, 110)  # red with alpha
        qimg = QtGui.QImage(rgba.data, w, h, 4 * w, QtGui.QImage.Format.Format_ARGB32)
        return QtGui.QPixmap.fromImage(qimg)

    # ---- overlay hook called by app_adapters.set_hfba_overlay(...) ----
    def set_hfba_overlay(self, mask: Optional[np.ndarray]):
        """
        Prefer drawing onto MainWindow.sam_overlay_item (already created in load_image()).
        Fallbacks:
          - view.set_overlay_mask(mask_bool) if the view implements it
          - create a private _hfba_overlay_item on the scene
        """
        view = getattr(self, "image_view", None) or getattr(self, "view", None) or getattr(self, "canvas", None)
        scene = getattr(self, "scene", None)
        sam_overlay_item = getattr(self, "sam_overlay_item", None)

        # Normalize input → boolean
        mask_bool = None
        if mask is None:
            mask_bool = None
        elif isinstance(mask, np.ndarray):
            if mask.ndim >= 2:
                mask_bool = (mask > 0)

        # Case A: use the shared SAM overlay layer (best UX: consistent with SAM)
        if sam_overlay_item is not None:
            if mask_bool is None:
                sam_overlay_item.setPixmap(QtGui.QPixmap())
            else:
                pm = self._mask_to_overlay_pixmap(mask_bool)
                sam_overlay_item.setPixmap(pm)
            # ensure on top of the base pixmap (same z as existing SAM overlay)
            try:
                sam_overlay_item.setZValue(-5)
            except Exception:
                pass
            if view and hasattr(view, "viewport"):
                view.viewport().update()
            return

        # Case B: let the view handle it if it supports overlay hooks
        if view is not None:
            if mask_bool is None and hasattr(view, "clear_overlay_mask"):
                try:
                    view.clear_overlay_mask()
                    return
                except Exception:
                    pass
            if mask_bool is not None and hasattr(view, "set_overlay_mask"):
                try:
                    view.set_overlay_mask(mask_bool)
                    return
                except Exception:
                    pass

        # Case C: create a private overlay item on the scene (safe fallback)
        if scene is not None:
            # create once and reuse
            if not hasattr(self, "_hfba_overlay_item") or getattr(self, "_hfba_overlay_item") is None:
                try:
                    self._hfba_overlay_item = QtWidgets.QGraphicsPixmapItem()
                    self._hfba_overlay_item.setZValue(-5)
                    scene.addItem(self._hfba_overlay_item)
                except Exception:
                    self._hfba_overlay_item = None

            it = getattr(self, "_hfba_overlay_item", None)
            if it is not None:
                if mask_bool is None:
                    it.setPixmap(QtGui.QPixmap())
                else:
                    pm = self._mask_to_overlay_pixmap(mask_bool)
                    it.setPixmap(pm)
                if view and hasattr(view, "viewport"):
                    view.viewport().update()

    # ---- mask → polygons into scene (editable) ----
    def _append_polygons_from_mask(self, mask_bool: np.ndarray, min_area: int = 30, simplify_eps: float = 1.5):
        """
        Fallback version in case your AnnotSamMixin’s implementation is not present in the MRO.
        Converts a boolean mask into editable polygons and adds them to self.scene.
        """
        if mask_bool.dtype != np.bool_:
            mask_bool = mask_bool.astype(bool)
        if not np.any(mask_bool):
            return

        m8 = (mask_bool.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        scene = getattr(self, "scene", None) or getattr(getattr(self, "image_view", None), "scene", None)
        if scene is None:
            return

        # Try your custom polygon item if available
        PolyItem = None
        try:
            from .polygon_item import PolygonItem as _Poly
            PolyItem = _Poly
        except Exception:
            pass

        pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
        pen.setWidth(1)
        brush = QtGui.QBrush(QtGui.QColor(255, 0, 0, 50))

        for c in cnts:
            if cv2.contourArea(c) < float(min_area):
                continue

            if simplify_eps > 0:
                c = cv2.approxPolyDP(c, simplify_eps, True)

            pts = [QtCore.QPointF(float(x), float(y)) for x, y in c.reshape(-1, 2)]
            if len(pts) < 3:
                continue

            if PolyItem is not None:
                item = PolyItem(QtGui.QPainterPath(), inst_id=0)  # will reset path below if your PolyItem expects args differently, adjust accordingly
                path = QtGui.QPainterPath(pts[0])
                for p in pts[1:]:
                    path.lineTo(p)
                path.closeSubpath()
                item.setPath(path)
                try:
                    item.setPen(pen)
                    item.setBrush(brush)
                except Exception:
                    pass
            else:
                polyf = QtGui.QPolygonF(pts)
                item = QtWidgets.QGraphicsPolygonItem(polyf)
                item.setPen(pen)
                item.setBrush(brush)
                item.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
                item.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)

            try:
                item.setZValue(50)
            except Exception:
                pass

            scene.addItem(item)

        view = getattr(self, "image_view", None) or getattr(self, "view", None)
        if view and hasattr(view, "viewport"):
            view.viewport().update()
