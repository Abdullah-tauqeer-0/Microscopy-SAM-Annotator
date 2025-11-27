from __future__ import annotations
import math
import numpy as np
import cv2
from PyQt6 import QtCore, QtGui, QtWidgets

from utils.annot_core import segments_intersect, qpath_from_points, is_near
from annotation.polygon_item import PolyItem
from annotation.vertices import _make_small_vertex

# Lazy import for SamEngine is now handled inside backend.py, 
# but we still need to import the class definition if possible, 
# OR we just import the module and instantiate dynamically.
# To be safe and avoid top-level torch import, we just import the module wrapper
# or rely on the fact that we moved imports inside __init__.
from sam.backend import SamEngine

class SamLoaderThread(QtCore.QThread):
    """
    Background thread to load SAM model so the UI doesn't freeze.
    """
    loaded = QtCore.pyqtSignal(object, str, str) # engine, model_type, ckpt_path
    failed = QtCore.pyqtSignal(str)

    def __init__(self, model_type: str, ckpt_path: str, parent=None):
        super().__init__(parent)
        self.model_type = model_type
        self.ckpt_path = ckpt_path

    def run(self):
        try:
            # This will trigger the heavy imports (torch, etc.) inside __init__
            engine = SamEngine(self.model_type, self.ckpt_path)
            self.loaded.emit(engine, self.model_type, self.ckpt_path)
        except Exception as e:
            self.failed.emit(str(e))


class AnnotSamMixin:
    # ---------- Modes ----------
    def _turn_off_sam_modes(self):
        for a in (self.act_sam_box, self.act_sam_pos, self.act_sam_neg):
            if a.isChecked(): a.setChecked(False)
        self.view.setSamMode(self.view.SAM_NONE)

    def on_toggle_select(self, on: bool):
        if on:
            if self.act_annot.isChecked(): self.act_annot.setChecked(False)
            if self.act_pan.isChecked(): self.act_pan.setChecked(False)
            if self.act_freehand.isChecked(): self.act_freehand.setChecked(False)
            self._turn_off_sam_modes()
            self.cancel_drawing()
            self.view.setSelectMode(True)
            self.view.exitVertexEdit(); self.act_edit_vertices.setChecked(False)
            self.status.showMessage("Select mode: click to select; Ctrl+click toggles; Delete removes.")
        else:
            self.view.setSelectMode(False); self.scene.clearSelection()

    def on_toggle_annot(self, on: bool):
        if on:
            if self.act_select.isChecked(): self.act_select.setChecked(False)
            if self.act_pan.isChecked(): self.act_pan.setChecked(False)
            self._turn_off_sam_modes()
        else:
            self.cancel_drawing()
        self.view.setAnnotate(on)

    def on_toggle_edit_vertices(self, on: bool):
        if on:
            sel = [it for it in self.poly_items if it.isSelected()]
            if len(sel) != 1:
                self.status.showMessage("Select exactly one polygon to edit vertices.")
                self.act_edit_vertices.setChecked(False)
                return
            self.view.enterVertexEdit(sel[0])
            self.status.showMessage("Vertex edit: drag cyan dots; Ctrl+Click to add; Delete to remove. Press E again to exit.")
        else:
            self.view.exitVertexEdit()

    def on_toggle_pan(self, on: bool):
        if on:
            if self.act_select.isChecked(): self.act_select.setChecked(False)
            if self.act_annot.isChecked(): self.act_annot.setChecked(False)
            if self.act_freehand.isChecked(): self.act_freehand.setChecked(False)
            self._turn_off_sam_modes()
            self.cancel_drawing()
        self.view.setPanMode(on)

    def on_toggle_freehand(self, on: bool):
        if on:
            if not self.act_annot.isChecked():
                self.act_annot.setChecked(True); self.view.setAnnotate(True)
            if self.act_select.isChecked(): self.act_select.setChecked(False)
            self._turn_off_sam_modes()
            self.status.showMessage("Freehand: click to start, move to trace, click again to stop. Esc cancels.")
        else:
            self.freehand_active = False

    def _on_selection_changed(self):
        if not self.act_select.isChecked():
            return
        sel = [it for it in self.poly_items if it.isSelected()]
        if len(sel) == 1 and self.act_edit_vertices.isChecked():
            self.view.enterVertexEdit(sel[0])
        else:
            self.view.exitVertexEdit()

    # ---------- Bounds helpers ----------
    def _inside_img(self, p: QtCore.QPointF) -> bool:
        if not self.image_size: return False
        w, h = self.image_size
        return (0 <= p.x() < w) and (0 <= p.y() < h)

    def _clamp_to_img(self, p: QtCore.QPointF) -> QtCore.QPointF:
        if not self.image_size: return p
        w, h = self.image_size
        x = min(max(p.x(), 0.0), float(w - 1))
        y = min(max(p.y(), 0.0), float(h - 1))
        return QtCore.QPointF(x, y)

    # ---------- Annotate ----------
    def on_cursor_moved(self, pos: QtCore.QPointF):
        if not self.act_annot.isChecked():
            return
        pos_c = self._clamp_to_img(pos)
        if self.act_freehand.isChecked() and self.freehand_active:
            if not self.points or self._dist(self.points[-1], pos_c) >= self.freehand_min_step:
                self.points.append(pos_c)
                v = _make_small_vertex(pos_c); self.vertex_items.append(v); self.scene.addItem(v)
                self.update_rubber()
        else:
            self.hover_pos = pos_c
            self.update_rubber()

    def on_point(self, p: QtCore.QPointF):
        if not self.act_annot.isChecked() or not self._inside_img(p):
            return

        # Freehand start/stop
        if self.act_freehand.isChecked():
            if not self.freehand_active:
                self.freehand_active = True
                self.clear_active_drawing()
                self.rubber_item = QtWidgets.QGraphicsPathItem()
                pen = QtGui.QPen(QtGui.QColor(0, 200, 255), 2); pen.setCosmetic(True)
                self.rubber_item.setPen(pen); self.rubber_item.setZValue(12)
                self.scene.addItem(self.rubber_item)
                self.points = [p]
                v = _make_small_vertex(p); self.vertex_items = [v]; self.scene.addItem(v)
                self.hover_pos = None; self.update_rubber(); return
            else:
                self.freehand_active = False
                self.finish_polygon(); return

        # Click-to-vertex polygon
        if len(self.points) >= 3 and is_near(p, self.points[0], tol=8):
            self.finish_polygon(); return

        if self.rubber_item is None:
            self.rubber_item = QtWidgets.QGraphicsPathItem()
            pen = QtGui.QPen(QtGui.QColor(0, 200, 255), 2); pen.setCosmetic(True)
            self.rubber_item.setPen(pen); self.rubber_item.setZValue(12)
            self.scene.addItem(self.rubber_item)

        self.points.append(p)
        v = _make_small_vertex(p); self.vertex_items.append(v); self.scene.addItem(v)
        self.update_rubber()

        if len(self.points) >= 4:
            a = self.points[-2]; b = self.points[-1]
            for i in range(len(self.points) - 3):
                c = self.points[i]; d = self.points[i + 1]
                hit, ipt = segments_intersect(a, b, c, d)
                if hit:
                    if ipt is not None:
                        self.points[-1] = ipt
                        self.vertex_items[-1].setRect(ipt.x()-2, ipt.y()-2, 4, 4)
                    self.finish_polygon(); return

    def update_rubber(self):
        if self.rubber_item is None: return
        pts = [self._clamp_to_img(p) for p in self.points]
        path = qpath_from_points(pts, close=False)
        if pts and self.hover_pos is not None and not self.freehand_active:
            tmp = QtGui.QPainterPath(pts[-1]); tmp.lineTo(self.hover_pos)
            path.addPath(tmp)
        self.rubber_item.setPath(path)

    def keyPressEvent(self, ev: QtGui.QKeyEvent):
        # ---- annotation-specific shortcuts ----
        if ev.matches(QtGui.QKeySequence.StandardKey.Undo):
            self.undo()
            ev.accept()
            return

        if ev.matches(QtGui.QKeySequence.StandardKey.Redo):
            self.redo()
            ev.accept()
            return

        if ev.key() == QtCore.Qt.Key.Key_Delete:
            self.delete_selected()
            ev.accept()
            return

        if ev.key() == QtCore.Qt.Key.Key_Backspace and self.points:
            self.points.pop()
            if self.vertex_items:
                v = self.vertex_items.pop()
                self.scene.removeItem(v)
            self.update_rubber()
            ev.accept()
            return

        if ev.key() == QtCore.Qt.Key.Key_Escape:
            self.cancel_drawing()
            ev.accept()
            return

        # ---- safely delegate to next class, only if it has keyPressEvent ----
        # This avoids "'super' object has no attribute 'keyPressEvent'" crashes.
        try:
            nxt = super()
            handler = getattr(nxt, "keyPressEvent", None)
            if handler is not None:
                handler(ev)
            else:
                ev.ignore()
        except Exception:
            # absolutely ignore any problem here; key just does nothing
            ev.ignore()

        if ev.matches(QtGui.QKeySequence.StandardKey.Undo):
            self.undo(); ev.accept(); return
        if ev.matches(QtGui.QKeySequence.StandardKey.Redo):
            self.redo(); ev.accept(); return
        if ev.key() == QtCore.Qt.Key.Key_Delete:
            self.delete_selected(); ev.accept(); return
        if ev.key() == QtCore.Qt.Key.Key_Backspace and self.points:
            self.points.pop()
            if self.vertex_items:
                v = self.vertex_items.pop(); self.scene.removeItem(v)
            self.update_rubber(); ev.accept(); return
        if ev.key() == QtCore.Qt.Key.Key_Escape:
            self.cancel_drawing(); ev.accept(); return
        super().keyPressEvent(ev)


    def finish_polygon(self):
        if len(self.points) < 3:
            self.clear_active_drawing(); return
        pts = [self._clamp_to_img(p) for p in self.points]
        path = qpath_from_points(pts, close=True)
        inst_id = int(self.next_inst_id); self.next_inst_id += 1
        item = PolyItem(path, inst_id)
        # store instance id on both Qt item data and attribute
        try:
            item.setData(0, inst_id)
        except Exception:
            pass
        item.inst_id = inst_id
        item.setSelected(True)  # keep it selected alongside others
        self.scene.addItem(item)
        self.poly_items.append(item)
        self.clear_active_drawing()

    def cancel_drawing(self):
        self.freehand_active = False
        self.clear_active_drawing()
        self.status.showMessage("Annotation cancelled.")

    def clear_active_drawing(self):
        if self.rubber_item is not None:
            self.scene.removeItem(self.rubber_item); self.rubber_item = None
        for v in self.vertex_items:
            self.scene.removeItem(v)
        self.vertex_items.clear(); self.points.clear(); self.hover_pos = None

    # ---------- Selection / Edit ----------
    def delete_selected(self):
        if not self.poly_items: return
        selected = [it for it in list(self.poly_items) if it.isSelected()]
        if not selected:
            self.status.showMessage("No annotations selected to delete."); return
        for it in selected:
            if it in self.poly_items:
                self.poly_items.remove(it)
            if it in self.redo_stack:
                self.redo_stack.remove(it)
            self.scene.removeItem(it)
        self.status.showMessage(f"Deleted {len(selected)} annotation(s).")

    def undo(self):
        if self.points:
            self.points.pop()
            if self.vertex_items:
                v = self.vertex_items.pop(); self.scene.removeItem(v)
            self.update_rubber(); return
        if self.poly_items:
            it = self.poly_items.pop(); self.scene.removeItem(it); self.redo_stack.append(it)

    def redo(self):
        if self.redo_stack:
            it = self.redo_stack.pop(); self.scene.addItem(it); self.poly_items.append(it)

    def clear_overlays(self):
        self.cancel_drawing()
        for it in self.poly_items:
            self.scene.removeItem(it)
        self.poly_items.clear(); self.redo_stack.clear()
        self.scene.clearSelection()
        self._clear_sam_prompts()
        self._set_sam_overlay(None)
        self.sam_poly_items.clear()

    # ---------- Utils ----------
    @staticmethod
    def _dist(a: QtCore.QPointF, b: QtCore.QPointF) -> float:
        dx, dy = a.x()-b.x(), a.y()-b.y()
        return math.hypot(dx, dy)

    # ---------- SAM helpers/UI ----------
    def _set_sam_ui_mode(self, mode: int):
        # disable polygon modes while using SAM modes
        if mode != self.view.SAM_NONE:
            if self.act_select.isChecked(): self.act_select.setChecked(False)
            if self.act_pan.isChecked(): self.act_pan.setChecked(False)
            if not self.act_annot.isChecked():
                self.view.setAnnotate(False)
        self.view.setSamMode(mode)

    def _on_sam_load_ckpt(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select SAM checkpoint (.pth)", "", "SAM checkpoints (*.pth);;All files (*.*)"
        )
        if not p: return
        self.sam_ckpt = p
        if hasattr(self, "app_settings"):
            self.app_settings.setValue("sam_ckpt", self.sam_ckpt)
        self._build_sam_engine()

    def _build_sam_engine(self):
        # If already loading, ignore
        if getattr(self, "_sam_loading", False):
            return

        # If we don't have a checkpoint, we can't load
        if not self.sam_ckpt:
            return

        want_key = (self.sam_model_type, self.sam_ckpt)
        if getattr(self, "_sam_loaded", None) == want_key and self.sam_engine is not None:
            self.status.showMessage("SAM already loaded — reusing engine.")
            return

        # Start background load
        self._sam_loading = True
        self.status.showMessage(f"Loading SAM model ({self.sam_model_type})... please wait.")
        
        # Disable SAM tools while loading
        self.act_sam_box.setEnabled(False)
        self.act_sam_pos.setEnabled(False)
        self.act_sam_neg.setEnabled(False)

        self._loader_thread = SamLoaderThread(self.sam_model_type, self.sam_ckpt, self)
        self._loader_thread.loaded.connect(self._on_sam_engine_ready)
        self._loader_thread.failed.connect(self._on_sam_engine_failed)
        self._loader_thread.finished.connect(self._on_loader_finished)
        self._loader_thread.start()

    def _on_sam_engine_ready(self, engine, mtype, ckpt):
        self.sam_engine = engine
        self._sam_loaded = (mtype, ckpt)
        self.status.showMessage(f"SAM ready on {engine.device} — {mtype}")
        self.sam_path_edit.setText(ckpt or "")
        
        # Re-enable tools
        self.act_sam_box.setEnabled(True)
        self.act_sam_pos.setEnabled(True)
        self.act_sam_neg.setEnabled(True)

        # If we have an image waiting, set it
        if self.sam_rgb is not None:
            self._set_image_to_sam(self.sam_rgb)

        # Fix for HFBA: if HFBA is active, give it the predictor now that it's ready
        if getattr(self, "hfba", None) is not None:
            try:
                # self.hfba is the HfbaController; its engine is self.hfba.engine
                self.hfba.engine.set_sam_predictor(engine.predictor)
                print("HFBA: SAM predictor injected successfully.")
            except Exception as e:
                print(f"HFBA injection failed: {e}")

    def _on_sam_engine_failed(self, err: str):
        self.sam_engine = None
        self._sam_loaded = None
        self.status.showMessage(f"SAM init failed: {err}")
        QtWidgets.QMessageBox.warning(self, "SAM Error", f"Could not load SAM model:\n{err}")

    def _on_loader_finished(self):
        self._sam_loading = False
        self._loader_thread = None

    def _set_image_to_sam(self, img: np.ndarray):
        if self.sam_engine is None: return
        try:
            # Ensure uint8
            if img.dtype != np.uint8:
                if img.dtype == np.uint16 and img.max() > 255:
                    img = (img >> 8).astype(np.uint8)
                else:
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = img[..., :3]
            self.sam_engine.set_image(img)
        except Exception as e:
            self.status.showMessage(f"Error setting SAM image: {e}")

    def _on_sam_prompts_changed(self):
        self._predict_and_apply(None)  # dots-only

    def _on_sam_box_finished(self, rect: QtCore.QRectF):
        if self.sam_engine is None:
            self.status.showMessage("SAM not ready (load checkpoint)."); return
        if self.sam_rgb is None:
            self.status.showMessage("Image not bound to SAM (open/refresh image)."); return
        x0, y0 = float(rect.left()),  float(rect.top())
        x1, y1 = float(rect.right()), float(rect.bottom())
        boxes = np.array([[x0, y0, x1, y1]], dtype=np.float32)
        self._predict_and_apply(boxes)

    def _clear_sam_prompts(self):
        self.view.clearSamPrompts()
        self._set_sam_overlay(None)
        self.sam_mask = None

    def _mask_to_overlay_pixmap(self, mask: np.ndarray) -> QtGui.QPixmap:
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[mask] = (255, 0, 0, 110)  # red with alpha
        qimg = QtGui.QImage(rgba.data, w, h, 4*w, QtGui.QImage.Format.Format_ARGB32)
        return QtGui.QPixmap.fromImage(qimg)

    def _set_sam_overlay(self, mask: np.ndarray | None):
        if self.sam_overlay_item is None: return
        if mask is None:
            self.sam_overlay_item.setPixmap(QtGui.QPixmap()); return
        pm = self._mask_to_overlay_pixmap(mask)
        self.sam_overlay_item.setPixmap(pm)

    def _predict_and_apply(self, boxes: np.ndarray | None):
        if self.sam_engine is None or self.sam_rgb is None:
            return
        pts, labs = self.view.get_sam_points_and_labels()
        if boxes is None:
            boxes = np.zeros((0, 4), dtype=np.float32)
        try:
            m = self.sam_engine.predict(boxes, pts, labs, multimask_output=False)
            self.sam_mask = m.astype(bool)
            self._set_sam_overlay(self.sam_mask)

            # allocate ONE id for THIS selection, keep previous selections intact
            sel_id = int(self.next_inst_id); self.next_inst_id += 1
            self._append_polygons_from_mask(
                self.sam_mask,
                min_area=30,
                fixed_inst_id=sel_id,
                keep_prev_selection=True
            )
            self.status.showMessage(f"SAM updated — {boxes.shape[0]} box, {pts.shape[0]} dot(s).")
        except Exception as e:
            self.status.showMessage(f"SAM predict error: {e}")


    def _append_polygons_from_mask(
        self,
        mask: np.ndarray,
        min_area: int = 30,
        fixed_inst_id: int | None = None,
        keep_prev_selection: bool = False
    ):
        """
        Append polygons for the given boolean mask.
        If fixed_inst_id is provided, ALL components from this mask share that id
        (one id per selection). Otherwise, a fresh id is allocated.
        """
        if mask is None or not np.any(mask):
            return

        # optionally remember which items were already selected
        previously_selected = []
        if keep_prev_selection:
            previously_selected = [it for it in self.poly_items if it.isSelected()]

        m8 = (mask.astype(np.uint8) * 255)
        # external contours: a selection may have multiple disconnected parts
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # choose id for THIS selection
        if fixed_inst_id is None:
            inst_id = int(self.next_inst_id); self.next_inst_id += 1
        else:
            inst_id = int(fixed_inst_id)

        for c in cnts:
            if cv2.contourArea(c) < min_area:
                continue
            pts = [QtCore.QPointF(float(x), float(y)) for x, y in c[:, 0, :]]
            if len(pts) < 3:
                continue
            path = qpath_from_points(pts, close=True)
            item = PolyItem(path, inst_id)
            # store instance id accessibly
            try:
                item.setData(0, inst_id)
            except Exception:
                pass
            item.inst_id = inst_id
            item.setSelected(True)  # add to current selection without clearing older ones
            self.scene.addItem(item)
            self.poly_items.append(item)

        # re-assert previous selection state (defensive; avoids accidental unselects)
        for it in previously_selected:
            it.setSelected(True)
