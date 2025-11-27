from __future__ import annotations
import os, random
from typing import List, Optional, Tuple

import numpy as np
import cv2
from PyQt6 import QtCore, QtGui, QtWidgets

from utils.annot_core import list_images


class MediaMixin:
    # ---------- Path handling ----------
    def browse_in(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose input folder", self.input_dir or "")
        if d:
            self.in_edit.setText(d); self.on_in_changed()

    def browse_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose output folder", self.output_dir or "")
        if d:
            self.out_edit.setText(d); self.on_out_changed()

    def on_in_changed(self):
        self.input_dir = self.in_edit.text().strip()
        if hasattr(self, "app_settings"):
            self.app_settings.setValue("input_dir", self.input_dir)
        self.refresh_image_list()
        # index/labels will refresh on next load

    def on_out_changed(self):
        self.output_dir = self.out_edit.text().strip()
        os.makedirs(self.output_dir, exist_ok=True)
        if hasattr(self, "app_settings"):
            self.app_settings.setValue("output_dir", self.output_dir)
        if getattr(self, "current_setting", None):
            self._update_shard_mask_coverage()

    # ---------- Image lists ----------
    def refresh_image_list(self):
        """
        Build the working image list for navigation:
        - With a setting: shard minus 'done'
        - Without a setting (or plain group filter): full (or filtered) list
        """
        if getattr(self, "current_setting", None):
            rel_all = self.current_setting.get("shard_rel", [])
            done = set((self.current_setting.get("done_rel", [])) or [])
            rel_left = [rp for rp in rel_all if rp not in done]
            self.img_list = self.settings_store.to_abs_list(self.input_dir, rel_left)
        elif getattr(self, "group_filter_active", False) and getattr(self, "group_selected_paths", []):
            self.img_list = list(self.group_selected_paths)
        else:
            self.img_list = list_images(self.input_dir)

        if not self.img_list:
            self.status.showMessage("No images found in input folder or current group/setting.")

    # ---------- Loading ----------
    def load_random_image(self):
        if not self.img_list:
            self.refresh_image_list()
            if not self.img_list:
                QtWidgets.QMessageBox.warning(self, "No Images", "No images in input folder."); return
        self.current_img_path = random.choice(self.img_list)
        self.load_image(self.current_img_path)

    def open_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open image", self.input_dir or "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if p:
            self.current_img_path = p; self.load_image(p)

    def load_image(self, path: str):
        # Clear any Z-stack secondary view if the host window implements it
        if hasattr(self, "_clear_zstack"):
            try:
                self._clear_zstack()
            except Exception:
                pass

        # clear scene / tools state
        self.scene.clear(); self.poly_items.clear(); self.redo_stack.clear()
        self.points.clear(); self.vertex_items.clear(); self.rubber_item = None; self.hover_pos = None
        self.freehand_active = False
        self.view.resetTransform()
        self.next_inst_id = 1
        self.sam_mask = None
        self.sam_poly_items.clear()

        # Load via QPixmap (fallback to OpenCV)
        pm = QtGui.QPixmap(path)
        if pm.isNull():
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                QtWidgets.QMessageBox.critical(self, "Load Error", f"Failed to open: {path}"); return
            if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            else: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            qimg = QtGui.QImage(img.data, w, h, img.strides[0], QtGui.QImage.Format.Format_RGB888)
            pm = QtGui.QPixmap.fromImage(qimg)
        self.pixmap_item = self.scene.addPixmap(pm); self.pixmap_item.setZValue(-10)
        # keep originals for view adjustments
        self._orig_pm = QtGui.QPixmap(pm)

        # empty SAM overlay
        self.sam_overlay_item = QtWidgets.QGraphicsPixmapItem(); self.sam_overlay_item.setZValue(-5)
        self.scene.addItem(self.sam_overlay_item)

        self.image_size = (pm.width(), pm.height())
        self.scene.setSceneRect(QtCore.QRectF(0, 0, pm.width(), pm.height()))
        self.setWindowTitle(f"Segmentation Annotator — {os.path.basename(path)}")
        self.fit_view()

        # Prepare SAM RGB
        try:
            qimg = pm.toImage().convertToFormat(QtGui.QImage.Format.Format_RGB888)
            w, h = qimg.width(), qimg.height()
            ptr = qimg.bits(); ptr.setsize(h * w * 3)
            arr = np.frombuffer(ptr, np.uint8).reshape(h, w, 3)
            self._orig_rgb = arr.copy()
            self.sam_rgb = arr.copy()
            if self.sam_engine is not None:
                self.sam_engine.set_image(self.sam_rgb)
        except Exception:
            self.sam_rgb = None
            self._orig_rgb = None
            self.status.showMessage("Failed to prepare image for SAM.")

        # Apply current view sliders (will replace the pixmap we just added)
        try:
            self._apply_view_adjustments(update_sam=False)
        except Exception:
            pass

        # Update nav badges
        self._update_index_label()
        self._update_mask_badge()

    # ---------- View ----------
    def fit_view(self):
        # Fit the whole scene (main + Z-stack if present)
        if self.scene is None:
            return
        rect = self.scene.sceneRect()
        if rect.isNull() and self.pixmap_item is not None:
            rect = self.pixmap_item.sceneBoundingRect()
        if rect.isNull():
            return
        self.view.fitInView(rect, QtCore.Qt.AspectRatioMode.KeepAspectRatio)


    def reset_zoom(self):
        self.view.resetTransform()

    # ---------- Save ----------

    def save_mask(self):
        if not self.image_size or not self.current_img_path:
            return
        w, h = self.image_size
        inst = np.zeros((h, w), np.uint16)

        for it in self.poly_items:
            polyf = it.path().toFillPolygon()
            pts = np.array([[p.x(), p.y()] for p in polyf], dtype=np.float32)
            if len(pts) < 3:
                continue
            arr = np.round(pts).astype(np.int32)

            # fetch instance id (Qt item data first, then attribute)
            val = 0
            try:
                v0 = it.data(0)
                if v0 is not None:
                    val = int(v0)
            except Exception:
                val = 0
            if val <= 0:
                try:
                    v1 = getattr(it, "inst_id", 0)
                    val = int(v1) if v1 else 0
                except Exception:
                    val = 0
            if val <= 0:
                # last-resort: allocate one (shouldn't happen with the code above)
                val = int(self.next_inst_id); self.next_inst_id += 1
                try:
                    it.inst_id = val
                    it.setData(0, val)
                except Exception:
                    pass

            val = max(1, min(65535, int(val)))
            cv2.fillPoly(inst, [arr], val)

        base = os.path.splitext(os.path.basename(self.current_img_path))[0]
        out_inst = os.path.join(self.output_dir, base + "_inst.png")
        out_bin  = os.path.join(self.output_dir, base + "_mask.png")
        cv2.imwrite(out_inst, inst)
        cv2.imwrite(out_bin, (inst > 0).astype(np.uint8) * 255)
        self.status.showMessage("Saved instance and binary masks.")
        self._update_mask_badge()

        # ---- HFBA hook: save a seed from the current mask (binary: inst>0) ----
        if hasattr(self, "hfba"):
            try:
                mask_np = (inst > 0).astype(np.uint8)  # seed expects uint8/bool
                self.hfba.on_mask_saved(self.current_img_path, mask_np)
            except Exception as e:
                # non-fatal; keep normal flow
                try:
                    self.status.showMessage(f"HFBA seed save failed: {e}")
                except Exception:
                    pass
        # ----------------------------------------------------------------------

        # update setting progress if active
        if getattr(self, "current_setting_name", None) and getattr(self, "current_setting", None):
            from utils.session_settings import _norm_rel
            rel = _norm_rel(self.input_dir, os.path.abspath(self.current_img_path))
            self.settings_store.mark_done(self.current_setting_name, rel)
            self.current_setting = self.settings_store.load(self.current_setting_name)
            self._update_progress()
            try:
                self.img_list.remove(self.current_img_path)
            except ValueError:
                pass
            self._update_shard_mask_coverage()

    # ---------- Navigation backbone ----------
    def _relevant_nav_list(self, include_done: bool = False) -> List[str]:
        """
        Remaining-by-default list used by Prev/Next.
        """
        if getattr(self, "current_setting", None):
            rel_all = self.current_setting.get("shard_rel", [])
            if include_done:
                rel_list = rel_all
            else:
                done = set((self.current_setting.get("done_rel", [])) or [])
                rel_list = [rp for rp in rel_all if rp not in done]
            return self.settings_store.to_abs_list(self.input_dir, rel_list)
        return list_images(self.input_dir)

    def _nav_basis_full(self) -> List[str]:
        """
        Full indexing basis for the editable i/N:
        - With a setting: the entire shard (including 'done')
        - Without a setting: all images in input_dir
        """
        if getattr(self, "current_setting", None):
            rel_all = self.current_setting.get("shard_rel", []) or []
            return self.settings_store.to_abs_list(self.input_dir, rel_all)
        return list_images(self.input_dir)

    def _advance(self, step: int):
        nav = self._relevant_nav_list(include_done=False)
        if not nav:
            QtWidgets.QMessageBox.information(self, "No images", "No images to navigate."); return
        cur = os.path.abspath(self.current_img_path) if self.current_img_path else None
        try:
            i = nav.index(cur) if cur else 0
        except ValueError:
            # if current not in remaining list, jump via full list
            nav = self._relevant_nav_list(include_done=True)
            if not nav:
                QtWidgets.QMessageBox.information(self, "No images", "No images to navigate."); return
            try:
                i = nav.index(cur) if cur else 0
            except ValueError:
                i = 0
        j = (i + step) % len(nav)
        self.current_img_path = nav[j]
        self.load_image(self.current_img_path)

    def next_image(self):
        self._advance(+1)

    def prev_image(self):
        self._advance(-1)

    # ---------- Jump-to-index (editable i/N) ----------
    def jump_to_index(self, i: int):
        """
        Jump to absolute index 'i' within the *full* basis:
          - setting active → full shard (include done)
          - no setting     → all images in folder
        """
        nav_full = self._nav_basis_full()
        if not nav_full:
            QtWidgets.QMessageBox.information(self, "No images", "No images to navigate."); return

        N = len(nav_full)
        if i < 1 or i > N:
            QtWidgets.QMessageBox.information(self, "Out of range",
                                              f"Please enter a value between 1 and {N}.")
            return

        self.current_img_path = nav_full[i - 1]
        self.load_image(self.current_img_path)
