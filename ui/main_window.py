from __future__ import annotations
import os, random
from typing import List, Optional, Tuple
from hfba.hfba_window_mixin import HfbaWindowMixin
import numpy as np
import cv2
from PyQt6 import QtCore, QtGui, QtWidgets
# add this if missing:
# from PyQt6.QtGui import QIntValidator  # or use QtGui.QIntValidator below

from utils.GroupPickerDialog import GroupPickerDialog
from utils.session_settings import SettingsStore, SessionData, _norm_rel
from utils.annot_core import (
    DEFAULT_INPUT_DIR, list_images, _pick_k_indices, _pick_groups_even, get_sorted_groups
)

from hfba.hfba_window_mixin import HfbaWindowMixin
from .image_view import ImageView
from .main_window_media import MediaMixin
from .main_window_annot_sam import AnnotSamMixin


class MainWindow(QtWidgets.QMainWindow, MediaMixin, AnnotSamMixin, HfbaWindowMixin):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Segmentation Annotator — Polygon Tool + SAM")
        self.resize(1200, 820)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.view = ImageView(); self.view.setScene(self.scene)
        self.setCentralWidget(self.view)

        # Data
        self.pixmap_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self.sam_overlay_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self.current_img_path: Optional[str] = None
        self.image_size: Optional[Tuple[int, int]] = None
        self.input_dir = DEFAULT_INPUT_DIR
        self.output_dir = os.path.join(os.getcwd(), "annot_masks"); os.makedirs(self.output_dir, exist_ok=True)
        self.img_list: List[str] = []
        self.group_filter_active: bool = False
        self.group_selected_paths: List[str] = []

        # Settings / sessions
        self.settings_store = SettingsStore()
        self.current_setting_name: Optional[str] = None
        self.current_setting: Optional[dict] = None

        # Navigation / indicators
        self.idx_edit = QtWidgets.QLineEdit("")     # editable "i"
        self.idx_edit.setFixedWidth(56)
        self.idx_edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.idx_edit.setPlaceholderText("i")
        self.idx_edit.setValidator(QtGui.QIntValidator(1, 1, self.idx_edit))  # max will update with N
        self.lbl_slash = QtWidgets.QLabel("/")
        self.lbl_total = QtWidgets.QLabel("0")      # shows "N"
        self.lbl_mask = QtWidgets.QLabel("")
        self.lbl_mask.setStyleSheet("color: #008000;")
        self.lbl_setting = QtWidgets.QLabel("Setting: —")
        self.lbl_setting.setStyleSheet("color: #555;")
        self.lbl_shard_masks = QtWidgets.QLabel("")

        # Drawing state
        self.points: List[QtCore.QPointF] = []
        self.vertex_items: List[QtWidgets.QGraphicsEllipseItem] = []
        self.rubber_item: Optional[QtWidgets.QGraphicsPathItem] = None
        self.hover_pos: Optional[QtCore.QPointF] = None
        self.poly_items: List[QtWidgets.QGraphicsItem] = []
        self.redo_stack: List[QtWidgets.QGraphicsItem] = []
        self.freehand_active: bool = False
        self.freehand_min_step: float = 3.0
        self.next_inst_id: int = 1

        # SAM state
        self.sam_engine = None
        self.sam_model_type: str = "vit_l"
        self.sam_ckpt: Optional[str] = os.path.join("checkpoints", "vit_l_lm.pth")
        self.sam_mask: Optional[np.ndarray] = None
        self.sam_rgb: Optional[np.ndarray] = None
        self.sam_poly_items: List[QtWidgets.QGraphicsItem] = []
        self._sam_loaded: Optional[Tuple[str, str]] = None

        self._build_ui()
        self._connect()


        from hfba import HfbaController
        self.hfba = HfbaController(self)  # adds HFBA toolbar row
        self.refresh_image_list()
        self.load_random_image()
        self.act_sam_box.setChecked(True)
        if self.sam_ckpt:
            self._build_sam_engine()

        

    # ---------- UI ----------
    def _build_ui(self):
        # Row 1 — IO
        tb_main = QtWidgets.QToolBar("Main"); tb_main.setMovable(False)
        self.addToolBar(tb_main)

        self.in_edit = QtWidgets.QLineEdit(self.input_dir)
        self.out_edit = QtWidgets.QLineEdit(self.output_dir)
        self._btn_in = QtWidgets.QToolButton(); self._btn_in.setText("Browse In…")
        self._btn_out = QtWidgets.QToolButton(); self._btn_out.setText("Browse Out…")
        tb_main.addWidget(QtWidgets.QLabel("Input:")); tb_main.addWidget(self.in_edit); tb_main.addWidget(self._btn_in)
        tb_main.addSeparator()
        tb_main.addWidget(QtWidgets.QLabel("Output:")); tb_main.addWidget(self.out_edit); tb_main.addWidget(self._btn_out)
        tb_main.addSeparator()

        # Core actions
        self.act_random = QtGui.QAction("Random Image", self)
        self.act_open = QtGui.QAction("Open…", self)
        self.act_save = QtGui.QAction("Save Mask", self)
        self.act_clear = QtGui.QAction("Clear Anns", self)
        self.act_fit = QtGui.QAction("Fit", self)
        self.act_reset_zoom = QtGui.QAction("Reset Zoom", self)
        for a in (self.act_random, self.act_open, self.act_save, self.act_clear, self.act_fit, self.act_reset_zoom):
            tb_main.addAction(a)

        # Row 2 — Groups / Settings
        self.addToolBarBreak()
        tb_groups = QtWidgets.QToolBar("Groups/Settings"); tb_groups.setMovable(False)
        self.addToolBar(tb_groups)

        self.btn_groups = QtWidgets.QToolButton(); self.btn_groups.setText("Groups…")
        self.btn_groups.clicked.connect(self.open_group_selector)
        tb_groups.addWidget(self.btn_groups)
        tb_groups.addSeparator()
        tb_groups.addWidget(self.lbl_setting)

        self.prog = QtWidgets.QProgressBar()
        self.prog.setMinimumWidth(220)
        self.prog.setVisible(False)
        self.prog.setFormat("%v / %m done")
        tb_groups.addSeparator()
        tb_groups.addWidget(self.prog)
        tb_groups.addSeparator()
        tb_groups.addWidget(self.lbl_shard_masks)

        # Row 3 — Navigation (Prev/Next + editable i/N + per-image mask badge)
        self.addToolBarBreak()
        tb_nav = QtWidgets.QToolBar("Navigation"); tb_nav.setMovable(False)
        self.addToolBar(tb_nav)

        self.act_prev = QtGui.QAction("◀ Prev", self)
        self.act_next = QtGui.QAction("Next ▶", self)
        self.act_prev.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Left))
        self.act_next.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Right))
        tb_nav.addAction(self.act_prev)
        tb_nav.addAction(self.act_next)
        tb_nav.addSeparator()

        # Editable i/N
        self.idx_edit = QtWidgets.QLineEdit()
        self.idx_edit.setFixedWidth(64)
        self.idx_edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.idx_edit.setValidator(QtGui.QIntValidator(1, 1, self))  # will update range dynamically
        self.idx_edit.returnPressed.connect(self.on_index_entered)

        self.lbl_total = QtWidgets.QLabel("/0")
        tb_nav.addWidget(self.idx_edit)
        tb_nav.addWidget(self.lbl_total)

        tb_nav.addSeparator()
        self.lbl_mask = QtWidgets.QLabel("")
        self.lbl_mask.setStyleSheet("color: #008000;")
        tb_nav.addWidget(self.lbl_mask)


        # Row 4 — SAM & edit tools
        self.addToolBarBreak()
        tb_sam = QtWidgets.QToolBar("SAM"); tb_sam.setMovable(False)
        self.addToolBar(tb_sam)

        tb_sam.addWidget(QtWidgets.QLabel("SAM .pth:"))
        self.sam_path_edit = QtWidgets.QLineEdit(self.sam_ckpt or "")
        self.sam_path_edit.setReadOnly(True)
        tb_sam.addWidget(self.sam_path_edit)
        self.btn_sam_ckpt = QtWidgets.QToolButton(); self.btn_sam_ckpt.setText("Browse…")
        tb_sam.addWidget(self.btn_sam_ckpt)

        tb_sam.addSeparator()
        self.act_sam_box = QtGui.QAction("Box", self); self.act_sam_box.setCheckable(True)
        self.act_sam_pos = QtGui.QAction("+Dot", self); self.act_sam_pos.setCheckable(True)
        self.act_sam_neg = QtGui.QAction("−Dot", self); self.act_sam_neg.setCheckable(True)
        self.sam_group = QtGui.QActionGroup(self); self.sam_group.setExclusive(True)
        for a in (self.act_sam_box, self.act_sam_pos, self.act_sam_neg):
            self.sam_group.addAction(a); tb_sam.addAction(a)

        tb_sam.addSeparator()
        self.btn_sam_clear = QtWidgets.QToolButton(); self.btn_sam_clear.setText("Clear Prompts")
        tb_sam.addWidget(self.btn_sam_clear)

        self.act_select = QtGui.QAction("Select", self); self.act_select.setCheckable(True)
        self.act_annot = QtGui.QAction("Annotate", self); self.act_annot.setCheckable(True)
        self.act_pan = QtGui.QAction("Pan", self); self.act_pan.setCheckable(True)
        self.act_freehand = QtGui.QAction("Freehand", self); self.act_freehand.setCheckable(True)
        self.act_del = QtGui.QAction("Delete Selected", self)
        self.act_undo = QtGui.QAction("Undo", self)
        self.act_redo = QtGui.QAction("Redo", self)
        self.act_edit_vertices = QtGui.QAction("Edit Vertices", self); self.act_edit_vertices.setCheckable(True)
        self.act_edit_vertices.setShortcut(QtGui.QKeySequence("E"))
        self.act_undo.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self.act_redo.setShortcut(QtGui.QKeySequence.StandardKey.Redo)
        self.act_del.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_Delete))
        for a in (self.act_select, self.act_annot, self.act_freehand, self.act_pan,
                  self.act_del, self.act_undo, self.act_redo, self.act_edit_vertices):
            tb_sam.addAction(a)

        self.status = self.statusBar()

    def _index_basis_full(self) -> list[str]:
        """
        Basis for editable i/N:
        - with a setting → full shard (include done)
        - without a setting → all images in input_dir
        """
        if getattr(self, "current_setting", None):
            rel_all = self.current_setting.get("shard_rel", []) or []
            return self.settings_store.to_abs_list(self.input_dir, rel_all)
        return list_images(self.input_dir)

    def _update_index_label(self):
        """Update editable i/N text + validator range; no empty f-strings used."""
        nav_full = self._index_basis_full()
        N = len(nav_full)
        # keep validator in sync
        self.idx_edit.setValidator(QtGui.QIntValidator(1, max(1, N), self))
        # show totals
        self.lbl_total.setText(f"/{N}")

        if not self.current_img_path or not nav_full:
            self.idx_edit.setText("")
            return

        cur = os.path.abspath(self.current_img_path)
        try:
            i = nav_full.index(cur) + 1
        except ValueError:
            i = 1
        # put index into the textbox
        self.idx_edit.setText(str(i))

    def _connect(self):
        # IO
        self._btn_in.clicked.connect(self.browse_in)
        self._btn_out.clicked.connect(self.browse_out)
        self.in_edit.editingFinished.connect(self.on_in_changed)
        self.out_edit.editingFinished.connect(self.on_out_changed)

        self.act_random.triggered.connect(self.load_random_image)
        self.act_open.triggered.connect(self.open_file)
        self.act_save.triggered.connect(self.save_mask)
        self.act_clear.triggered.connect(self.clear_overlays)
        self.act_fit.triggered.connect(self.fit_view)
        self.act_reset_zoom.triggered.connect(self.reset_zoom)

        # Navigation
        self.act_prev.triggered.connect(self.prev_image)
        self.act_next.triggered.connect(self.next_image)
        self.idx_edit.returnPressed.connect(self.on_index_entered)

        # Annot/SAM hooks
        self.act_edit_vertices.toggled.connect(self.on_toggle_edit_vertices)
        self.scene.selectionChanged.connect(self._on_selection_changed)
        self.act_select.toggled.connect(self.on_toggle_select)
        self.act_annot.toggled.connect(self.on_toggle_annot)
        self.act_pan.toggled.connect(self.on_toggle_pan)
        self.act_freehand.toggled.connect(self.on_toggle_freehand)

        self.act_del.triggered.connect(self.delete_selected)
        self.act_undo.triggered.connect(self.undo)
        self.act_redo.triggered.connect(self.redo)

        self.view.pointAdded.connect(self.on_point)
        self.view.finishPoly.connect(self.finish_polygon)
        self.view.cursorMoved.connect(self.on_cursor_moved)
        self.view.escPressed.connect(self.cancel_drawing)

        # SAM
        self.act_sam_box.toggled.connect(lambda on: self._set_sam_ui_mode(self.view.SAM_BOX if on else self.view.SAM_NONE))
        self.act_sam_pos.toggled.connect(lambda on: self._set_sam_ui_mode(self.view.SAM_DOT_POS if on else self.view.SAM_NONE))
        self.act_sam_neg.toggled.connect(lambda on: self._set_sam_ui_mode(self.view.SAM_DOT_NEG if on else self.view.SAM_NONE))
        self.btn_sam_ckpt.clicked.connect(self._on_sam_load_ckpt)
        self.btn_sam_clear.clicked.connect(self._clear_sam_prompts)
        self.view.samPromptsChanged.connect(self._on_sam_prompts_changed)
        self.view.samBoxFinished.connect(self._on_sam_box_finished)

    # ---------- Settings / workload dialog ----------
    def open_group_selector(self):
        try:
            groups = get_sorted_groups(self.input_dir)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Grouping failed", f"Could not scan input folder:\n{e}")
            return
        if not groups:
            QtWidgets.QMessageBox.information(self, "No groups", "No groups found in the input folder.")
            return

        dlg = GroupPickerDialog(groups, existing_settings=self.settings_store.list_names(), parent=self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        p = dlg.params()
        load_name = p.get("load_setting", "")
        new_name  = p.get("setting_name", "")
        total_users = int(p.get("total_users", 1))
        user_no     = int(p.get("user_no", 1))

        if load_name:
            try:
                sess = self.settings_store.load(load_name)
            except Exception as e:
                #QtWidgets.QMessageBox.warning(self, "Load failed", f"Could not load setting '{}':\n{}".format(load_name, e))
                return
            sess["total_users"] = total_users
            sess["user_no"] = user_no
            sess["shard_rel"] = self.settings_store.shard_of(sess.get("assigned_rel", []), total_users, user_no)
            sd = SessionData(**{
                "name": sess["name"],
                "input_dir": sess["input_dir"],
                "selected_groups": sess.get("selected_groups", []),
                "images_per_group": sess.get("images_per_group", 1),
                "groups_to_use": sess.get("groups_to_use", 0),
                "assigned_rel": sess.get("assigned_rel", []),
                "total_users": total_users,
                "user_no": user_no,
                "shard_rel": sess["shard_rel"],
                "done_rel": sess.get("done_rel", []),
            })
            self.settings_store.save(sd)
            self.current_setting_name = sd.name
            self.current_setting = self.settings_store.load(sd.name)
        else:
            sel_groups = p["selected_groups"] or list(groups.keys())
            want_groups = int(p["groups_to_use"])
            if want_groups > 0 and want_groups < len(sel_groups):
                pick_idx = _pick_groups_even(len(sel_groups), want_groups)
                sel_groups = [sel_groups[i] for i in pick_idx]

            k = int(p["images_per_group"])
            selected_abs: List[str] = []
            for g in sel_groups:
                files = groups[g]
                if not files: 
                    continue
                idx = _pick_k_indices(len(files), k)
                for i in idx:
                    selected_abs.append(os.path.join(self.input_dir, files[i]))

            assigned_rel = self.settings_store.to_rel_list(self.input_dir, sorted(selected_abs))
            shard_rel = self.settings_store.shard_of(assigned_rel, total_users, user_no)

            name = new_name or f"session_{len(self.settings_store.list_names())+1}"
            sd = SessionData(
                name=name,
                input_dir=self.input_dir,
                selected_groups=list(sel_groups),
                images_per_group=k,
                groups_to_use=want_groups,
                assigned_rel=assigned_rel,
                total_users=total_users,
                user_no=user_no,
                shard_rel=shard_rel,
                done_rel=[],
            )
            self.settings_store.save(sd)
            self.current_setting_name = sd.name
            self.current_setting = self.settings_store.load(sd.name)

        # Apply setting
        self.group_filter_active = True
        self.refresh_image_list()
        self._update_progress()
        self._update_setting_badge()
        self._update_shard_mask_coverage()

        # Load first image in shard (if any)
        if self.img_list:
            self.current_img_path = self.img_list[0]
            self.load_image(self.current_img_path)
        else:
            QtWidgets.QMessageBox.information(self, "No images", "This shard has no remaining images.")
            self._clear_index_box()

        nm = self.current_setting_name or ""
        tot = len(self.current_setting.get("shard_rel", [])) if self.current_setting else 0
        self.status.showMessage(f"Setting: {nm} — user {user_no}/{total_users} → {tot} images.")

    # ---------- Progress / badges ----------
    def _update_progress(self):
        if not self.current_setting:
            self.prog.setVisible(False); return
        shard = self.current_setting.get("shard_rel", []) or []
        done  = set(self.current_setting.get("done_rel", []) or [])
        done_cnt = sum(1 for rp in shard if rp in done)
        self.prog.setVisible(True)
        self.prog.setMaximum(max(1, len(shard)))
        self.prog.setValue(done_cnt)

    def _update_setting_badge(self):
        if not self.current_setting:
            self.lbl_setting.setText("Setting: —")
            return
        nm = self.current_setting.get("name", "—")
        u = self.current_setting.get("user_no", 1)
        N = self.current_setting.get("total_users", 1)
        self.lbl_setting.setText(f"Setting: {nm} (user {u}/{N})")

    def _has_mask_for(self, abs_img_path: Optional[str]) -> bool:
        if not abs_img_path: return False
        base = os.path.splitext(os.path.basename(abs_img_path))[0]
        cand = [os.path.join(self.output_dir, base + "_mask.png"),
                os.path.join(self.output_dir, base + "_inst.png")]
        return any(os.path.exists(p) for p in cand)

    def _update_mask_badge(self):
        has = self._has_mask_for(self.current_img_path)
        self.lbl_mask.setText("Mask: ✓" if has else "Mask: ✗")
        self.lbl_mask.setStyleSheet("color: #008000;" if has else "color: #aa0000;")

    def _update_shard_mask_coverage(self):
        if not self.current_setting:
            self.lbl_shard_masks.setText("")
            return
        shard = self.current_setting.get("shard_rel", []) or []
        abs_all = self.settings_store.to_abs_list(self.input_dir, shard)
        x = sum(1 for p in abs_all if self._has_mask_for(p))
        y = len(abs_all)
        self.lbl_shard_masks.setText(f"Masks: {x}/{y}")

    # ---------- Index UI helpers ----------
    def _clear_index_box(self):
        self.idx_edit.blockSignals(True)
        self.idx_edit.clear()
        self.idx_edit.blockSignals(False)
        self.lbl_total.setText("0")
        self.idx_edit.setValidator(QtGui.QIntValidator(1, 1, self.idx_edit))

    def _update_index_label(self):
        """Update i/N where i is editable."""
        if not self.current_img_path:
            self._clear_index_box()
            return

        # Compute full navigation basis for N and current index i
        if self.current_setting:
            shard = self.current_setting.get("shard_rel", []) or []
            rel = _norm_rel(self.input_dir, os.path.abspath(self.current_img_path))
            try:
                i = shard.index(rel) + 1
            except ValueError:
                # fallback: locate within full-shard absolute list
                nav_full = self._relevant_nav_list(include_done=True)
                try:
                    i = nav_full.index(os.path.abspath(self.current_img_path)) + 1
                    shard = nav_full
                except ValueError:
                    self._clear_index_box()
                    return
            N = len(shard)
        else:
            all_abs = list_images(self.input_dir)
            try:
                i = all_abs.index(os.path.abspath(self.current_img_path)) + 1
            except ValueError:
                self._clear_index_box(); return
            N = len(all_abs)

        # Push to UI without triggering jump
        self.idx_edit.blockSignals(True)
        self.idx_edit.setText(str(i))
        self.idx_edit.blockSignals(False)
        self.lbl_total.setText(str(max(1, N)))
        self.idx_edit.setValidator(QtGui.QIntValidator(1, max(1, N), self.idx_edit))

    def on_index_entered(self):
        text = self.idx_edit.text().strip()
        if not text.isdigit():
            return
        i = int(text)
        nav_full = self._index_basis_full()
        N = len(nav_full)
        if N == 0:
            return
        if i < 1 or i > N:
            QtWidgets.QMessageBox.information(self, "Out of range", f"Please enter a value between 1 and {N}.")
            # snap back to valid value
            self._update_index_label()
            return
        # perform the jump
        self.current_img_path = nav_full[i - 1]
        self.load_image(self.current_img_path)  # this will refresh i/N & mask badge

