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

from .image_view import ImageView
from .main_window_media import MediaMixin
from .main_window_annot_sam import AnnotSamMixin
from .zstack_mixin import ZStackMixin





class MainWindow(QtWidgets.QMainWindow, MediaMixin, AnnotSamMixin, HfbaWindowMixin, ZStackMixin):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Segmentation Annotator — Polygon Tool + SAM")
        self.resize(1200, 820)
        
        # Persistent Settings
        self.app_settings = QtCore.QSettings("QuantimBio", "SegmentationAnnotator")

        # Graphics Setup
        self.scene = QtWidgets.QGraphicsScene(self)
        self.view = ImageView()
        self.view.setScene(self.scene)
        self.view.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.view.installEventFilter(self)
        self.setCentralWidget(self.view)

        # Data Initialization
        self.pixmap_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self.sam_overlay_item: Optional[QtWidgets.QGraphicsPixmapItem] = None
        self.current_img_path: Optional[str] = None
        self.image_size: Optional[Tuple[int, int]] = None
        
        # Load persistent paths or defaults
        self.input_dir = self.app_settings.value("input_dir", DEFAULT_INPUT_DIR)
        self.output_dir = self.app_settings.value("output_dir", os.path.join(os.getcwd(), "annot_masks"))
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.img_list: List[str] = []
        self.group_filter_active: bool = False
        self.group_selected_paths: List[str] = []

        # Mixin Initialization
        if hasattr(self, "_init_zstack_state"):
            self._init_zstack_state()

        # Settings
        self.settings_store = SettingsStore()
        self.current_setting_name: Optional[str] = None
        self.current_setting: Optional[dict] = None

        # UI Components
        self._init_ui_components()
        
        # Drawing State
        self.points: List[QtCore.QPointF] = []
        self.vertex_items: List[QtWidgets.QGraphicsEllipseItem] = []
        self.rubber_item: Optional[QtWidgets.QGraphicsPathItem] = None
        self.hover_pos: Optional[QtCore.QPointF] = None
        self.poly_items: List[QtWidgets.QGraphicsItem] = []
        self.redo_stack: List[QtWidgets.QGraphicsItem] = []
        self.freehand_active: bool = False
        self.freehand_min_step: float = 3.0
        self.next_inst_id: int = 1

        # SAM State
        self.sam_engine = None
        self.sam_model_type: str = "vit_l"
        # Load persistent SAM checkpoint
        default_ckpt = os.path.join("checkpoints", "vit_l_lm.pth")
        self.sam_ckpt: Optional[str] = self.app_settings.value("sam_ckpt", default_ckpt)
        
        self.sam_mask: Optional[np.ndarray] = None
        self.sam_rgb: Optional[np.ndarray] = None
        self.sam_poly_items: List[QtWidgets.QGraphicsItem] = []
        self._sam_loaded: Optional[Tuple[str, str]] = None

        # View Adjustments
        self.view_brightness: int = 0
        self.view_contrast: int = 0
        self.view_high_contrast: bool = False
        self._orig_rgb = None
        self._orig_pm = None

        # Build UI
        self._build_ui()
        self._connect()

        # Optional HFBA
        try:
            from hfba import HfbaController
            self.hfba = HfbaController(self)
        except ImportError:
            self.hfba = None

        # Initial Load
        self.refresh_image_list()
        self.load_random_image()
        
        # Default Tool
        if hasattr(self, "act_sam_box"):
             self.act_sam_box.setChecked(True)
        
        # Start SAM Load
        if self.sam_ckpt:
            self._build_sam_engine()

    def _init_ui_components(self):
        # Navigation / indicators
        self.idx_edit = QtWidgets.QLineEdit("")
        self.idx_edit.setFixedWidth(56)
        self.idx_edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.idx_edit.setPlaceholderText("i")
        self.idx_edit.setValidator(QtGui.QIntValidator(1, 1, self.idx_edit))
        self.lbl_slash = QtWidgets.QLabel("/")
        self.lbl_total = QtWidgets.QLabel("0")
        self.lbl_mask = QtWidgets.QLabel("")
        self.lbl_mask.setStyleSheet("color: #008000;")
        self.lbl_setting = QtWidgets.QLabel("Setting: —")
        self.lbl_setting.setStyleSheet("color: #555;")
        self.lbl_shard_masks = QtWidgets.QLabel("")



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

        # --- Common shortcuts like other apps ---
        self.act_open.setShortcut(QtGui.QKeySequence.StandardKey.Open)     # Ctrl+O
        self.act_save.setShortcut(QtGui.QKeySequence.StandardKey.Save)     # Ctrl+S
        self.act_random.setShortcut(QtGui.QKeySequence("Ctrl+R"))          # Ctrl+R → random image
        self.act_clear.setShortcut(QtGui.QKeySequence("Ctrl+L"))           # Ctrl+L → clear anns
        self.act_fit.setShortcut(QtGui.QKeySequence("Ctrl+0"))             # Ctrl+0 → fit
        self.act_reset_zoom.setShortcut(QtGui.QKeySequence("Ctrl+9"))      # Ctrl+9 → reset zoom

        # Quit action (Ctrl+Q)
        self.act_quit = QtGui.QAction("Quit", self)
        self.act_quit.setShortcut(QtGui.QKeySequence.StandardKey.Quit)

        for a in (
            self.act_random,
            self.act_open,
            self.act_save,
            self.act_clear,
            self.act_fit,
            self.act_reset_zoom,
            self.act_quit,
        ):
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

        # Row — View (brightness/contrast)
        self.addToolBarBreak()
        tb_view = QtWidgets.QToolBar("View"); tb_view.setMovable(False)
        self.addToolBar(tb_view)

        tb_view.addWidget(QtWidgets.QLabel("Brightness"))
        self.sld_bright = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_bright.setRange(-100, 100); self.sld_bright.setValue(0); self.sld_bright.setFixedWidth(140)
        tb_view.addWidget(self.sld_bright)

        tb_view.addSeparator()
        tb_view.addWidget(QtWidgets.QLabel("Contrast"))
        self.sld_contrast = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_contrast.setRange(-100, 100); self.sld_contrast.setValue(0); self.sld_contrast.setFixedWidth(140)
        tb_view.addWidget(self.sld_contrast)

        tb_view.addSeparator()
        self.chk_hi_contrast = QtWidgets.QCheckBox("High field contrast")
        tb_view.addWidget(self.chk_hi_contrast)

        tb_view.addSeparator()
        self.btn_view_reset = QtWidgets.QToolButton(); self.btn_view_reset.setText("Reset")
        tb_view.addWidget(self.btn_view_reset)

        # Z-stack toolbar (from mixin)
        if hasattr(self, "_build_zstack_ui"):
            self._build_zstack_ui()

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
        self.act_quit.triggered.connect(self.close)

        # Navigation
        self.act_prev.triggered.connect(self.prev_image)
        self.act_next.triggered.connect(self.next_image)
        self.idx_edit.returnPressed.connect(self.on_index_entered)

        # View adjustments
        try:
            self.sld_bright.valueChanged.connect(self._on_view_adjust_changed)
            self.sld_contrast.valueChanged.connect(self._on_view_adjust_changed)
            self.chk_hi_contrast.toggled.connect(self._on_view_adjust_changed)
            self.btn_view_reset.clicked.connect(self._reset_view_adjustments)
        except Exception:
            pass
        # Z-stack signals
        if hasattr(self, "_connect_zstack_signals"):
            try:
                self._connect_zstack_signals()
            except Exception:
                pass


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

    # ---------- Event / keyboard handling ----------
    def eventFilter(self, obj: QtCore.QObject, ev: QtCore.QEvent) -> bool:
        """
        Forward key presses from the ImageView to MainWindow so that
        Ctrl+Z / Ctrl+Y / Delete / Backspace / navigation keys work
        consistently.

        If a key has no meaning, it will simply do nothing and will
        NEVER crash the program.
        """
        from PyQt6 import QtGui  # safe even if already imported

        if obj is self.view and isinstance(ev, QtGui.QKeyEvent):
            key = ev.key()

            # While editing vertices, let the vertex handles handle Delete/Backspace
            if key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                if getattr(self.view, "_edit_enabled", False):
                    # don't eat the event → goes to ImageView / vertex handles
                    return False

            # Delegate to MainWindow keyPressEvent (which is wrapped in try/except)
            self.keyPressEvent(ev)

            # If we handled it, stop propagation here
            if ev.isAccepted():
                return True

            # Otherwise let normal handling continue (ImageView, etc.)
            return False

        return super().eventFilter(obj, ev)

    def keyPressEvent(self, ev: QtGui.QKeyEvent):
        """
        Central keyboard handler with robust error-guards.

        - Adds common shortcuts (Ctrl+O, Ctrl+S, Ctrl+Q, Ctrl+A, PgUp/PgDn, Home/End, Ctrl+F).
        - Delegates annotation-specific keys (Ctrl+Z/Y, Delete, Backspace, Esc) to AnnotSamMixin.
        - Wraps everything in try/except so *no key press can crash the app*.
        """
        try:
            # -------- Global/common shortcuts --------
            if ev.matches(QtGui.QKeySequence.StandardKey.Open):
                self.open_file()
                ev.accept()
                return

            if ev.matches(QtGui.QKeySequence.StandardKey.Save):
                self.save_mask()
                ev.accept()
                return

            if ev.matches(QtGui.QKeySequence.StandardKey.Quit):
                self.close()
                ev.accept()
                return

            if ev.matches(QtGui.QKeySequence.StandardKey.SelectAll):
                # Select all annotations
                self._select_all_annotations()
                ev.accept()
                return

            # Navigation: PgUp / PgDn / Home / End
            if ev.key() == QtCore.Qt.Key.Key_PageDown:
                self.next_image()
                ev.accept()
                return

            if ev.key() == QtCore.Qt.Key.Key_PageUp:
                self.prev_image()
                ev.accept()
                return

            if ev.key() == QtCore.Qt.Key.Key_Home:
                self._jump_first_image()
                ev.accept()
                return

            if ev.key() == QtCore.Qt.Key.Key_End:
                self._jump_last_image()
                ev.accept()
                return

            # View helper: Ctrl+F → fit view
            if ev.key() == QtCore.Qt.Key.Key_F and ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                self.fit_view()
                ev.accept()
                return

            # -------- Annotation-specific keys (Ctrl+Z, Ctrl+Y, Delete, Backspace, Esc) --------
            # Use the existing logic from AnnotSamMixin, but protect it.
            try:
                AnnotSamMixin.keyPressEvent(self, ev)
                if ev.isAccepted():
                    return
            except Exception as e:
                # Don't allow this to crash the app
                try:
                    self.status.showMessage(f"Key error (annot): {e}")
                except Exception:
                    pass
                return

            # -------- Fallback to default handler (Qt) --------
            try:
                super().keyPressEvent(ev)
            except Exception as e:
                try:
                    self.status.showMessage(f"Key error: {e}")
                except Exception:
                    pass

        except Exception as e:
            # Absolutely last resort: never let a key crash the program
            try:
                self.status.showMessage(f"Unhandled key exception: {e}")
            except Exception:
                pass

    # ---------- Helpers for keyboard shortcuts ----------
    def _select_all_annotations(self):
        """Select all polygon annotations; safe if none."""
        try:
            cnt = 0
            for it in getattr(self, "poly_items", []):
                try:
                    it.setSelected(True)
                    cnt += 1
                except Exception:
                    continue
            if cnt:
                try:
                    self.status.showMessage(f"Selected {cnt} annotation(s).")
                except Exception:
                    pass
        except Exception:
            # totally non-fatal
            pass

    def _jump_first_image(self):
        """Jump to first image in current list; safe if list is empty."""
        try:
            nav_full = self._index_basis_full()
            if not nav_full:
                return
            self.current_img_path = nav_full[0]
            self.load_image(self.current_img_path)
        except Exception as e:
            try:
                self.status.showMessage(f"Jump-to-first failed: {e}")
            except Exception:
                pass

    def _jump_last_image(self):
        """Jump to last image in current list; safe if list is empty."""
        try:
            nav_full = self._index_basis_full()
            if not nav_full:
                return
            self.current_img_path = nav_full[-1]
            self.load_image(self.current_img_path)
        except Exception as e:
            try:
                self.status.showMessage(f"Jump-to-last failed: {e}")
            except Exception:
                pass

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
            except Exception:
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
                # pick k within this group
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
        try:
            self.status.showMessage(f"Setting: {nm} — user {user_no}/{total_users} → {tot} images.")
        except Exception:
            pass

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

    # ---------- View adjustments ----------
    def _reset_view_adjustments(self):
        # Reset UI first (signals will call _on_view_adjust_changed)
        try:
            self.sld_bright.blockSignals(True); self.sld_contrast.blockSignals(True); self.chk_hi_contrast.blockSignals(True)
            self.sld_bright.setValue(0)
            self.sld_contrast.setValue(0)
            self.chk_hi_contrast.setChecked(False)
        finally:
            self.sld_bright.blockSignals(False); self.sld_contrast.blockSignals(False); self.chk_hi_contrast.blockSignals(False)
        self.view_brightness = 0
        self.view_contrast = 0
        self.view_high_contrast = False
        self._apply_view_adjustments(update_sam=False)

    def _on_view_adjust_changed(self, *args):
        try:
            self.view_brightness = int(self.sld_bright.value())
            self.view_contrast = int(self.sld_contrast.value())
            self.view_high_contrast = bool(self.chk_hi_contrast.isChecked())
        except Exception:
            return
        self._apply_view_adjustments(update_sam=False)

    def _apply_view_adjustments(self, update_sam: bool = False):
        """Re-render the displayed pixmap from the original RGB using:
        - optional CLAHE (high field contrast) on L channel (Lab)
        - contrast (alpha = 1 + c/100)
        - brightness (beta = b)"""
        if getattr(self, "_orig_rgb", None) is None or getattr(self, "pixmap_item", None) is None:
            return
        img = self._orig_rgb.copy()

        # High field contrast via CLAHE on L channel (LAB space)
        if getattr(self, "view_high_contrast", False):
            try:
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l2 = clahe.apply(l)
                lab2 = cv2.merge([l2, a, b])
                img = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)
            except Exception:
                pass  # be forgiving

        # Contrast/Brightness
        alpha = 1.0 + (float(getattr(self, "view_contrast", 0)) / 100.0)   # contrast
        beta = float(getattr(self, "view_brightness", 0))                   # brightness shift
        try:
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        except Exception:
            # Fallback manual clip
            import numpy as _np
            img = _np.clip(img.astype(_np.float32) * alpha + beta, 0, 255).astype(_np.uint8)

        # Update view pixmap
        # Update view pixmap
        h, w = img.shape[:2]
        qimg = QtGui.QImage(img.data, w, h, img.strides[0], QtGui.QImage.Format.Format_RGB888)
        pm = QtGui.QPixmap.fromImage(qimg)
        try:
            self.pixmap_item.setPixmap(pm)
            # If Z-stack mixin is active, keep the dual-view layout in sync
            if hasattr(self, "_update_dual_view_layout"):
                self._update_dual_view_layout()
        except Exception:
            pass

