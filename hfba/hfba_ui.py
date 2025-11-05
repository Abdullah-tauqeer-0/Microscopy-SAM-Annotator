# hfba_ui.py
from __future__ import annotations
from typing import Optional
import os
import numpy as np
import cv2
from PyQt6 import QtWidgets, QtCore

from .engine import HfbaEngine
from .session import ensure_session_dirs, read_cfg, write_cfg
from .seed_store import SeedStore
from .workers import PredictWorker, TrainWorker
from .app_adapters import (
    get_current_image_path,
    get_current_rgb_from_view,
    set_hfba_overlay,
)


class HfbaController(QtCore.QObject):
    """
    HFBA controller:
      - Seeds collection, (incremental) finetuning, zero-shot/head predictions.
      - Adds an 'HFBA' toolbar:
          [Learn from seeds] [Continuous learning] [Zero-shot Predict]
          [Finetune model (≥3)] [Auto-Annotate]
      - Slot on_mask_saved(...) should be called by your Save Mask flow.
    """
    seed_count_changed = QtCore.pyqtSignal(int)

    def __init__(
        self,
        main_window: QtWidgets.QMainWindow,
        output_dir: Optional[str] = None,
        session_name: Optional[str] = None,
    ):
        super().__init__(main_window)
        self.win = main_window

        # Resolve session/output dirs
        self.output_dir = output_dir or getattr(
            self.win, "output_dir", os.path.join(os.getcwd(), "annot_masks")
        )
        self.session_name = session_name or getattr(
            self.win, "current_setting_name", "hfba_default"
        )

        # Paths & engine
        self.paths = ensure_session_dirs(self.output_dir, self.session_name)
        self.engine = HfbaEngine(self.output_dir, self.session_name)



        # Try to reuse the SAM predictor already loaded for interactive prompts
        try:
            sam_engine = getattr(self.win, "sam_engine", None)
            predictor = getattr(sam_engine, "predictor", None)  # common attribute name
            if predictor is not None:
                self.engine.set_sam_predictor(predictor)
        except Exception:
            pass


        # Stores
        self.seed_store = SeedStore(self.paths["seeds_dir"])

        # UI refs
        self.toolbar: Optional[QtWidgets.QToolBar] = None
        self.chk_learn: Optional[QtWidgets.QCheckBox] = None
        self.chk_cont: Optional[QtWidgets.QCheckBox] = None
        self.btn_zero: Optional[QtWidgets.QPushButton] = None
        self.btn_finetune: Optional[QtWidgets.QPushButton] = None
        self.btn_auto: Optional[QtWidgets.QPushButton] = None
        self.lbl_status: Optional[QtWidgets.QLabel] = None

        # Thread tracking
        self._live_threads: list[QtCore.QThread] = []

        self._connect_ui()

    # -------------------------
    # UI setup / persistence
    # -------------------------
    def _connect_ui(self):
        tb = QtWidgets.QToolBar("HFBA")
        tb.setObjectName("HFBA_Toolbar")
        self.toolbar = tb

        # Learn from seeds
        self.chk_learn = QtWidgets.QCheckBox("Learn from seeds")
        act_learn = QtWidgets.QWidgetAction(self.win)
        act_learn.setDefaultWidget(self.chk_learn)
        tb.addAction(act_learn)

        # Continuous learning
        self.chk_cont = QtWidgets.QCheckBox("Continuous learning")
        act_cont = QtWidgets.QWidgetAction(self.win)
        act_cont.setDefaultWidget(self.chk_cont)
        tb.addAction(act_cont)

        # Zero-shot
        self.btn_zero = QtWidgets.QPushButton("Zero-shot Predict")
        act_zero = QtWidgets.QWidgetAction(self.win)
        act_zero.setDefaultWidget(self.btn_zero)
        tb.addAction(act_zero)

        # Finetune
        self.btn_finetune = QtWidgets.QPushButton("Finetune model (≥3)")
        self.btn_finetune.setEnabled(False)
        act_ft = QtWidgets.QWidgetAction(self.win)
        act_ft.setDefaultWidget(self.btn_finetune)
        tb.addAction(act_ft)

        # Auto-Annotate
        self.btn_auto = QtWidgets.QPushButton("Auto-Annotate")
        self.btn_auto.setToolTip(
            "Use the finetuned head (fallback to zero-shot) to predict a mask and create polygons."
        )
        try:
            self.btn_auto.setEnabled(bool(self.engine.has_head()))
        except Exception:
            # Keep enabled; engine.predict_with_head() will fall back safely.
            self.btn_auto.setEnabled(True)
        act_auto = QtWidgets.QWidgetAction(self.win)
        act_auto.setDefaultWidget(self.btn_auto)
        tb.addAction(act_auto)

        # Status label
        self.lbl_status = QtWidgets.QLabel("Seeds: 0  |  Model: —")
        tb.addWidget(self.lbl_status)

        # Mount toolbar
        self.win.addToolBar(QtCore.Qt.ToolBarArea.TopToolBarArea, tb)

        # Wire actions
        self.btn_zero.clicked.connect(self.on_zero_shot)
        self.btn_finetune.clicked.connect(self.on_finetune)
        self.btn_auto.clicked.connect(self.on_auto_annotate)

        # Load cfg and persist flags
        cfg = read_cfg(self.paths["cfg_path"])
        self.chk_learn.setChecked(bool(cfg.get("learn_from_seeds", False)))
        self.chk_cont.setChecked(bool(cfg.get("continuous_learning", False)))
        self.chk_learn.toggled.connect(self._persist_flags)
        self.chk_cont.toggled.connect(self._persist_flags)

        # Initialize status & buttons
        self.seed_count_changed.connect(self._update_seed_count_label)
        self.seed_count_changed.emit(len(self.seed_store.list_seeds()))
        self._update_buttons()

    def _persist_flags(self):
        cfg = read_cfg(self.paths["cfg_path"])
        cfg["learn_from_seeds"] = self.chk_learn.isChecked()
        cfg["continuous_learning"] = self.chk_cont.isChecked()
        write_cfg(self.paths["cfg_path"], cfg)

    def _update_seed_count_label(self, n: int):
        # Prefer engine.has_head; fallback to cfg['model_path']
        has_head = False
        try:
            has_head = bool(self.engine.has_head())
        except Exception:
            cfg = read_cfg(self.paths["cfg_path"])
            has_head = bool(cfg.get("model_path"))

        if self.lbl_status:
            self.lbl_status.setText(f"Seeds: {n}  |  Model: {'✓' if has_head else '—'}")
        self._update_buttons()

    def _update_buttons(self):
        n = len(self.seed_store.list_seeds())
        if self.btn_finetune:
            self.btn_finetune.setEnabled(n >= 3)

    # -------------------------
    # Busy helper
    # -------------------------
    def _set_busy(self, flag: bool, msg: Optional[str] = None):
        widgets = [self.chk_learn, self.chk_cont, self.btn_zero, self.btn_finetune, self.btn_auto]
        for w in widgets:
            if w is None:
                continue
            if w is self.btn_finetune:
                w.setEnabled((not flag) and (len(self.seed_store.list_seeds()) >= 3))
            else:
                w.setEnabled(not flag)
        if hasattr(self.win, "status") and msg:
            self.win.status.showMessage(msg)

    # -------------------------
    # External hook from Save Mask pipeline
    # -------------------------
    @QtCore.pyqtSlot(str, object)
    def on_mask_saved(self, image_path: str, mask_np: np.ndarray):
        """
        Called by your Save Mask flow. Records a seed if enabled; optionally incremental update.
        """
        if not isinstance(mask_np, np.ndarray):
            return

        if self.chk_learn and self.chk_learn.isChecked():
            self.seed_store.save_seed(image_path, mask_np, prompts_meta={})
            self.seed_count_changed.emit(len(self.seed_store.list_seeds()))

            if self.chk_cont and self.chk_cont.isChecked():
                try:
                    self.engine.update_head_incremental(image_path, mask_np, steps=20)
                    if hasattr(self.win, "status"):
                        self.win.status.showMessage("HFBA: incremental update applied.")
                except Exception:
                    pass  # non-fatal

    # -------------------------
    # Image helpers
    # -------------------------
    def _load_rgb_from_path(self) -> Optional[np.ndarray]:
        p = get_current_image_path(self.win)
        if not p:
            return None
        try:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            return None

    def _get_current_rgb(self) -> Optional[np.ndarray]:
        # Robust: try view first, then fall back to disk path
        rgb = get_current_rgb_from_view(self.win)
        if rgb is not None:
            return rgb
        return self._load_rgb_from_path()

    # -------------------------
    # Actions
    # -------------------------
    def on_zero_shot(self):
        rgb = self._get_current_rgb()
        if rgb is None:
            if hasattr(self.win, "status"):
                self.win.status.showMessage("HFBA: no image loaded.")
            return

        def _fn():
            return self.engine.predict_zero_shot(rgb)

        worker = PredictWorker(_fn)

        def _apply(res):
            if isinstance(res, Exception):
                if hasattr(self.win, "status"):
                    self.win.status.showMessage(f"HFBA zero-shot failed: {res}")
                return
            set_hfba_overlay(self.win, res)

        worker.finished.connect(_apply, QtCore.Qt.ConnectionType.QueuedConnection)
        self._track_thread(worker)
        worker.start()

    def on_auto_annotate(self):
        """
        Predict with finetuned head; fallback to zero-shot internally.
        Overlay + convert mask → editable polygons if host provides method.
        """
        rgb = self._get_current_rgb()
        if rgb is None:
            if hasattr(self.win, "status"):
                self.win.status.showMessage("HFBA: no image loaded.")
            return

        def _fn():
            return self.engine.predict_with_head(rgb)

        worker = PredictWorker(_fn)

        def _apply(res):
            if isinstance(res, Exception):
                if hasattr(self.win, "status"):
                    self.win.status.showMessage(f"HFBA auto-annotate failed: {res}")
                return

            # 1) overlay
            set_hfba_overlay(self.win, res)

            # 2) mask → polygons (host utility, if present)
            try:
                add_polys = getattr(self.win, "_append_polygons_from_mask", None)
                if callable(add_polys):
                    add_polys((res > 0).astype(bool), min_area=30)
            except Exception:
                pass

            if hasattr(self.win, "status"):
                self.win.status.showMessage("HFBA auto-annotation done.")

        worker.finished.connect(_apply, QtCore.Qt.ConnectionType.QueuedConnection)
        self._track_thread(worker)
        worker.start()

    def on_finetune(self):
        """
        Finetune the head using current seeds (≥3 required).
        Persists model_path and enables Auto-Annotate on success.
        """
        def _fn():
            # Returns model_path (str) on success, or None if <3 seeds / fail
            return self.engine.finetune_head(steps=120, lr=1e-3)

        worker = TrainWorker(_fn)

        def _done(res):
            self._set_busy(False)
            self.seed_count_changed.emit(len(self.seed_store.list_seeds()))

            if isinstance(res, Exception):
                if hasattr(self.win, "status"):
                    self.win.status.showMessage(f"HFBA finetune failed: {res}")
                QtWidgets.QMessageBox.warning(self.win, "HFBA", f"Finetune failed:\n{res}")
                return

            if res is None:
                if hasattr(self.win, "status"):
                    self.win.status.showMessage("Need ≥3 seeds before finetuning.")
                QtWidgets.QMessageBox.information(self.win, "HFBA", "Need ≥3 seeds before finetuning.")
                return

            # Success: persist model path
            try:
                cfg = read_cfg(self.paths["cfg_path"])
                cfg["model_path"] = res
                write_cfg(self.paths["cfg_path"], cfg)
            except Exception:
                pass

            # Enable Auto-Annotate now that a head exists
            if self.btn_auto:
                try:
                    self.btn_auto.setEnabled(True)
                except Exception:
                    pass

            if hasattr(self.win, "status"):
                self.win.status.showMessage(f"HFBA model trained ✓  Saved: {res}")

        self._set_busy(True, "Finetuning HFBA head…")
        worker.finished.connect(_done, QtCore.Qt.ConnectionType.QueuedConnection)
        self._track_thread(worker)
        worker.start()

    # -------------------------
    # Thread bookkeeping
    # -------------------------
    def _track_thread(self, t: QtCore.QThread):
        self._live_threads.append(t)

        def _cleanup(_=None):
            try:
                t.deleteLater()
            except Exception:
                pass
            try:
                self._live_threads.remove(t)
            except ValueError:
                pass

        try:
            t.finished.connect(_cleanup, QtCore.Qt.ConnectionType.QueuedConnection)
        except Exception:
            pass
        try:
            t.finished.connect(t.deleteLater, QtCore.Qt.ConnectionType.QueuedConnection)
        except Exception:
            pass


