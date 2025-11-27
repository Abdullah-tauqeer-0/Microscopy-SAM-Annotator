from __future__ import annotations

import os
import re
from typing import List, Optional, Dict
import glob
import cv2
from PyQt6 import QtCore, QtGui, QtWidgets

from utils.annot_core import list_images, DEFAULT_INPUT_DIR


# Default folder to look for Z-stack images.
# You can change this string in VS Code if you always keep Z-stack images
# in a specific directory.
DEFAULT_ZSTACK_DIR = r"\\quantimb.eecs.yorku.ca\data0\data\QuantimBio\MDA-MB-231_Tracking images\z-stack\251114_121638_Plate 1"  # or r"C:\path\to\your\zstack_folder"


class ZStackMixin:
    """
    Mixin that adds:
      - Z-stack toolbar (Z value, Z Load button, slice slider, folder picker)
      - Secondary pixmap item shown side-by-side with the main image
      - Helpers for locating and loading Z-stack files.
    """

    # ---------- init / UI wiring ----------

    def _init_zstack_state(self):
        # Graphics
        self.zstack_pixmap_item: Optional[QtWidgets.QGraphicsPixmapItem] = None

        # Data
        self.zstack_paths: List[str] = []
        self.zstack_index: int = -1
        self.zstack_gap: int = 20  # pixels gap between main and Z image

        # Folder where Z-stack images live.
        #  - At startup this is loaded from settings or defaults to DEFAULT_ZSTACK_DIR.
        #  - The user can override it at runtime via the "Folder..." button.
        if hasattr(self, "app_settings"):
            self.zstack_dir: Optional[str] = self.app_settings.value("zstack_dir", DEFAULT_ZSTACK_DIR)
        else:
            self.zstack_dir: Optional[str] = DEFAULT_ZSTACK_DIR

        # UI widgets initialised in _build_zstack_ui
        self.z_edit: Optional[QtWidgets.QLineEdit] = None
        self.btn_z_load: Optional[QtWidgets.QToolButton] = None
        self.sld_z: Optional[QtWidgets.QSlider] = None
        self.lbl_z_index: Optional[QtWidgets.QLabel] = None
        self.btn_z_folder: Optional[QtWidgets.QToolButton] = None
        self.lbl_z_folder: Optional[QtWidgets.QLabel] = None

    def _build_zstack_ui(self):
        """
        Called from MainWindow._build_ui() after the View toolbar is created.
        Adds the 'Z Stack' toolbar row.
        """
        tb_z = QtWidgets.QToolBar("Z Stack")
        tb_z.setMovable(False)

        # place on its own row
        self.addToolBarBreak()
        self.addToolBar(tb_z)

        # Z value + Load
        tb_z.addWidget(QtWidgets.QLabel("Z value"))
        self.z_edit = QtWidgets.QLineEdit()
        self.z_edit.setFixedWidth(40)
        self.z_edit.setPlaceholderText("e.g. 3")
        self.z_edit.setValidator(QtGui.QIntValidator(1, 999, self.z_edit))
        tb_z.addWidget(self.z_edit)

        self.btn_z_load = QtWidgets.QToolButton()
        self.btn_z_load.setText("Z Load")
        self.btn_z_load.setToolTip("Load Z0..Z{value-1} slices for this image")
        tb_z.addWidget(self.btn_z_load)

        # Slice slider
        tb_z.addSeparator()
        tb_z.addWidget(QtWidgets.QLabel("Slice"))
        self.sld_z = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_z.setRange(0, 0)
        self.sld_z.setEnabled(False)
        self.sld_z.setFixedWidth(200)
        tb_z.addWidget(self.sld_z)

        self.lbl_z_index = QtWidgets.QLabel("0/0")
        tb_z.addWidget(self.lbl_z_index)

        # Folder picker
        # tb_z.addSeparator()
        # tb_z.addWidget(QtWidgets.QLabel("Folder"))

        self.btn_z_folder = QtWidgets.QToolButton()
        self.btn_z_folder.setText("Z Folder ")
        self.btn_z_folder.setToolTip("Choose folder that contains Z-stack images")
        tb_z.addWidget(self.btn_z_folder)

        self.lbl_z_folder = QtWidgets.QLabel()
        self.lbl_z_folder.setMinimumWidth(120)
        self.lbl_z_folder.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        tb_z.addWidget(self.lbl_z_folder)

        # initialise label text
        self._update_z_folder_label()

    def _connect_zstack_signals(self):
        """Called from MainWindow._connect()."""
        if self.btn_z_load is not None:
            self.btn_z_load.clicked.connect(self._on_z_load_clicked)
        if self.sld_z is not None:
            self.sld_z.valueChanged.connect(self._on_z_slider_changed)
        if self.btn_z_folder is not None:
            self.btn_z_folder.clicked.connect(self._on_z_folder_clicked)

    # ---------- small helpers ----------

    def _update_z_folder_label(self):
        """Refresh the small label showing which folder is used for Z-stack images."""
        if self.lbl_z_folder is None:
            return
        path = self.zstack_dir
        if not path:
            txt = "(same as input)"
            self.lbl_z_folder.setToolTip("Using input/image folder for Z-stack")
        else:
            # Show only the last folder name, full path in tooltip
            norm = os.path.abspath(path)
            base = os.path.basename(norm.rstrip(os.sep)) or norm
            txt = base
            self.lbl_z_folder.setToolTip(norm)
        self.lbl_z_folder.setText(txt)

    # ---------- core helpers ----------

    def _clear_zstack(self):
        """Remove secondary Z-stack view and reset its UI (but keep the folder)."""
        # Remove graphics item
        if getattr(self, "zstack_pixmap_item", None) is not None:
            try:
                if self.zstack_pixmap_item.scene():
                    self.scene.removeItem(self.zstack_pixmap_item)
            except Exception:
                pass
        self.zstack_pixmap_item = None
        self.zstack_paths = []
        self.zstack_index = -1

        # Reset slider UI
        sld = getattr(self, "sld_z", None)
        if sld is not None:
            try:
                sld.blockSignals(True)
                sld.setRange(0, 0)
                sld.setValue(0)
                sld.setEnabled(False)
            finally:
                sld.blockSignals(False)
        lbl = getattr(self, "lbl_z_index", None)
        if lbl is not None:
            lbl.setText("0/0")

        # Scene rect goes back to main image only
        if getattr(self, "pixmap_item", None) is not None:
            pm = self.pixmap_item.pixmap()
            if not pm.isNull():
                self.scene.setSceneRect(QtCore.QRectF(0, 0, pm.width(), pm.height()))

    def _ensure_zstack_item(self):
        if getattr(self, "zstack_pixmap_item", None) is None:
            self.zstack_pixmap_item = QtWidgets.QGraphicsPixmapItem()
            # between main image (-10) and SAM overlay (-5)
            self.zstack_pixmap_item.setZValue(-9)
            self.scene.addItem(self.zstack_pixmap_item)

    def _update_dual_view_layout(self):
        """
        Position main image and optional Z-stack side-by-side and update scene rect.
        """
        if getattr(self, "pixmap_item", None) is None:
            return
        pm = self.pixmap_item.pixmap()
        if pm.isNull():
            return

        main_w, main_h = pm.width(), pm.height()
        # Main annotation image at origin
        self.pixmap_item.setPos(0, 0)

        # Keep SAM overlay aligned to the main image
        if getattr(self, "sam_overlay_item", None) is not None:
            try:
                self.sam_overlay_item.setPos(0, 0)
            except Exception:
                pass

        # If no Z-stack, scene rect is just the main image
        if getattr(self, "zstack_pixmap_item", None) is None or self.zstack_pixmap_item.pixmap().isNull():
            self.scene.setSceneRect(QtCore.QRectF(0, 0, main_w, main_h))
            return

        z_pm = self.zstack_pixmap_item.pixmap()
        z_w, z_h = z_pm.width(), z_pm.height()
        gap = getattr(self, "zstack_gap", 20)

        # Z image to the right of main
        self.zstack_pixmap_item.setPos(main_w + gap, 0)

        total_w = main_w + gap + z_w
        total_h = max(main_h, z_h)
        self.scene.setSceneRect(QtCore.QRectF(0, 0, total_w, total_h))

    def _load_zstack_slice(self, idx: int):
        """Load and show Z slice at index idx into the secondary pixmap."""
        if not self.zstack_paths or idx < 0 or idx >= len(self.zstack_paths):
            return
        path = self.zstack_paths[idx]

        pm = QtGui.QPixmap(path)
        if pm.isNull():
            # Fallback to OpenCV as in main loader
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is None:
                try:
                    self.status.showMessage(f"Failed to open Z slice: {os.path.basename(path)}")
                except Exception:
                    pass
                return

            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            h, w = img.shape[:2]
            qimg = QtGui.QImage(
                img.data, w, h, img.strides[0],
                QtGui.QImage.Format.Format_RGB888
            )
            pm = QtGui.QPixmap.fromImage(qimg)

        self._ensure_zstack_item()
        self.zstack_pixmap_item.setPixmap(pm)
        self._update_dual_view_layout()


    def _find_zstack_paths(self, main_path: str, z_total: int) -> List[str]:
        """
        Build Z-stack paths by string construction only.

        Example pattern you described:
        main:    A1_10_001_averaged.tif
        z files: A1_03_1_10Z0_Bright Field-High Contrast_001.tif
                A1_03_1_10Z1_Bright Field-High Contrast_001.tif
                ...

        We DO NOT scan the folder. We just build names like:
        <prefix><field_tag>Zk_Bright Field-High Contrast_<idx_tag><ext>
        for k in [0 .. z_total-1].

        You can tweak 'prefix' below to match your dataset.
        """

        # Where to put the files (no scanning, just use this folder)
        folder = self.zstack_dir or getattr(self, "input_dir", None) or os.path.dirname(main_path)
        if not folder:
            return []
        folder = os.path.abspath(folder)

        base = os.path.basename(main_path)
        stem, ext = os.path.splitext(base)
        parts = stem.split("_")
        if len(parts) < 3:
            # we at least expect something like A1_10_001_...
            return []

        field_tag = parts[1]  # "10" in your example main name
        idx_tag = parts[2]    # "001" in your example

        # ------------------------------------------------------------------
        # IMPORTANT: adjust this to how your Z filenames actually look.
        #
        # For your example Z name:
        #   A1_03_1_10Z0_Bright Field-High Contrast_001.tif
        #
        # 'prefix' would be "A1_03_1_" (which you can hardcode if that is fixed),
        # or build it from parts if your rule is different.
        # ------------------------------------------------------------------
        # simplest generic guess:
        prefix = f"{parts[0]}_03_1_"   # -> "A1_"   (CHANGE THIS IF NEEDED)

        z_paths: List[str] = []

        for k in range(z_total):
            filename = f"{prefix}{field_tag}Z{k}_Bright Field-High Contrast_{idx_tag}{ext}"
            z_paths.append(os.path.join(folder, filename))

        return z_paths

    # ---------- UI callbacks ----------

    def _on_z_load_clicked(self):
        """Handle 'Z Load' button: parse Z value, find files, and show first slice."""
        text = self.z_edit.text().strip() if self.z_edit is not None else ""
        if not text:
            QtWidgets.QMessageBox.information(
                self, "Z-stack", "Please enter a Z value first."
            )
            return
        try:
            z_total = int(text)
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Z-stack", "Z value must be an integer (e.g. 3)."
            )
            return
        if z_total <= 0:
            QtWidgets.QMessageBox.warning(
                self, "Z-stack", "Z value must be >= 1."
            )
            return
        if not getattr(self, "current_img_path", None):
            QtWidgets.QMessageBox.information(
                self, "Z-stack", "Open a main image first."
            )
            return

        paths = self._find_zstack_paths(self.current_img_path, z_total)
        if not paths:
            QtWidgets.QMessageBox.information(
                self, "Z-stack",
                "Could not find any matching Z-stack files for this image.\n"
                "Check the Z folder and filename pattern."
            )
            return

        self.zstack_paths = paths
        self.zstack_index = 0

        # Slider UI
        if self.sld_z is not None:
            try:
                self.sld_z.blockSignals(True)
                self.sld_z.setRange(0, len(paths) - 1)
                self.sld_z.setValue(0)
                self.sld_z.setEnabled(len(paths) > 1)
            finally:
                self.sld_z.blockSignals(False)
        if self.lbl_z_index is not None:
            self.lbl_z_index.setText(f"1/{len(self.zstack_paths)}")

        # Load first slice and fit view to show both images
        self._load_zstack_slice(0)
        try:
            self.fit_view()
        except Exception:
            pass

    def _on_z_slider_changed(self, value: int):
        if not self.zstack_paths:
            return
        idx = max(0, min(int(value), len(self.zstack_paths) - 1))
        self.zstack_index = idx
        if self.lbl_z_index is not None:
            self.lbl_z_index.setText(f"{idx + 1}/{len(self.zstack_paths)}")
        # Change only the Z image, keep zoom as is
        self._load_zstack_slice(idx)



    def _on_z_folder_clicked(self):
        """Pick Z-stack folder using native dialog, but start in a light directory."""
        # start somewhere light; user can navigate into the heavy Z folder manually
        start_dir = QtCore.QDir.homePath()

        options = (
            QtWidgets.QFileDialog.Option.ShowDirsOnly |
            QtWidgets.QFileDialog.Option.DontResolveSymlinks |
            QtWidgets.QFileDialog.Option.DontUseCustomDirectoryIcons
        )

        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Z-stack folder",
            start_dir,
            options,
        )
        if not folder:
            return

        self.zstack_dir = folder
        if hasattr(self, "app_settings"):
            self.app_settings.setValue("zstack_dir", self.zstack_dir)
        self._update_z_folder_label()

        if hasattr(self, "status"):
            self.status.showMessage(f"Z-stack folder: {folder}", 3000)


