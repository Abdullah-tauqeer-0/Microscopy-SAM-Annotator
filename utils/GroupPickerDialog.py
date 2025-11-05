from __future__ import annotations
from typing import Dict, List, Optional
from PyQt6 import QtCore, QtWidgets
from ._CheckableCombo import _CheckableCombo

class GroupPickerDialog(QtWidgets.QDialog):
    """
    Select groups (multi), sampling, and workload split:
      - total users (N)
      - your user number (1..N)
    Also allows loading an existing setting by name.
    """
    def __init__(self, groups_dict: Dict[str, List[str]], existing_settings: Optional[List[str]] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Groups / Settings")
        self.groups_dict = groups_dict
        self.existing_settings = existing_settings or []
        self._build_ui()

    # --------- UI ---------
    def _build_ui(self):
        lay = QtWidgets.QFormLayout(self)

        # Summary
        n_groups = len(self.groups_dict)
        self.lbl_summary = QtWidgets.QLabel(f"Total groups found: {n_groups}")
        lay.addRow(self.lbl_summary)

        # Groups selector (multi-check)
        self.combo_groups = _CheckableCombo()
        for g in sorted(self.groups_dict.keys()):
            self.combo_groups.add_check_item(g, checked=False)
        self.combo_groups.selectionChanged.connect(self._on_groups_changed)

        self.lbl_groups_sel = QtWidgets.QLabel("Selected groups: 0")
        gbox = QtWidgets.QHBoxLayout()
        gbox_w = QtWidgets.QWidget()
        gbox.addWidget(self.combo_groups, 1)
        gbox.addWidget(self.lbl_groups_sel, 0)
        gbox_w.setLayout(gbox)
        lay.addRow("Groups:", gbox_w)

        # Sampling
        self.spin_imgs_per_group = QtWidgets.QSpinBox()
        self.spin_imgs_per_group.setRange(1, 10000)
        self.spin_imgs_per_group.setValue(5)
        lay.addRow("Images per group:", self.spin_imgs_per_group)

        self.spin_groups_to_use = QtWidgets.QSpinBox()
        self.spin_groups_to_use.setRange(0, max(1, len(self.groups_dict)))
        self.spin_groups_to_use.setValue(0)  # 0 = all selected
        lay.addRow("Limit #groups (0=all):", self.spin_groups_to_use)

        # Existing setting load
        self.combo_load = QtWidgets.QComboBox()
        self.combo_load.addItem("—")  # none
        for name in self.existing_settings:
            self.combo_load.addItem(name)
        lay.addRow("Load existing setting:", self.combo_load)

        # New setting name (optional)
        self.edit_new_name = QtWidgets.QLineEdit()
        self.edit_new_name.setPlaceholderText("e.g., breast_run_A (leave empty to auto-name)")
        lay.addRow("New setting name:", self.edit_new_name)

        # Workload split (applies to both load & new)
        self.spin_total_users = QtWidgets.QSpinBox()
        self.spin_total_users.setRange(1, 128)
        self.spin_total_users.setValue(1)
        self.spin_user_no = QtWidgets.QSpinBox()
        self.spin_user_no.setRange(1, 1)
        self.spin_user_no.setValue(1)
        self.spin_total_users.valueChanged.connect(self._on_total_users_changed)

        split_row = QtWidgets.QHBoxLayout()
        split_w = QtWidgets.QWidget()
        split_row.addWidget(QtWidgets.QLabel("Total users:"))
        split_row.addWidget(self.spin_total_users)
        split_row.addSpacing(10)
        split_row.addWidget(QtWidgets.QLabel("Your user #:"))
        split_row.addWidget(self.spin_user_no)
        split_row.addStretch(1)
        split_w.setLayout(split_row)
        lay.addRow("Workload split:", split_w)

        # Buttons
        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

        self._on_groups_changed(0)

    # --------- Slots ---------
    def _on_groups_changed(self, n: int):
        self.lbl_groups_sel.setText(f"Selected groups: {n}")

    def _on_total_users_changed(self, n: int):
        # keep user_no in 1..n
        self.spin_user_no.setMaximum(max(1, n))
        if self.spin_user_no.value() > n:
            self.spin_user_no.setValue(n)

    # --------- API ---------
    def selected_groups(self) -> List[str]:
        return self.combo_groups.checked_items()

    def params(self) -> dict:
        """Return all dialog parameters."""
        return {
            "selected_groups": self.selected_groups(),
            "images_per_group": int(self.spin_imgs_per_group.value()),
            "groups_to_use": int(self.spin_groups_to_use.value()),
            "setting_name": self.edit_new_name.text().strip(),
            "load_setting": (self.combo_load.currentText().strip()
                             if self.combo_load.currentIndex() > 0 else ""),
            "total_users": int(self.spin_total_users.value()),
            "user_no": int(self.spin_user_no.value()),
        }
