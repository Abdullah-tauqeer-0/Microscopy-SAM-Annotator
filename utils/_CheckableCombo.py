from PyQt6 import QtCore, QtGui, QtWidgets

class _CheckableCombo(QtWidgets.QComboBox):
    """QComboBox with checkable items and 'N selected' summary text."""
    selectionChanged = QtCore.pyqtSignal(int)  # emits current count of checked items

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setModel(QtGui.QStandardItemModel(self))
        self.view().pressed.connect(self._toggle)
        self.setMinimumWidth(260)
        self._update_text()

    def add_check_item(self, text: str, checked: bool = False):
        it = QtGui.QStandardItem(text)
        it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
        it.setData(
            QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked,
            QtCore.Qt.ItemDataRole.CheckStateRole,
        )
        self.model().appendRow(it)
        self._update_text()

    def _toggle(self, index: QtCore.QModelIndex):
        it = self.model().itemFromIndex(index)
        it.setCheckState(
            QtCore.Qt.CheckState.Unchecked
            if it.checkState() == QtCore.Qt.CheckState.Checked
            else QtCore.Qt.CheckState.Checked
        )
        self._update_text()

    def checked_items(self) -> list[str]:
        out = []
        for i in range(self.model().rowCount()):
            it = self.model().item(i)
            if it.checkState() == QtCore.Qt.CheckState.Checked:
                out.append(it.text())
        return out

    def set_all_checked(self, state: bool):
        cs = QtCore.Qt.CheckState.Checked if state else QtCore.Qt.CheckState.Unchecked
        for i in range(self.model().rowCount()):
            self.model().item(i).setCheckState(cs)
        self._update_text()

    def _update_text(self):
        n = len(self.checked_items())
        self.setCurrentText(f"{n} selected")
        self.selectionChanged.emit(n)
