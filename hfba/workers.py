from __future__ import annotations
from typing import Optional, Callable, Any
from PyQt6 import QtCore

class PredictWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal(object)  # result mask or error str
    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self._fn = fn
    def run(self):
        try:
            res = self._fn()
            self.finished.emit(res)
        except Exception as e:
            self.finished.emit(e)

class TrainWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal(object)  # model_path or error
    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self._fn = fn
    def run(self):
        try:
            res = self._fn()
            self.finished.emit(res)
        except Exception as e:
            self.finished.emit(e)
