from __future__ import annotations
from typing import Optional, List, Tuple
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

class SamRectItem(QtWidgets.QGraphicsRectItem):
    def __init__(self, rect: QtCore.QRectF):
        super().__init__(rect)
        self.setZValue(5)
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        pen = QtGui.QPen(QtGui.QColor(255, 0, 0)); pen.setWidth(2); pen.setCosmetic(True)
        self.setPen(pen); self.setBrush(QtGui.QBrush(QtGui.QColor(255, 0, 0, 32)))




class SamDotItem(QtWidgets.QGraphicsEllipseItem):
    def __init__(self, center: QtCore.QPointF, positive: bool, r: int = 3):
        super().__init__(center.x()-r, center.y()-r, 2*r, 2*r)
        self.positive = bool(positive)
        self.setZValue(6)
        self.setFlags(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        col = QtGui.QColor(0, 220, 0) if self.positive else QtGui.QColor(230, 0, 120)
        pen = QtGui.QPen(col); pen.setCosmetic(True)
        self.setPen(pen); self.setBrush(QtGui.QBrush(col))

    # re-run SAM when a dot is dropped after moving
    def mouseReleaseEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        super().mouseReleaseEvent(ev)
        sc = self.scene()
        if sc:
            for v in sc.views():
                if hasattr(v, "samPromptsChanged"):
                    try:
                        v.samPromptsChanged.emit()
                    except Exception:
                        pass
                    break


