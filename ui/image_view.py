from __future__ import annotations
from typing import Optional, List, Tuple
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from .sam_items import SamRectItem, SamDotItem
from annotation.polygon_item import PolyItem

class ImageView(QtWidgets.QGraphicsView):

    # ----- Vertex-edit state -----
    def _init_vertex_edit_state(self):
        self._edit_poly: Optional[PolyItem] = None
        self._edit_enabled: bool = False

    def enterVertexEdit(self, poly: PolyItem):
        if self._edit_poly and self._edit_poly is not poly:
            self._edit_poly.setEditable(False)
        self._edit_poly = poly
        self._edit_enabled = True
        if self._edit_poly:
            self._edit_poly.setEditable(True)

    def exitVertexEdit(self):
        self._edit_enabled = False
        if self._edit_poly:
            self._edit_poly.setEditable(False)
        self._edit_poly = None

    pointAdded = QtCore.pyqtSignal(QtCore.QPointF)
    finishPoly = QtCore.pyqtSignal()
    cursorMoved = QtCore.pyqtSignal(QtCore.QPointF)
    escPressed  = QtCore.pyqtSignal()

    # SAM signals
    samPromptsChanged = QtCore.pyqtSignal()
    samBoxFinished = QtCore.pyqtSignal(QtCore.QRectF)

    MODE_NONE, MODE_ANNOT, MODE_SELECT, MODE_PAN = range(4)
    SAM_NONE, SAM_BOX, SAM_DOT_POS, SAM_DOT_NEG = range(4)

    def __init__(self):
        super().__init__()
        # Optimization: Use OpenGL viewport if available for faster rendering
        # try:
        #     from PyQt6.QtOpenGLWidgets import QOpenGLWidget
        #     self.setViewport(QOpenGLWidget())
        # except ImportError:
        #     pass

        self.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing |
                            QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag)
        self._init_vertex_edit_state()

        self._mode = self.MODE_NONE
        self._annotate = False

        # --- SAM state ---
        self.sam_mode = self.SAM_NONE
        self.sam_pos:   List[SamDotItem]  = []
        self.sam_neg:   List[SamDotItem]  = []
        self._sam_drawing = False
        self._sam_start = QtCore.QPointF()
        self._sam_curr_rect: Optional[SamRectItem] = None

    # --- legacy mode toggles (polygon tool) ---
    def setAnnotate(self, on: bool):
        self._annotate = on
        self._mode = self.MODE_ANNOT if on else self.MODE_NONE
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.CrossCursor if on
                                     else QtCore.Qt.CursorShape.ArrowCursor))
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag)
        self._init_vertex_edit_state()

    def setPanMode(self, on: bool):
        self._mode = self.MODE_PAN if on else self.MODE_NONE
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.OpenHandCursor if on
                                     else QtCore.Qt.CursorShape.ArrowCursor))
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag if on
                         else QtWidgets.QGraphicsView.DragMode.NoDrag)

    def setSelectMode(self, on: bool):
        self._mode = self.MODE_SELECT if on else self.MODE_NONE
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor))
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.RubberBandDrag if on
                         else QtWidgets.QGraphicsView.DragMode.NoDrag)

    # --- SAM mode toggles ---
    def setSamMode(self, mode: int):
        self.sam_mode = mode
        if mode == self.SAM_NONE:
            self.viewport().setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        elif mode == self.SAM_BOX:
            self.viewport().setCursor(QtCore.Qt.CursorShape.CrossCursor)
        else:
            self.viewport().setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    # --- wheel / move ---
    def wheelEvent(self, ev: QtGui.QWheelEvent):
        s = 1.25 if ev.angleDelta().y() > 0 else 0.8
        self.scale(s, s)

    def mouseMoveEvent(self, ev: QtGui.QMouseEvent):
        # If dragging a movable item, let items handle continuous drag
        if self.scene() and any(it.flags() & QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable for it in self.scene().selectedItems()):
            super().mouseMoveEvent(ev)
            return

        if self._annotate:
            self.cursorMoved.emit(self.mapToScene(ev.pos()))
        
        # SAM box rubber-band
        if self.sam_mode == self.SAM_BOX and self._sam_drawing and self._sam_curr_rect is not None:
            pos = self.mapToScene(ev.pos())
            r = QtCore.QRectF(self._sam_start, pos).normalized()
            self._sam_curr_rect.setRect(r)
        
        super().mouseMoveEvent(ev)

    def mousePressEvent(self, ev: QtGui.QMouseEvent):
        # If clicking a movable item (e.g., vertex handle), delegate to scene/items
        item = self.itemAt(ev.pos())
        if item and (item.flags() & QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable):
            super().mousePressEvent(ev)
            return

        # SAM interactions
        if self.sam_mode != self.SAM_NONE and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self._handle_sam_press(ev)
            return

        # Vertex Edit
        if self._edit_enabled and self._edit_poly and ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self._edit_poly.insertVertexAt(self.mapToScene(ev.pos()))
            ev.accept()
            return

        # Polygon Annotate
        if self._annotate and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self.pointAdded.emit(self.mapToScene(ev.pos()))
            ev.accept()
            return

        super().mousePressEvent(ev)

    def _handle_sam_press(self, ev: QtGui.QMouseEvent):
        if self.sam_mode == self.SAM_BOX:
            self._sam_drawing = True
            self._sam_start = self.mapToScene(ev.pos())
            self._sam_curr_rect = SamRectItem(QtCore.QRectF(self._sam_start, self._sam_start))
            self.scene().addItem(self._sam_curr_rect)
        else:
            # dot
            pos = self.mapToScene(ev.pos())
            dot = SamDotItem(pos, positive=(self.sam_mode == self.SAM_DOT_POS))
            self.scene().addItem(dot)
            (self.sam_pos if dot.positive else self.sam_neg).append(dot)
            self.samPromptsChanged.emit()
        ev.accept()

    def mouseReleaseEvent(self, ev: QtGui.QMouseEvent):

        # If releasing after dragging a movable item, delegate to items
        items = self.scene().selectedItems() if self.scene() else []
        if any(it.flags() & QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable for it in items):
            super().mouseReleaseEvent(ev); return

        if self.sam_mode == self.SAM_BOX and self._sam_drawing and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self._sam_drawing = False
            if self._sam_curr_rect is not None:
                r = self._sam_curr_rect.rect().normalized()
                # always remove the drawn box (ephemeral)
                self.scene().removeItem(self._sam_curr_rect)
                self._sam_curr_rect = None
                # if it is large enough, emit one-shot box for immediate prediction
                if r.width() >= 3 and r.height() >= 3:
                    self.samBoxFinished.emit(r)
            ev.accept(); return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev: QtGui.QMouseEvent):
        if self._annotate and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self.finishPoly.emit(); ev.accept(); return
        super().mouseDoubleClickEvent(ev)

    def keyPressEvent(self, ev: QtGui.QKeyEvent):
        if self._edit_enabled and self._edit_poly and ev.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            self._edit_poly.removeSelectedVertex(); ev.accept(); return
        if ev.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            self.finishPoly.emit(); ev.accept(); return
        if ev.key() == QtCore.Qt.Key.Key_Space:
            self.setPanMode(True); ev.accept(); return
        if ev.key() == QtCore.Qt.Key.Key_Escape:
            self.escPressed.emit(); ev.accept(); return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev: QtGui.QKeyEvent):
        if ev.key() == QtCore.Qt.Key.Key_Space:
            self.setPanMode(False); ev.accept(); return
        super().keyReleaseEvent(ev)

    # --- helpers for SAM prompts ---
    def clearSamPrompts(self):
        for it in self.sam_pos + self.sam_neg:
            self.scene().removeItem(it)
        self.sam_pos.clear(); self.sam_neg.clear()
        self.samPromptsChanged.emit()

    def deleteSelectedSamPrompts(self):
        changed = False
        for lst in (self.sam_pos, self.sam_neg):
            for it in list(lst):
                if it.isSelected():
                    self.scene().removeItem(it); lst.remove(it); changed = True
        if changed: self.samPromptsChanged.emit()

    def get_sam_points_and_labels(self) -> Tuple[np.ndarray, np.ndarray]:
        pts, labs = [], []
        for d in self.sam_pos:
            c = d.rect().center(); pts.append([c.x(), c.y()]); labs.append(1)
        for d in self.sam_neg:
            c = d.rect().center(); pts.append([c.x(), c.y()]); labs.append(0)
        if not pts: return np.zeros((0,2), np.float32), np.zeros((0,), np.int32)
        return np.array(pts, np.float32), np.array(labs, np.int32)


