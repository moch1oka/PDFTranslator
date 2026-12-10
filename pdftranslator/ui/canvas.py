"""Page canvas (BT ``ui/canvas.py`` reduced to what a PDF page needs).

Scene units are PDF points; the page raster (original or translated preview) is drawn at
``raster_dpi`` and scaled by 72/dpi, so block rectangles map 1:1 to ``PdfTextBlock.xyxy``.
Border colours: pink = PDF text (``pdf_text``), blue = text in an image (``image`` /
``pdf_hidden``), yellow = caution (fit reverted, missing glyph, untranslated...), grey = kept
as in the original (``keep_original``).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QBrush, QColor, QCursor, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QGraphicsItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
                            QGraphicsView, QStyleOptionGraphicsItem)

from pdftranslator.utils.textblock import PdfTextBlock

COLOR_PDF_TEXT = QColor(255, 85, 170)
COLOR_IMAGE = QColor(30, 147, 229)
COLOR_CAUTION = QColor(255, 196, 0)
COLOR_KEPT = QColor(140, 140, 140)  # kept as in the original (already target language, names...)
HANDLE = 7.0  # px in view coordinates


class BlockItem(QGraphicsRectItem):
    """One text block. Geometry lives in item-local rect (0,0,w,h) + pos (x0,y0)."""

    def __init__(self, blk: PdfTextBlock, index: int, canvas: 'Canvas'):
        super().__init__()
        self.blk = blk
        self.index = index
        self.canvas = canvas
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self._resizing = False
        self._press_xyxy: Optional[List[float]] = None
        self.sync_from_block()

    def sync_from_block(self) -> None:
        x0, y0, x1, y1 = self.blk.xyxy
        self.setPos(x0, y0)
        self.setRect(0, 0, max(1.0, x1 - x0), max(1.0, y1 - y0))
        self.setToolTip(self._tooltip())
        self.update()

    def _tooltip(self) -> str:
        b = self.blk
        tip = f'#{self.index + 1} {b.source} · {b.det_model} · {b.fit_state}'
        if b.caution:
            tip += '\n⚠ ' + str(b.caution.get('message', b.caution.get('code', '')))
        if b.keeps_original:
            tip += '\nGiữ nguyên bản gốc'
        return tip

    def xyxy(self) -> List[float]:
        r = self.rect()
        p = self.pos()
        return [round(p.x(), 3), round(p.y(), 3), round(p.x() + r.width(), 3), round(p.y() + r.height(), 3)]

    def color(self) -> QColor:
        if self.blk.caution:
            return COLOR_CAUTION
        if self.blk.keeps_original:
            return COLOR_KEPT
        return COLOR_PDF_TEXT if self.blk.source == 'pdf_text' else COLOR_IMAGE

    def _handle_size(self) -> float:
        s = self.canvas.view_scale()
        return HANDLE / max(s, 1e-6)

    def _in_handle(self, pos: QPointF) -> bool:
        r = self.rect()
        h = self._handle_size()
        return pos.x() >= r.right() - h and pos.y() >= r.bottom() - h

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        c = self.color()
        sel = self.isSelected()
        pen = QPen(c, (2.6 if sel or self.blk.caution else 1.4) / max(self.canvas.view_scale(), 1e-6))
        pen.setCosmetic(False)
        if self.blk.locked:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        fill = QColor(c)
        fill.setAlpha(40 if sel else 14)
        painter.setBrush(QBrush(fill))
        painter.drawRect(self.rect())
        if sel and not self.blk.locked:
            h = self._handle_size()
            r = self.rect()
            painter.setBrush(QBrush(c))
            painter.drawRect(QRectF(r.right() - h, r.bottom() - h, h, h))
        # index label
        painter.setPen(QPen(c))
        f = painter.font()
        f.setPointSizeF(max(1.0, 9 / max(self.canvas.view_scale(), 1e-6)))
        painter.setFont(f)
        painter.drawText(QPointF(1, -2 / max(self.canvas.view_scale(), 1e-6)), str(self.index + 1))

    def hoverMoveEvent(self, e) -> None:
        if self.isSelected() and not self.blk.locked and self._in_handle(e.pos()):
            self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.SizeAllCursor if not self.blk.locked else Qt.CursorShape.ArrowCursor))
        super().hoverMoveEvent(e)

    def mousePressEvent(self, e) -> None:
        self._press_xyxy = self.xyxy()
        if e.button() == Qt.MouseButton.LeftButton and self.isSelected() and not self.blk.locked and self._in_handle(e.pos()):
            self._resizing = True
            e.accept()
            return
        if self.blk.locked:
            self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, False)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._resizing:
            p = e.pos()
            self.prepareGeometryChange()
            self.setRect(0, 0, max(4.0, p.x()), max(4.0, p.y()))
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        self._resizing = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        super().mouseReleaseEvent(e)
        new = self.xyxy()
        if self._press_xyxy is not None and any(abs(a - b) > 0.05 for a, b in zip(new, self._press_xyxy)):
            self.canvas.block_geometry_edited.emit(self.blk.id, new)
        self._press_xyxy = None


class Canvas(QGraphicsScene):
    block_selected = Signal(str)            # '' = none
    block_geometry_edited = Signal(str, list)
    new_block_drawn = Signal(list)          # xyxy in pt
    delete_requested = Signal(list)         # block ids
    zoom_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view = PageView(self)
        self.page_item = QGraphicsPixmapItem()
        self.page_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.page_item.setZValue(-10)
        self.addItem(self.page_item)
        self.items_by_id: Dict[str, BlockItem] = {}
        self.page_size = (595.0, 842.0)
        self.show_blocks = True
        self.draw_mode = False
        self._draw_start: Optional[QPointF] = None
        self._draw_item: Optional[QGraphicsRectItem] = None
        self.selectionChanged.connect(self._on_selection_changed)
        from .preview_layers import PageLayers
        self.layers = PageLayers(self)

    # ---- content ---------------------------------------------------------------
    def view_scale(self) -> float:
        return self.view.zoom()

    def set_page(self, pixmap: QPixmap, dpi: float, size_pt, rotation: int = 0) -> None:
        """``pixmap`` and ``size_pt`` are the unrotated page; the view applies /Rotate so the
        page looks as in a PDF reader while box coordinates stay in project space."""
        self.page_item.setPixmap(pixmap)
        self.page_item.setScale(72.0 / dpi)
        self.page_size = (float(size_pt[0]), float(size_pt[1]))
        self.setSceneRect(QRectF(-20, -20, self.page_size[0] + 40, self.page_size[1] + 40))
        if rotation % 360 != self.view.rotation:
            self.view.rotation = rotation % 360
            self.view.set_zoom(self.view.zoom())

    def set_blocks(self, blocks: List[PdfTextBlock], keep_selection: bool = True) -> None:
        sel = self.selected_ids() if keep_selection else []
        self.blockSignals(True)
        for it in self.items_by_id.values():
            self.removeItem(it)
        self.items_by_id = {}
        for i, b in enumerate(blocks):
            it = BlockItem(b, i, self)
            it.setVisible(self.show_blocks)
            self.addItem(it)
            self.items_by_id[b.id] = it
            if b.id in sel:
                it.setSelected(True)
        self.blockSignals(False)
        self._on_selection_changed()

    def refresh_block(self, bid: str) -> None:
        it = self.items_by_id.get(bid)
        if it is not None:
            it.sync_from_block()

    def set_show_blocks(self, show: bool) -> None:
        self.show_blocks = show
        for it in self.items_by_id.values():
            it.setVisible(show)

    def selected_ids(self) -> List[str]:
        return [it.blk.id for it in self.selectedItems() if isinstance(it, BlockItem)]

    def select_block(self, bid: str) -> None:
        self.clearSelection()
        it = self.items_by_id.get(bid)
        if it is not None:
            it.setSelected(True)
            self.view.ensureVisible(it)

    def _on_selection_changed(self) -> None:
        ids = self.selected_ids()
        self.block_selected.emit(ids[0] if len(ids) == 1 else '')

    # ---- drawing new boxes (text-block mode) -----------------------------------------
    def mousePressEvent(self, e) -> None:
        if self.draw_mode and e.button() == Qt.MouseButton.LeftButton and not isinstance(self.itemAt(e.scenePos(), self.view.transform()), BlockItem):
            self._draw_start = e.scenePos()
            self._draw_item = QGraphicsRectItem()
            self._draw_item.setPen(QPen(COLOR_IMAGE, 1.5 / max(self.view_scale(), 1e-6), Qt.PenStyle.DashLine))
            self.addItem(self._draw_item)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._draw_item is not None:
            self._draw_item.setRect(QRectF(self._draw_start, e.scenePos()).normalized())
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if self._draw_item is not None:
            r = self._draw_item.rect()
            self.removeItem(self._draw_item)
            self._draw_item = None
            if r.width() > 3 and r.height() > 3:
                w, h = self.page_size
                xyxy = [max(0.0, r.left()), max(0.0, r.top()), min(w, r.right()), min(h, r.bottom())]
                if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                    self.new_block_drawn.emit([round(v, 3) for v in xyxy])
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Delete and self.selected_ids():
            self.delete_requested.emit(self.selected_ids())
            e.accept()
            return
        super().keyPressEvent(e)


class PageView(QGraphicsView):
    def __init__(self, scene: Canvas):
        super().__init__(scene)
        self.canvas = scene
        self.setObjectName('PageCanvasView')
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(128, 128, 128, 40)))
        self.setAcceptDrops(False)
        self.rotation = 0
        self._zoom = 1.0

    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, s: float) -> None:
        s = max(0.1, min(12.0, s))
        self._zoom = s
        self.resetTransform()
        self.scale(s, s)
        if self.rotation:
            self.rotate(self.rotation)  # Qt and PDF both turn clockwise with y pointing down
        self.canvas.zoom_changed.emit(s)

    def zoom_by(self, f: float) -> None:
        self.set_zoom(self._zoom * f)

    def _shown_size(self):
        w, h = self.canvas.page_size
        return (h, w) if self.rotation in (90, 270) else (w, h)

    def fit_width(self) -> None:
        w = self._shown_size()[0] + 40
        self.set_zoom(max(0.1, (self.viewport().width() - 8) / w))

    def fit_page(self) -> None:
        w, h = self._shown_size()
        self.set_zoom(max(0.1, min((self.viewport().width() - 8) / (w + 40), (self.viewport().height() - 8) / (h + 40))))

    def wheelEvent(self, e) -> None:
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_by(1.15 if e.angleDelta().y() > 0 else 1 / 1.15)
            e.accept()
            return
        super().wheelEvent(e)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.MiddleButton:  # pan like BT's hand tool
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            fake = type(e)(e.type(), e.position(), e.globalPosition(), Qt.MouseButton.LeftButton,
                           Qt.MouseButton.LeftButton, e.modifiers())
            super().mousePressEvent(fake)
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        super().mouseReleaseEvent(e)
        if self.dragMode() == QGraphicsView.DragMode.ScrollHandDrag:
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
