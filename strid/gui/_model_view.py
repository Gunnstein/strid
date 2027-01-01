# -*- coding: utf-8 -*-
"""View of a mesh and a mode shape in 3D, drawn by Qt itself"""
import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QImage, QPainter, QPen, QPolygonF)
from PySide6.QtWidgets import QWidget
from ._figures import ACCENT, INK, TEXT
from ._scene import find_line_width, place_names, project_points

VIEWS = {"Isometric": (-60., 25.), "From the front (xz)": (-90., 0.),
         "From the side (yz)": (0., 0.), "From above (xy)": (-90., 90.)}
OVERLAY = "#257de0"  # Color of the second mode shape
FRAMES = 40  # Of one period of the animation
INTERVAL = 40  # Milliseconds between the frames


class ModelView(QWidget):
    """Draws a Scene, which is turned and zoomed with the mouse

    * Drag with the left button to turn the model.
    * Drag with the right button to move it.
    * Scroll to zoom, double click to see everything.
    * With the keyboard: the arrows turn the model, and move it with Shift.
      Plus and minus zoom, Home shows everything and Space plays.

    Signals
    -------
    played(bool)
        The animation was started or stopped

    Attributes
    ----------
    scene : Scene or None
    phase : float
        Phase angle of the vibration which is shown (radians)
    amplitude : float
        Factor on the displacements
    show_sensors, show_undeformed, show_names : bool
    marked : Optional[str]
        Name of a sensor which is drawn darker, and always with its name
    """
    played = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = None
        self.message = ""
        self.phase, self.amplitude = 0., 1.
        self.show_sensors = self.show_undeformed = True
        self.show_names = True
        self.marked = None  # Name of a sensor to draw in another colour
        self.labels = "Identified", "Reference"  # With two mode shapes
        self.azimuth, self.elevation = VIEWS["Isometric"]
        self.zoom, self.pan = 1., np.zeros(2)
        self._press = None
        self._is_framed = False  # Shows that the keys go to the view
        self._line_width, self._width_key = 1.6, None
        self._timer = QTimer(self, interval=INTERVAL)
        self._timer.timeout.connect(self._advance)
        self.setMinimumSize(200, 200)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "Drag with the left button to turn the model, and with the "
            "right button to move it. Scroll to zoom, double click to see "
            "everything.\nWith the keyboard: the arrows turn the model, and "
            "move it with Shift. Plus and minus zoom, Home shows everything "
            "and Space plays.")

    # Content

    def set_scene(self, scene, message=""):
        """Show a scene, or a message if it is None"""
        self.scene, self.message = scene, message
        if scene is None or scene.deformation is None:
            self.pause()
        self.update()

    def set_view(self, name):
        self.azimuth, self.elevation = VIEWS[name]
        self.zoom, self.pan = 1., np.zeros(2)
        self.update()

    def set_amplitude(self, amplitude):
        self.amplitude = float(amplitude)
        self.update()

    # Animation

    @property
    def is_playing(self):
        return self._timer.isActive()

    def play(self):
        if self.scene is not None and self.scene.deformation is not None \
                and not self.is_playing:
            self._timer.start()
            self.played.emit(True)

    def pause(self):
        if self.is_playing:
            self._timer.stop()
            self.played.emit(False)

    def _advance(self):
        self.phase = (self.phase + 2*np.pi/FRAMES) % (2*np.pi)
        if self.isVisible():
            self.update()

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)

    def render_frames(self, count=FRAMES):
        """Pictures of one period of the vibration, as QImage"""
        phase, frames = self.phase, []
        for i in range(count):
            self.phase = 2*np.pi*i/count
            frames.append(self._grab().toImage())
        self.phase = phase
        self.update()
        return frames

    def save_animation(self, path, count=FRAMES):
        """Save one period of the vibration as a GIF which repeats"""
        from PIL import Image
        images = []
        for frame in self.render_frames(count):
            frame = frame.convertToFormat(QImage.Format.Format_RGBA8888)
            image = Image.frombuffer(
                "RGBA", (frame.width(), frame.height()),
                bytes(frame.constBits()), "raw", "RGBA",
                frame.bytesPerLine(), 1)
            images.append(image.convert("RGB").convert(
                "P", palette=Image.Palette.ADAPTIVE))
        images[0].save(path, save_all=True, append_images=images[1:],
                       duration=INTERVAL, loop=0)

    def save_picture(self, path):
        if not self._grab().save(path):
            raise OSError("{0} can not be written".format(path))

    def _grab(self):
        """Picture of the view, without the frame of the keyboard"""
        framed, self._is_framed = self._is_framed, False
        try:
            return self.grab()
        finally:
            self._is_framed = framed

    def focusInEvent(self, event):
        # Only when the keyboard brought the focus, not after a click
        self._is_framed = event.reason() in (
            Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason)
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._is_framed = False
        self.update()
        super().focusOutEvent(event)

    def _draw_frame(self, painter):
        if self._is_framed:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(ACCENT), 2))
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))

    # Drawing

    def _to_screen(self, points):
        """Positions in the widget, and the depth, of points in 3D"""
        scene = self.scene
        xy, depth = project_points(points - scene.center, self.azimuth,
                                   self.elevation)
        scale = self.zoom*.82*min(self.width(), self.height())/scene.size
        middle = np.array([self.width()/2, self.height()/2]) + self.pan
        return middle + scale*xy*[1., -1.], depth

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("white"))
        scene = self.scene
        if scene is None or len(scene.points) == 0:
            painter.setPen(QColor("#777777"))
            painter.drawText(self.rect().adjusted(20, 20, -20, -20),
                             Qt.AlignmentFlag.AlignCenter
                             | Qt.TextFlag.TextWordWrap, self.message)
            self._draw_frame(painter)
            painter.end()
            return
        deformed = scene.deformation is not None
        base, _ = self._to_screen(scene.points)
        width = self._find_line_width(base)
        moved, depth = self._to_screen(
            scene.find_points(self.phase, self.amplitude))
        if deformed and self.show_undeformed:
            self._draw_lines(painter, base, QPen(
                QColor("#c4c4c4"), min(width, 1.)))
            if len(scene.lines) == 0:
                # Only points: where they were, and how they have moved
                painter.setPen(QPen(QColor("#c4c4c4"), 1.))
                for (x, y), (u, v) in zip(base, moved):
                    painter.drawEllipse(QPointF(x, y), 3.5, 3.5)
                painter.setPen(QPen(QColor(INK), 1.6))
                for (x, y), (u, v) in zip(base, moved):
                    painter.drawLine(QPointF(x, y), QPointF(u, v))
        fill = QColor(ACCENT)
        fill.setAlpha(34)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        for face in sorted(scene.faces,
                           key=lambda face: depth[list(face)].mean()):
            painter.drawPolygon(QPolygonF(
                [QPointF(*moved[i]) for i in face]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if scene.overlay is not None:
            other, _ = self._to_screen(
                scene.find_points(self.phase, self.amplitude, True))
            pen = QPen(QColor(OVERLAY), width)
            self._draw_lines(painter, other, pen)
            if len(scene.lines) == 0:
                for (x, y), (u, v) in zip(base, other):
                    painter.drawLine(QPointF(x, y), QPointF(u, v))
            if len(scene.lines) == 0 or len(scene.points) <= 400:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(OVERLAY))
                for x, y in other:
                    painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            self._draw_legend(painter)
        self._draw_lines(painter, moved, QPen(QColor(INK), width))
        if len(scene.lines) == 0 or len(scene.points) <= 400:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(INK))
            radius = 2.2 if len(scene.lines) else 3.5
            for x, y in moved:
                painter.drawEllipse(QPointF(x, y), radius, radius)
        if self.show_sensors:
            self._draw_sensors(
                painter, base if self.is_playing else moved, moved)
        self._draw_axes(painter)
        self._draw_frame(painter)
        painter.end()

    def _draw_legend(self, painter):
        painter.setFont(self.font())
        for row, (color, text) in enumerate((
                (INK, self.labels[0]), (OVERLAY, self.labels[1]))):
            y = 18. + 18*row
            painter.setPen(QPen(QColor(color), 2.))
            painter.drawLine(QPointF(12., y), QPointF(36., y))
            painter.setPen(QColor(TEXT))
            painter.drawText(QPointF(42., y + 4), text)

    def _find_line_width(self, xy):
        """Thinner lines when they are close, to see through a dense model"""
        key = (self.scene, self.azimuth, self.elevation, self.zoom,
               self.width(), self.height())
        if key != self._width_key:
            self._width_key = key
            self._line_width = find_line_width(xy, self.scene.lines)
        return self._line_width

    def _draw_lines(self, painter, xy, pen):
        lines = self.scene.lines
        if len(lines) == 0:
            return
        painter.setPen(pen)
        painter.drawLines([QLineF(*ends) for ends in np.hstack(
            [xy[lines[:, 0]], xy[lines[:, 1]]]).tolist()])

    def _draw_sensors(self, painter, base, xy):
        """Arrows at the points, and names with places found from the base"""
        scene = self.scene
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 6.))
        painter.setFont(font)
        length = 26.
        # The marked sensor is drawn last, above the others
        sensors = sorted(scene.sensors, key=lambda x: x[2] == self.marked)
        tips = np.zeros((len(sensors), 2))
        for row, (index, direction, name) in enumerate(sensors):
            is_marked = name == self.marked
            color = QColor(INK if is_marked else ACCENT)
            tip, _ = project_points(direction[None], self.azimuth,
                                    self.elevation)
            tip = tip[0]*[1., -1.]
            norm = np.linalg.norm(direction)
            # Shorter when the sensor points towards the viewer
            tip = tips[row] = tip/(norm or 1.)*length
            start = xy[index]
            end = start + tip
            painter.setPen(QPen(color, 3.2 if is_marked else 2.))
            painter.drawLine(QPointF(*start), QPointF(*end))
            size = np.linalg.norm(tip)
            if size > 4:
                along = tip/size
                across = np.array([-along[1], along[0]])
                painter.setBrush(color)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(QPolygonF([
                    QPointF(*end), QPointF(*(end - 7*along + 3.5*across)),
                    QPointF(*(end - 7*along - 3.5*across))]))
        self._draw_names(painter, [
            (x[2], base[x[0]] + tip, xy[x[0]] - base[x[0]])
            for x, tip in zip(sensors, tips)
            if self.show_names or x[2] == self.marked])

    def _draw_names(self, painter, names):
        """Names of the sensors: text, point to find a place by, and motion

        Those without room are left out. In an animation, the places are
        those of the undeformed shape, otherwise the names jump.
        """
        metrics = painter.fontMetrics()
        boxes = [metrics.tightBoundingRect(text) for text, _, _ in names]
        first = [i for i, x in enumerate(names) if x[0] == self.marked]
        places = place_names(
            [x[1] for x in names],
            [(box.width() + 2, box.height() + 2) for box in boxes],
            self.width(), first[0] if first else None)
        for (text, _, motion), box, place in zip(names, boxes, places):
            if place is None:
                continue
            position = QPointF(*(motion + place))
            if len(self.scene.lines):  # To read the name on the lines
                painter.fillRect(QRectF(box).translated(position).adjusted(
                    -2, -2, 2, 2), QColor(255, 255, 255, 200))
            painter.setPen(QColor(INK if text == self.marked else ACCENT))
            painter.drawText(position, text)

    def _draw_axes(self, painter):
        """The directions of x, y and z, in the lower left corner"""
        origin = np.array([34., self.height() - 34.])
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1., 6.))
        painter.setFont(font)
        xy, _ = project_points(np.eye(3), self.azimuth, self.elevation)
        for name, direction in zip("xyz", xy):
            end = origin + 22*direction*[1., -1.]
            painter.setPen(QPen(QColor(TEXT), 1.2))
            painter.drawLine(QPointF(*origin), QPointF(*end))
            painter.drawText(QPointF(*(end + 5*direction*[1., -1.]
                                       + [-3., 4.])), name)

    # Mouse

    def mousePressEvent(self, event):
        position = event.position()
        self._press = (event.button(), position.x(), position.y(),
                       self.azimuth, self.elevation, self.pan.copy())

    def mouseMoveEvent(self, event):
        if self._press is None:
            return
        button, x, y, azimuth, elevation, pan = self._press
        dx, dy = event.position().x() - x, event.position().y() - y
        if button == Qt.MouseButton.LeftButton:
            self.azimuth = azimuth - .5*dx
            self.elevation = float(np.clip(elevation + .5*dy, -90., 90.))
        else:
            self.pan = pan + [dx, dy]
        self.update()

    def mouseReleaseEvent(self, event):
        self._press = None

    def mouseDoubleClickEvent(self, event):
        self.zoom, self.pan = 1., np.zeros(2)
        self.update()

    def keyPressEvent(self, event):
        """Turn, move and zoom as the mouse does, see the class"""
        keys = Qt.Key
        steps = {keys.Key_Left: (-1, 0), keys.Key_Right: (1, 0),
                 keys.Key_Up: (0, -1), keys.Key_Down: (0, 1)}
        key = event.key()
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if key in steps and shift:
            self.pan = self.pan + 20.*np.array(steps[key])
        elif key in steps:  # As a drag of ten points
            self.azimuth -= 5.*steps[key][0]
            self.elevation = float(np.clip(
                self.elevation + 5.*steps[key][1], -90., 90.))
        elif key in (keys.Key_Plus, keys.Key_Equal, keys.Key_Minus):
            factor = 1/1.2 if key == keys.Key_Minus else 1.2
            self.pan, self.zoom = self.pan*factor, self.zoom*factor
        elif key == keys.Key_Home:
            self.zoom, self.pan = 1., np.zeros(2)
        elif key == keys.Key_Space and self.scene is not None and (
                self.scene.deformation is not None):
            self.pause() if self.is_playing else self.play()
        else:
            return super().keyPressEvent(event)
        self.update()

    def wheelEvent(self, event):
        steps = event.angleDelta().y()/120.
        factor = 1.2**steps
        # Zoom at the mouse
        position = np.array([event.position().x(), event.position().y()])
        middle = np.array([self.width()/2, self.height()/2])
        self.pan = (self.pan + middle - position)*factor + position - middle
        self.zoom *= factor
        self.update()
