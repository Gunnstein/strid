# -*- coding: utf-8 -*-
"""Geometry of the mode shapes in 3D, without Qt"""
import numpy as np

__all__ = ["Scene", "project_points"]


def project_points(points, azimuth, elevation):
    """Project points in 3D to the screen, where the z-axis is up

    Arguments
    ---------
    points : 2darray
        Coordinates (n x 3)
    azimuth, elevation : float
        Direction to the viewer in degrees: the angle around the z-axis
        from the x-axis, and the angle above the xy-plane.

    Returns
    -------
    xy : 2darray
        Position on the screen (n x 2), to the right and up
    depth : 1darray
        Distance towards the viewer
    """
    a, e = np.radians(azimuth), np.radians(elevation)
    points = np.asarray(points, dtype=float)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    forward = x*np.cos(a) + y*np.sin(a)
    xy = np.column_stack([-x*np.sin(a) + y*np.cos(a),
                          -forward*np.sin(e) + z*np.cos(e)])
    return xy, forward*np.cos(e) + z*np.sin(e)


class Scene(object):
    """What is drawn in 3D: a mesh, its sensors and a mode shape

    Arguments
    ---------
    points : 2darray
        Coordinates of the nodes (n x 3)
    lines : list[tuple[int, int]]
        Node numbers of the ends of each line
    faces : list[tuple[int]]
        Node numbers of the corners of each triangle or quadrilateral
    sensors : list[tuple]
        Node number, direction (x, y, z) and name of each sensor

    Attributes
    ----------
    deformation, overlay : 2darray or None
        Complex displacement of the nodes (n x 3), see `set_shape`
    """
    def __init__(self, points, lines=(), faces=(), sensors=()):
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.lines = np.asarray(lines, dtype=int).reshape(-1, 2)
        self.faces = [tuple(int(i) for i in face) for face in faces]
        self.sensors = [(int(i), np.asarray(d, dtype=float), str(name))
                        for i, d, name in sensors]
        self.deformation = self.overlay = None
        self._model = None

    @classmethod
    def from_model(cls, model, channels=None):
        """Scene of a strid.spatial.SpatialModel

        Arguments
        ---------
        model : strid.spatial.SpatialModel
        channels : Optional[list[str]]
            Name of each sensor
        """
        nodes = model.mesh.nodes
        number = {node: i for i, node in enumerate(nodes)}
        lines, faces = set(), []
        for element in model.mesh.elements:
            indices = [number[node] for node in element.nodes]
            if len(indices) == 2:
                lines.add(tuple(sorted(indices)))
            elif len(indices) > 2:
                faces.append(indices)
                for i, j in zip(indices, indices[1:] + indices[:1]):
                    lines.add(tuple(sorted((i, j))))
        node_of_dof = {dof: i for i, node in enumerate(nodes)
                       for dof in node.dofs}
        if channels is None:
            channels = ["{0}".format(i+1) for i in range(len(model.sensors))]
        sensors = [(node_of_dof[dof], dof.vector, name)
                   for dof, name in zip(model.sensors, channels)]
        scene = cls([node.coordinate for node in nodes], sorted(lines),
                    faces, sensors)
        scene._model = model
        return scene

    @classmethod
    def from_channels(cls, channels):
        """Scene with only the sensors, from their positions and directions

        Used when there is no spatial model. The channels without a
        position are left out.

        Arguments
        ---------
        channels : list[Channel]
            The channels of the mode shapes, in order

        Returns
        -------
        Scene or None
            None if no channel has a position
        """
        points, sensors, indices, found = [], [], [], {}
        for index, channel in enumerate(channels):
            if channel is None or channel.position is None:
                continue
            direction = channel.direction or (0., 0., 1.)
            # The channels at the same place move the same point
            key = tuple(round(float(x), 9) for x in channel.position)
            if key not in found:
                found[key] = len(points)
                points.append(channel.position)
            sensors.append((found[key], direction, channel.name))
            indices.append(index)
        if not points:
            return None
        scene = cls(points, sensors=sensors)
        scene._indices = indices
        return scene

    @property
    def size(self):
        """Length of the diagonal of the box around the nodes"""
        if len(self.points) == 0:
            return 1.
        size = np.linalg.norm(self.points.max(axis=0)
                              - self.points.min(axis=0))
        return float(size) if size > 0 else 1.

    @property
    def center(self):
        if len(self.points) == 0:
            return np.zeros(3)
        return (self.points.max(axis=0) + self.points.min(axis=0))/2

    def _find_deformation(self, shape):
        shape = np.asarray(shape)
        if self._model is not None:
            return np.asarray(self._model.U(shape.astype(complex)))
        deformation = np.zeros((len(self.points), 3), dtype=complex)
        for (index, direction, _), i in zip(self.sensors, self._indices):
            norm = np.linalg.norm(direction)
            deformation[index] += shape[i]*direction/(norm or 1.)
        return deformation

    def set_shape(self, shape=None, overlay=None):
        """Deform the scene by a mode shape

        Arguments
        ---------
        shape : Optional[1darray]
            Mode shape at the sensors of the spatial model, or for a scene
            from `from_channels` at all the channels. None for no
            deformation.
        overlay : Optional[1darray]
            Another mode shape to show together with it, in the same scale
        """
        self.deformation = self.overlay = None
        if shape is None:
            return
        deformation = self._find_deformation(shape)
        largest = np.abs(deformation).max() if deformation.size else 0.
        # The largest displacement is a tenth of the size of the model
        factor = .1*self.size/largest if largest > 0 else 1.
        self.deformation = deformation*factor
        if overlay is not None:
            self.overlay = self._find_deformation(overlay)*factor

    def find_points(self, phase=0., amplitude=1., overlay=False):
        """Coordinates of the nodes at a phase of the vibration

        Arguments
        ---------
        phase : float
            Phase angle in radians, the mode shape is multiplied by
            exp(i*phase).
        amplitude : float
            Factor on the displacements, where the largest displacement is
            a tenth of the size of the model for 1.
        overlay : bool
            Use the other mode shape, see `set_shape`
        """
        deformation = self.overlay if overlay else self.deformation
        if deformation is None:
            return self.points
        return self.points + amplitude*(deformation*np.exp(1j*phase)).real


def place_names(points, sizes, width, first=None):
    """Find places for names beside points, such that all can be read

    Arguments
    ---------
    points : 2darray
        Position of each point in pixels, with y downwards
    sizes : 2darray
        Width and height of each name in pixels
    width : float
        Width of the picture
    first : Optional[int]
        Index of a point which always gets its name

    Returns
    -------
    list
        Position of the lower left corner of each name, or None for those
        without a free place. They can be read when the view is closer.
    """
    out, taken = [None]*len(points), np.zeros((0, 4))
    for i in sorted(range(len(points)), key=lambda i: i != first):
        (x, y), (w, h) = points[i], sizes[i]
        places = [(x + 4, y - 3), (x + 4, y + h + 3),
                  (x - w - 4, y - 3), (x - w - 4, y + h + 3)]
        for left, bottom in places:
            box = np.array([left, bottom - h, left + w, bottom])
            is_free = not ((box[:2] < taken[:, 2:]) & (
                box[2:] > taken[:, :2])).all(axis=1).any()
            if is_free and left >= 0 and left + w <= width:
                out[i] = left, bottom
                taken = np.vstack([taken, box])
                break
        else:
            if i == first:
                out[i] = places[0]
                taken = np.vstack([taken, [
                    x + 4, y - 3 - h, x + 4 + w, y - 3]])
    return out


def find_line_width(xy, lines, widest=1.6, thinnest=.2, share=.5, cell=12.):
    """Width of the lines (pixels) which leaves room between them

    Arguments
    ---------
    xy : 2darray
        Positions of the points on the screen
    lines : 2darray
        Numbers of the points at the ends of each line
    widest, thinnest : float
        Limits of the width
    share : float
        Largest share of the area of the model which the lines cover
    cell : float
        The area is found by the squares of this size which have a line
    """
    if len(lines) == 0:
        return widest
    start, stop = xy[lines[:, 0]], xy[lines[:, 1]]
    lengths = np.linalg.norm(stop - start, axis=1)
    # Points along the lines, a limited number when it is zoomed far in
    counts = np.clip(lengths/cell, 1, 100).astype(int) + 1
    first = np.cumsum(counts) - counts
    index = np.repeat(np.arange(len(lines)), counts)
    t = (np.arange(counts.sum()) - first[index])/(counts[index] - 1)
    points = start[index] + t[:, None]*(stop - start)[index]
    area = cell**2*len(np.unique(np.floor(points/cell), axis=0))
    width = share*area/max(lengths.sum(), 1e-9)
    return float(np.clip(width, thinnest, widest))
