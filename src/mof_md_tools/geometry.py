"""Periodic geometry. Coordinates and row-vector cell axes use the same length unit."""
from dataclasses import dataclass
from itertools import product

import numpy as np


class PeriodicCell:
    """Orthorhombic or hexagonal cell in any rigid Cartesian orientation."""

    def __init__(self, vectors):
        box = np.array(vectors, dtype=float, copy=True)
        if box.shape != (3, 3) or not np.isfinite(box).all():
            raise ValueError("Expected three finite cell vectors as rows")
        lengths = np.linalg.norm(box, axis=1)
        if np.any(lengths == 0):
            raise ValueError("Cell vectors must have positive length")
        axes = box / lengths[:, None]
        gram = axes @ axes.T
        orthogonal = np.allclose(gram, np.eye(3), atol=1e-9, rtol=0)
        hexagonal = (np.isclose(lengths[0], lengths[1], rtol=1e-9, atol=0)
                     and np.isclose(abs(gram[0, 1]), 0.5, atol=1e-9, rtol=0)
                     and np.allclose(gram[2, :2], 0, atol=1e-9, rtol=0))
        if not (orthogonal or hexagonal):
            raise ValueError("Expected orthorhombic axes or equal hexagonal basal axes at 60/120 degrees with perpendicular c")
        box.setflags(write=False)
        self.vectors = box
        self._inverse = np.linalg.inv(box)
        self._basal_images = ([] if orthogonal else
                             [i*box[0] + j*box[1] for i, j in product((-1, 0, 1), repeat=2) if i or j])

    def minimum_image(self, displacement):
        """Return a shortest periodic displacement for each input Cartesian vector."""
        delta = np.asarray(displacement, dtype=float)
        if delta.ndim == 0 or delta.shape[-1] != 3 or not np.isfinite(delta).all():
            raise ValueError("Displacements must have shape (..., 3) and contain finite values")
        fractional = delta @ self._inverse
        central = (fractional - np.rint(fractional)) @ self.vectors
        best = central
        if self._basal_images:
            best_sq = np.sum(best*best, axis=-1)
            for shift in self._basal_images:
                candidate = central + shift
                length_sq = np.sum(candidate*candidate, axis=-1)
                closer = length_sq < best_sq
                best = np.where(closer[..., None], candidate, best)
                best_sq = np.where(closer, length_sq, best_sq)
        return best


@dataclass(frozen=True)
class RingGeometry:
    centroid_distance: float
    normal_angle_deg: float
    height_above_second_plane: float
    lateral_slip: float


def ring_geometry(first, second, cell):
    """Compare two compact rings using least-squares planes and periodic centroids."""
    def plane(points):
        coords = np.asarray(points, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < 3:
            raise ValueError("A ring requires at least three Cartesian points")
        whole = coords[0] + cell.minimum_image(coords - coords[0])
        center = whole.mean(axis=0)
        _, singular, axes = np.linalg.svd(whole-center, full_matrices=False)
        if singular[1] <= singular[0]*1e-10:
            raise ValueError("Coincident or collinear points do not define a ring plane")
        return center, axes[-1]

    center_a, normal_a = plane(first)
    center_b, normal_b = plane(second)
    delta = cell.minimum_image(center_a-center_b)
    projection = float(delta @ normal_b)
    angle = np.degrees(np.arccos(np.clip(abs(normal_a @ normal_b), 0, 1)))
    return RingGeometry(float(np.linalg.norm(delta)), float(angle), abs(projection),
                        float(np.linalg.norm(delta-projection*normal_b)))
