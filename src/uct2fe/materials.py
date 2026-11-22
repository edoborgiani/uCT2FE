"""Element material properties and material binning."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from .config import Config


def element_properties(
    points: np.ndarray, elements: np.ndarray, intensity: np.ndarray, mask: np.ndarray, cfg: Config
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HU, density and Young's modulus per tetrahedron, sampled at its centroid.

    `points` are in array-index coordinates of `intensity`/`mask`. Elements whose
    centroid falls in a support block (mask >= 2) get the fixed support properties.
    """
    centroids = points[elements].mean(axis=1)
    idx = np.clip(np.rint(centroids).astype(int), 0, np.array(mask.shape) - 1)
    in_block = mask[idx[:, 0], idx[:, 1], idx[:, 2]] >= 2

    # Same call as the notebook (output dtype follows the volume dtype).
    hu = map_coordinates(intensity, centroids.T, order=1, mode="nearest").astype(float)
    density = cfg.density_a * hu**2 + cfg.density_b * hu
    modulus = cfg.modulus_c * density**cfg.modulus_exp

    hu[in_block] = cfg.support_hu
    density[in_block] = cfg.support_density
    modulus[in_block] = cfg.support_modulus
    return hu, density, modulus


def bin_moduli(modulus: np.ndarray, tolerance: float) -> Tuple[List[float], List[List[int]]]:
    """Greedy grouping of elements with similar modulus (notebook v1.3 algorithm).

    Elements are visited in ascending modulus; each joins the first group whose
    running mean is within `tolerance` (relative), otherwise it starts a new group.
    Returns (group mean values, 1-based element ids per group).

    Because values arrive in ascending order, once a group j is opened every later
    value exceeds the acceptance range of all groups before j, so only the last
    group can ever match. Checking just that one gives the same result as the
    notebook's scan over all groups, in O(n) instead of O(n * groups).
    """
    order = np.argsort(modulus, kind="stable")
    values: List[float] = []
    groups: List[List[int]] = []
    for i in order.tolist():
        E = float(modulus[i])
        if values:
            gv = values[-1]
            close = abs(E - gv) <= tolerance * gv if gv != 0 else E == 0
            if close:
                groups[-1].append(i + 1)
                n = len(groups[-1])
                values[-1] = (gv * (n - 1) + E) / n
                continue
        values.append(E)
        groups.append([i + 1])
    return values, groups
