"""Surface handling and VTK export without VTK/pyvista (~300 MB less in the executable)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def surface_arrays(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """Points (float32) and triangles of a MeshLib mesh, exactly as VTK's STL reader
    returns them after a binary-STL round trip: coincident points merged, points
    numbered by first appearance in the triangle list, degenerate triangles dropped.
    Keeping this order makes the TetGen input match the original pipeline."""
    import meshlib.mrmeshnumpy as mrn

    verts = np.asarray(mrn.getNumpyVerts(mesh), dtype=np.float32)
    faces = np.asarray(mrn.getNumpyFaces(mesh.topology), dtype=np.int64)
    corners = verts[faces.ravel()]
    _, first, inverse = np.unique(corners, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    points = corners[first[order]]
    tris = rank[inverse.ravel()].reshape(-1, 3)
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return points, tris[ok]


def smooth_laplacian(points: np.ndarray, tris: np.ndarray, n_iter: int, relaxation: float = 0.01) -> np.ndarray:
    """Laplacian smoothing with the parameters of vtkSmoothPolyData as called by
    pyvista's `smooth()` (relaxation 0.01, no feature-edge handling).

    Each vertex moves by `relaxation × (mean of edge neighbours − itself)`. All
    vertices are updated together (Jacobi), where VTK updates them one after another;
    after 100 iterations the two differ by about 1e-3 voxel.
    """
    import scipy.sparse as sp

    pts = np.asarray(points, dtype=np.float64)
    if n_iter <= 0 or len(tris) == 0:
        return pts
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    edges = np.unique(edges, axis=0)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    n = len(pts)
    deg = np.bincount(i, minlength=n).astype(float)
    W = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    inv_deg = np.divide(1.0, deg, out=np.zeros(n), where=deg > 0)[:, None]
    has_nb = (deg > 0)[:, None]
    for _ in range(int(n_iter)):
        pts = np.where(has_nb, pts + relaxation * ((W @ pts) * inv_deg - pts), pts)
    return pts


def write_vtk_tets(path: str | Path, points: np.ndarray, elements: np.ndarray,
                   cell_data: Dict[str, np.ndarray]) -> None:
    """Write a tetrahedral mesh with per-element arrays as a legacy binary .vtk file
    (readable by ParaView, VTK and pyvista)."""
    points = np.asarray(points, dtype=">f8")
    elements = np.asarray(elements)
    m = len(elements)
    cells = np.hstack([np.full((m, 1), 4), elements]).astype(">i4")
    with open(path, "wb") as f:
        def text(s: str) -> None:
            f.write(s.encode("ascii"))

        text("# vtk DataFile Version 4.2\nuCT2FE tetrahedral mesh\nBINARY\nDATASET UNSTRUCTURED_GRID\n")
        text(f"POINTS {len(points)} double\n")
        f.write(points.tobytes())
        text(f"\nCELLS {m} {cells.size}\n")
        f.write(cells.tobytes())
        text(f"\nCELL_TYPES {m}\n")
        f.write(np.full(m, 10, dtype=">i4").tobytes())  # VTK_TETRA
        text(f"\nCELL_DATA {m}\nFIELD FieldData {len(cell_data)}\n")
        for name, values in cell_data.items():
            values = np.asarray(values, dtype=">f8")
            text(f"{name.replace(' ', '%20')} 1 {m} double\n")
            f.write(values.tobytes())
            text("\n")
