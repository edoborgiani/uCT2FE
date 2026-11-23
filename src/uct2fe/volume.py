"""Volume-level operations: reading, masks, ROI, support blocks, alignment, resampling.

Rotation and downsampling reproduce SimpleITK's `Resample` (nearest-neighbour and
linear) for the unit-spacing, identity-direction images the pipeline uses, so the
package does not need SimpleITK (~100 MB) at runtime.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence, Tuple

import numpy as np
from scipy.ndimage import label

Log = Callable[[str], None]

# Array index order is (z, y, x); this maps a world axis to the array axis.
ARRAY_AXIS = {"Z": 0, "Y": 1, "X": 2}


def read_nrrd(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read a 3D NRRD volume. Returns (array indexed (z, y, x), spacing (x, y, z)).

    The spacing is the length of each 'space directions' vector (as in ITK), or the
    'spacings' field, or 1.
    """
    import nrrd

    data, header = nrrd.read(str(path), index_order="C")
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D volume, got {data.ndim} dimensions.")
    spacing = np.ones(3)
    dirs = header.get("space directions")
    if dirs is not None:
        vecs = [np.asarray(v, dtype=float) for v in dirs if v is not None and not np.isnan(v).any()]
        if len(vecs) == 3:
            spacing = np.array([np.linalg.norm(v) for v in vecs])
    elif header.get("spacings") is not None:
        sp = np.asarray(header["spacings"], dtype=float)
        if len(sp) == 3 and np.isfinite(sp).all():
            spacing = sp
    return np.ascontiguousarray(data), spacing


def _cast_like_itk(values: np.ndarray, dtype) -> np.ndarray:
    """Clamp to the pixel type's range, then truncate (ITK CastPixelWithBoundsChecking)."""
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(values, info.min, info.max).astype(dtype)
    return values.astype(dtype)


def remove_small_islands(binary: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove connected components with fewer than `min_voxels` voxels (in place)."""
    labeled, n = label(binary)
    if n == 0:
        return binary
    sizes = np.bincount(labeled.ravel())
    small = sizes < min_voxels
    small[0] = False  # background
    binary[small[labeled]] = 0
    return binary


def _roi_slices(roi: Sequence[int], shape: Sequence[int]) -> Tuple[slice, slice, slice]:
    """Slices for `roi` applied to array axes 0, 1, 2 in the given order.

    An upper bound of 0 means "until the end of the axis".
    """
    a0, a1, b0, b1, c0, c1 = (int(v) for v in roi)
    return (slice(a0, a1 or shape[0]), slice(b0, b1 or shape[1]), slice(c0, c1 or shape[2]))


def mask_region_of_interest(mask: np.ndarray, roi: Sequence[int]) -> np.ndarray:
    """Keep only the ROI part of `mask`. ROI values are applied to array axes 0,1,2
    (same convention as notebook v1.3)."""
    if np.sum(roi) == 0:
        return mask.copy()
    out = np.zeros(mask.shape, dtype=float)
    sl = _roi_slices(roi, mask.shape)
    out[sl] = mask[sl]
    return out


def create_blocks(mask: np.ndarray, thickness: int, array_axis: int = 0) -> np.ndarray:
    """Add rigid blocks (value 2) at both ends of the object along `array_axis`.

    The block cross-section is the bounding box of the object within the first and
    last `thickness` slices. Returns mask + blocks (object = 1, block = 2/3).
    """
    m = np.moveaxis(np.asarray(mask), array_axis, 0)
    obj = np.where(m == 1)
    if obj[0].size == 0:
        raise ValueError("Cannot create support blocks: the mask is empty.")
    lo = int(obj[0].min())
    hi = int(obj[0].max()) + 1
    ends = np.concatenate(
        [np.argwhere(m[lo:lo + thickness] == 1), np.argwhere(m[hi - thickness:hi] == 1)]
    )
    b_min = ends[:, 1:].min(axis=0)
    b_max = ends[:, 1:].max(axis=0) + 1
    blocks = np.zeros(m.shape)
    blocks[lo:lo + thickness, b_min[0]:b_max[0], b_min[1]:b_max[1]] = 2
    blocks[hi - thickness:hi, b_min[0]:b_max[0], b_min[1]:b_max[1]] = 2
    return np.moveaxis(blocks + m, 0, array_axis)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def align_by_centroids(
    array: np.ndarray,
    full_im: np.ndarray,
    roi: Sequence[int],
    fraction: float = 0.1,
    axis: str = "Z",
    log: Log = print,
) -> np.ndarray:
    """Rotate the volume so the line through the centroids of its two ends is
    parallel to `axis`. Port of `align_by_centroids_roi` (notebook v1.3).

    `array` is the masked intensity volume (z, y, x); `full_im` the original volume.
    `roi` is [x0, x1, y0, y1, z0, z1] in full-resolution voxels. As in the notebook,
    the rotation works in voxel units (unit spacing, zero origin, identity direction).
    Returns the rotated array, whose grid has unit spacing.
    """
    x0, x1, y0, y1, z0, z1 = (int(v) for v in roi)
    x1 = x1 or full_im.shape[2]
    y1 = y1 or full_im.shape[1]
    z1 = z1 or full_im.shape[0]

    roi_arr = array[z0:z1, y0:y1, x0:x1] if np.sum(roi) != 0 else array
    mask = (roi_arr > 0.0).astype("uint8")
    nz, ny, nx = mask.shape
    if min(nz, ny, nx) <= 0:
        raise ValueError("ROI is empty or invalid.")

    n_slices = max(1, int(nz * fraction))
    bottom = np.argwhere(mask[:n_slices])
    if bottom.size == 0:
        raise ValueError("No voxels in the bottom ROI slices. Change align_fraction or ROI.")
    top = np.argwhere(mask[-n_slices:])
    if top.size == 0:
        raise ValueError("No voxels in the top ROI slices. Change align_fraction or ROI.")
    top[:, 0] += nz - n_slices
    bottom_c = bottom.mean(axis=0) + np.array([z0, y0, x0])
    top_c = top.mean(axis=0) + np.array([z0, y0, x0])

    # Masked intensities restricted to the ROI, in the full-image frame.
    mask_full = np.zeros(full_im.shape, dtype="uint8")
    mask_full[z0:z1, y0:y1, x0:x1] = mask
    work = mask_full * full_im
    del mask_full

    # Physical frame = (x, y, z) voxel index frame.
    bottom_phys = bottom_c[::-1].astype(float)
    top_phys = top_c[::-1].astype(float)
    v = top_phys - bottom_phys
    norm_v = np.linalg.norm(v)
    if norm_v == 0:
        raise ValueError("Top and bottom centroids coincide. Change ROI/align_fraction.")
    v = v / norm_v
    t = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[
        axis.upper()
    ]

    k = np.cross(v, t)
    s = np.linalg.norm(k)
    c = float(np.dot(v, t))
    if s < 1e-12 and c > 0.999999:
        R = np.eye(3)
    elif s < 1e-12 and c < -0.999999:
        arb = np.array([1.0, 0, 0]) if abs(v[0]) <= 0.9 else np.array([0, 1.0, 0])
        ax = np.cross(v, arb)
        K = _skew(ax / np.linalg.norm(ax))
        R = np.eye(3) + 2.0 * (K @ K)
    else:
        K = _skew(k)
        R = np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))

    ang = math.degrees(math.acos(np.clip(c, -1.0, 1.0)))
    log(f"  bottom centroid (z,y,x): {np.round(bottom_c, 2)}")
    log(f"  top centroid    (z,y,x): {np.round(top_c, 2)}")
    log(f"  rotation angle to {axis.upper()} axis: {ang:.4f} deg")

    size = np.array(work.shape[::-1], dtype=float)  # (x, y, z)
    corners = np.array(
        [[i, j, k_] for i in (0, size[0] - 1) for j in (0, size[1] - 1) for k_ in (0, size[2] - 1)],
        dtype=float,
    )
    center = (size - 1.0) / 2.0
    rot_corners = (corners - center) @ R.T + center
    mins, maxs = rot_corners.min(axis=0), rot_corners.max(axis=0)
    out_size = np.maximum(np.ceil(maxs - mins).astype(int), 1)

    # Resample: output voxel i sits at p = mins + i; its source is A (p - c) + c with
    # A = R^T. Nearest neighbour = floor(q + 0.5); samples outside [-0.5, n - 0.5)
    # get the default value -0.001 cast to the pixel type (as sitk.Resample).
    A = R.T
    fill = np.array(-0.001).astype(work.dtype)
    nx, ny, nz = (int(n) for n in out_size)
    gx, gy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    px, py = gx + mins[0] - center[0], gy + mins[1] - center[1]
    in_n = work.shape[::-1]  # input size along x, y, z
    stride = (1, work.shape[2], work.shape[1] * work.shape[2])  # flat-index strides of x, y, z
    plane = [A[d, 0] * px + A[d, 1] * py for d in range(3)]  # z-independent part of q
    flat_work = work.ravel()
    out = np.empty((nz, ny, nx), dtype=work.dtype)

    def slab(ks: range) -> None:
        q = np.empty((ny, nx))
        flat = np.empty((ny, nx), dtype=np.int64)
        for k in ks:
            pz = k + mins[2] - center[2]
            inside = np.ones((ny, nx), bool)
            flat[:] = 0
            for d in range(3):
                np.add(plane[d], A[d, 2] * pz, out=q)
                q += center[d]
                inside &= (q >= -0.5) & (q < in_n[d] - 0.5)
                q += 0.5
                np.floor(q, out=q)
                np.clip(q, 0, in_n[d] - 1, out=q)
                flat += q.astype(np.int64) * stride[d]
            sl = flat_work.take(flat)
            sl[~inside] = fill
            out[k] = sl

    _parallel(slab, nz)
    log(f"  rotated volume shape (z,y,x): {out.shape}")
    return out


def _parallel(fn: Callable[[range], None], n: int) -> None:
    """Run fn over contiguous chunks of range(n) in threads (NumPy releases the GIL)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(os.cpu_count() or 1, 8, n))
    bounds = np.linspace(0, n, workers + 1).astype(int)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fn, [range(a, b) for a, b in zip(bounds[:-1], bounds[1:])]))


def _as_slice(idx: np.ndarray):
    """`idx` as an equivalent slice when it is an evenly spaced increasing sequence."""
    if len(idx) == 1:
        return slice(int(idx[0]), int(idx[0]) + 1)
    step = int(idx[1] - idx[0])
    if step > 0 and np.array_equal(idx, idx[0] + step * np.arange(len(idx))):
        return slice(int(idx[0]), int(idx[-1]) + 1, step)
    return idx


def _linear_axis(n_in: int, n_out: int):
    """Source indices and weights for linear resampling of one axis (unit input spacing,
    output spacing n_in / n_out, same origin)."""
    pos = np.arange(n_out, dtype=float) * (n_in / n_out)
    i0 = np.floor(pos).astype(np.int64)
    w = pos - i0
    i1 = np.minimum(i0 + 1, n_in - 1)
    return i0, i1, w


def downsample(array: np.ndarray, factor: int) -> np.ndarray:
    """Linear resampling by an integer factor, preserving physical extent
    (equivalent to the SimpleITK ResampleImageFilter with a linear interpolator).

    Interpolates x, then y, then z as `a + (b - a)·t` like ITK, one output slice at a
    time to keep memory low, and casts back to the input type by truncation.
    """
    if factor == 1:
        return array
    nz, ny, nx = array.shape
    new = [max(int(n / factor), 1) for n in (nz, ny, nx)]
    z0, z1, wz = _linear_axis(nz, new[0])
    y0, y1, wy = _linear_axis(ny, new[1])
    x0, x1, wx = _linear_axis(nx, new[2])
    # Where every weight of an axis is 0 (e.g. an even size halved), a + (b - a)·0 == a
    # exactly, so plain indexing gives the same result faster.
    x_int, y_int = not wx.any(), not wy.any()
    xs, ys = (_as_slice(x0) if x_int else x0), (_as_slice(y0) if y_int else y0)
    wy, wx = wy[:, None], wx[None, :]

    def plane(z: int) -> np.ndarray:
        s = array[z]
        if x_int:
            sx = s[:, xs].astype(np.float64)
        else:
            s = s.astype(np.float64)
            sx = s[:, x0] + (s[:, x1] - s[:, x0]) * wx  # x
        return sx[ys] if y_int else sx[y0] + (sx[y1] - sx[y0]) * wy  # y

    out = np.empty(new, dtype=array.dtype)

    def slab(ks: range) -> None:
        for k in ks:
            lo = plane(z0[k])
            val = lo if wz[k] == 0 else lo + (plane(z1[k]) - lo) * wz[k]  # z
            out[k] = _cast_like_itk(val, array.dtype)

    _parallel(slab, new[0])
    return out
