"""Volume-level operations: masks, ROI, support blocks, alignment, resampling."""

from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import label

Log = Callable[[str], None]

# Array index order is (z, y, x); this maps a world axis to the array axis.
ARRAY_AXIS = {"Z": 0, "Y": 1, "X": 2}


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
    image: sitk.Image,
    roi: Sequence[int],
    fraction: float = 0.1,
    axis: str = "Z",
    log: Log = print,
) -> Tuple[np.ndarray, sitk.Image]:
    """Rotate the volume so the line through the centroids of its two ends is
    parallel to `axis`. Port of `align_by_centroids_roi` (notebook v1.3).

    `array` is the masked intensity volume (z, y, x); `image` the original image.
    `roi` is [x0, x1, y0, y1, z0, z1] in full-resolution voxels.
    """
    full_im = sitk.GetArrayFromImage(image)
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
    work = sitk.GetImageFromArray(mask_full * full_im)

    spacing = np.array(work.GetSpacing(), dtype=float)
    origin = np.array(work.GetOrigin(), dtype=float)
    M = np.array(work.GetDirection(), dtype=float).reshape(3, 3) @ np.diag(spacing)

    bottom_phys = origin + M @ bottom_c[::-1]
    top_phys = origin + M @ top_c[::-1]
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

    size = np.array(work.GetSize(), dtype=float)
    corners = np.array(
        [[i, j, k_] for i in (0, size[0] - 1) for j in (0, size[1] - 1) for k_ in (0, size[2] - 1)],
        dtype=float,
    )
    corners_phys = corners @ M.T + origin
    center = origin + M @ ((size - 1.0) / 2.0)
    rot_corners = (corners_phys - center) @ R.T + center
    mins, maxs = rot_corners.min(axis=0), rot_corners.max(axis=0)
    out_size = np.maximum(np.ceil((maxs - mins) / spacing).astype(int), 1)

    ref = sitk.Image(*(int(n) for n in out_size), work.GetPixelID())
    ref.SetSpacing(tuple(float(x) for x in spacing))
    ref.SetOrigin(tuple(float(x) for x in mins))
    ref.SetDirection(tuple(np.eye(3).ravel().tolist()))

    T = sitk.AffineTransform(3)
    T.SetMatrix(list(R.T.ravel()))
    T.SetCenter(tuple(center.tolist()))
    out = sitk.Resample(work, ref, T, sitk.sitkNearestNeighbor, -0.001, work.GetPixelID())
    out_arr = sitk.GetArrayFromImage(out)
    log(f"  rotated volume shape (z,y,x): {out_arr.shape}")
    return out_arr, out


def downsample(image: sitk.Image, factor: int) -> sitk.Image:
    """Linear resampling by an integer factor, preserving physical extent."""
    if factor == 1:
        return image
    orig_size = np.array(image.GetSize())
    new_size = np.maximum((orig_size / factor).astype(int), 1)
    new_spacing = np.array(image.GetSpacing()) * (orig_size / new_size)
    r = sitk.ResampleImageFilter()
    r.SetSize([int(s) for s in new_size])
    r.SetOutputSpacing([float(s) for s in new_spacing])
    r.SetOutputOrigin(image.GetOrigin())
    r.SetOutputDirection(image.GetDirection())
    r.SetInterpolator(sitk.sitkLinear)
    return r.Execute(image)
