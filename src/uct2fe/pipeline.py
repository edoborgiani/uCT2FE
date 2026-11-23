"""End-to-end µCT -> tetrahedral FE model pipeline (port of notebook v1.3)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from .config import Config

Log = Callable[[str], None]


@dataclass
class Result:
    outputs: Dict[str, Path] = field(default_factory=dict)
    n_nodes: int = 0
    n_elements: int = 0
    n_materials: int = 0
    seconds: float = 0.0


def mask_to_surface(mask: np.ndarray):
    """Iso-surface (0.5) of a binary volume as a MeshLib mesh, in voxel-index
    coordinates ordered like the array axes. Works with old and new MeshLib APIs."""
    import meshlib.mrmeshnumpy as mrn
    import meshlib.mrmeshpy as mr

    grid = mr.simpleVolumeToDenseGrid(mrn.simpleVolumeFrom3Darray(np.float32(mask)))
    if hasattr(mr, "GridToMeshSettings"):  # meshlib >= 3
        s = mr.GridToMeshSettings()
        s.voxelSize = mr.Vector3f(1.0, 1.0, 1.0)
        s.isoValue = 0.5
        return mr.gridToMesh(grid, s)
    return mr.gridToMesh(grid, mr.Vector3f(1.0, 1.0, 1.0), 0.5)


def _output_base(cfg: Config) -> Path:
    inp = Path(cfg.input_nrrd)
    out_dir = inp.parent / cfg.output_dir if cfg.output_dir else inp.parent  # absolute paths override
    out_dir.mkdir(parents=True, exist_ok=True)
    name = cfg.output_name or inp.name.split(".")[0]
    return out_dir / name


def run(cfg: Config, log: Log = print, progress: Optional[Callable[[float], None]] = None) -> Result:
    """Run the full pipeline. `log` receives text messages, `progress` a value 0..1."""
    # Heavy imports are deferred so the GUI starts quickly.
    import meshlib.mrmeshpy as mr
    import pyvista as pv
    import SimpleITK as sitk
    from meshpy.tet import MeshInfo, Options, build

    from . import abaqus, materials, volume

    step = progress or (lambda _p: None)
    t0 = time.time()
    cfg.validate()
    base = _output_base(cfg)
    res = Result()

    def stage(p: float, msg: str) -> None:
        step(p)
        log(f"[{time.time() - t0:7.1f}s] {msg}")

    # 1. Load ---------------------------------------------------------------
    stage(0.02, f"Loading {cfg.input_nrrd}")
    image = sitk.ReadImage(str(cfg.input_nrrd))
    in_spacing = np.array(image.GetSpacing(), dtype=float)
    array = sitk.GetArrayFromImage(image)
    log(f"  shape (z,y,x) = {array.shape}, spacing (x,y,z) = {tuple(in_spacing)}, "
        f"range = ({array.min()}, {array.max()})")

    if cfg.mask_nrrd:
        log(f"  using mask {cfg.mask_nrrd}")
        mask_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(cfg.mask_nrrd))) > 0
        if mask_arr.shape != array.shape:
            raise ValueError(f"Mask shape {mask_arr.shape} differs from volume shape {array.shape}.")
    else:
        log(f"  thresholding at iso_value = {cfg.iso_value}")
        mask_arr = array >= cfg.iso_value
    array_t = (array * mask_arr).astype("uint16")
    del mask_arr

    # 2. Alignment ----------------------------------------------------------
    if cfg.rotation:
        stage(0.10, f"Aligning specimen to {cfg.align_axis} axis")
        array, image = volume.align_by_centroids(
            array_t, image, cfg.roi, cfg.align_fraction, cfg.align_axis, log
        )
    else:
        array = array_t
        image = sitk.GetImageFromArray(array)
    del array_t
    pre_size = np.array(image.GetSize(), dtype=float)

    # 3. Downsample ---------------------------------------------------------
    stage(0.20, f"Downsampling by factor {cfg.downsample_factor}")
    image = volume.downsample(image, int(cfg.downsample_factor))
    array = sitk.GetArrayFromImage(image)
    log(f"  shape (z,y,x) = {array.shape}")
    # Physical size of one downsampled voxel along array axes (z, y, x).
    voxel_mm = (in_spacing * pre_size / np.array(image.GetSize()))[::-1]

    # 4. Mask ---------------------------------------------------------------
    stage(0.25, "Building and cleaning mask")
    mask = array > 0.5
    n_vox = int(mask.sum())
    log(f"  voxels in mask: {n_vox}")
    if n_vox == 0:
        raise ValueError("No voxels above threshold. Lower iso_value or provide a valid mask.")
    mask = volume.remove_small_islands(mask, int(cfg.island_min_voxels))
    mask = volume.mask_region_of_interest(mask, cfg.roi)
    if cfg.size_blocks > 0:
        axis = volume.ARRAY_AXIS[cfg.align_axis.upper()]
        log(f"  adding support blocks ({cfg.size_blocks} voxels) along {cfg.align_axis}")
        mask = volume.create_blocks(mask, int(cfg.size_blocks), axis)

    # 5. Surface ------------------------------------------------------------
    stage(0.30, "Extracting surface")
    surface = mask_to_surface(mask > 0)
    stl_path = base.parent / f"{base.name}_TETmesh.stl"
    mr.saveMesh(surface, str(stl_path))
    surface = pv.read(str(stl_path))
    if not cfg.save_stl:
        stl_path.unlink()
    else:
        res.outputs["stl"] = stl_path
    if cfg.smoothing_iterations > 0:
        surface = surface.smooth(n_iter=int(cfg.smoothing_iterations))
    log(f"  surface: {surface.n_points} points, {surface.n_cells} triangles")

    # 6. Tetrahedralisation -------------------------------------------------
    stage(0.40, f"Tetrahedral meshing (TetGen options '{cfg.tetgen_options}')")
    info = MeshInfo()
    info.set_points(np.asarray(surface.points))
    info.set_facets(surface.faces.reshape(-1, 4)[:, 1:].tolist())
    tet = build(info, options=Options(cfg.tetgen_options))
    points = np.asarray(tet.points, dtype=float)
    elements = np.asarray(tet.elements, dtype=np.int64)
    res.n_nodes, res.n_elements = len(points), len(elements)
    log(f"  {res.n_nodes} nodes, {res.n_elements} C3D4 elements")
    if res.n_elements == 0:
        raise RuntimeError("TetGen produced no elements; check the surface / TetGen options.")

    # 7. Materials ----------------------------------------------------------
    stage(0.75, "Assigning element material properties")
    hu, density, modulus = materials.element_properties(points, elements, array, mask, cfg)
    log(f"  E range: {modulus.min():.3f} - {modulus.max():.3f} MPa")

    out_points = points * voxel_mm if cfg.output_units == "mm" else points
    if cfg.output_units == "mm":
        log(f"  scaling coordinates to mm (voxel size z,y,x = {np.round(voxel_mm, 6)})")

    if cfg.save_vtk:
        cells = np.hstack([np.full((len(elements), 1), 4), elements]).ravel()
        ug = pv.UnstructuredGrid(cells, np.full(len(elements), pv.CellType.TETRA, np.uint8), out_points)
        ug.cell_data["HU (-)"] = hu
        ug.cell_data["Density (g/cm3)"] = density
        ug.cell_data["YM (MPa)"] = modulus
        vtk_path = base.parent / f"{base.name}_TETmesh_rot.vtk"
        ug.save(str(vtk_path))
        res.outputs["vtk"] = vtk_path

    # 8. Binning + export ---------------------------------------------------
    stage(0.85, f"Binning moduli (tolerance {cfg.binning_tolerance})")
    values, groups = materials.bin_moduli(modulus, cfg.binning_tolerance)
    res.n_materials = len(groups)
    log(f"  {res.n_materials} material bins")

    stage(0.92, "Writing Abaqus input file")
    inp_path = base.parent / f"{base.name}_TETmesh_binned_E.inp"
    abaqus.write_inp(
        inp_path, out_points, elements, values, groups, cfg.poisson_ratio,
        cfg.inp_header, cfg.inp_footer,
    )
    res.outputs["inp"] = inp_path

    # Record the exact parameters next to the results for reproducibility.
    cfg_path = base.parent / f"{base.name}_config.json"
    cfg.save(cfg_path)
    res.outputs["config"] = cfg_path

    res.seconds = time.time() - t0
    stage(1.0, f"Done in {res.seconds:.1f}s")
    for k, p in res.outputs.items():
        log(f"  {k:6s}: {p}")
    return res
