# uCT2FE

Convert micro-CT (µCT) volumes in NRRD format into Abaqus tetrahedral finite element models, with a material assigned to each element from bone density.

It is available as:

- a **Windows program** (`uCT2FE.exe`): fill in the parameters, press **Run**.
- a **command-line tool** (`uCT2FE-cli.exe` or `uct2fe`), driven by a JSON config file, for batch processing.
- a **Python package** (`import uct2fe`).

This is the packaged version of the notebook pipeline in
[napari_env-3D_uCT_finite_element_reconstruction](https://github.com/edoborgiani/napari_env-3D_uCT_finite_element_reconstruction) (notebook v1.3).

## Pipeline

1. Load the µCT volume. Segment it with an intensity threshold (`iso_value`) or a mask file.
2. Optionally, rotate the volume so the axis joining the centroids of its two ends lines up with X, Y or Z (Rodrigues rotation).
3. Downsample by an integer factor.
4. Remove small islands, apply the ROI, and optionally add rigid support blocks at both ends.
5. Extract the iso-surface (MeshLib), apply Laplacian smoothing, and build tetrahedra with TetGen via MeshPy. Elements are C3D4.
6. Sample the intensity at each element centroid, then compute:
   - density: `ρ = a·HU² + b·HU`
   - Young's modulus: `E = c·ρⁿ`
7. Group elements with similar `E` into materials within a relative tolerance, then write the Abaqus `.inp`.

## Using the Windows program

1. Download `uCT2FE-windows.zip` from the Releases page and unzip it anywhere. No Python is needed.
2. Start `uCT2FE.exe`.
3. Choose the µCT volume, fill in the parameters on each tab, then press **▶ Run**.
4. Use **Save config…** to keep a parameter set and **Load config…** to reuse it.

Every run also writes `<name>_config.json` next to the results, recording the exact parameters used.

## Command line

```powershell
uCT2FE-cli init my_run.json --input C:\data\sample.nrrd   # write a config with defaults
uCT2FE-cli run my_run.json                                # run it
uCT2FE-cli run my_run.json --set downsample_factor=4 --set "roi=[0,0,0,0,50,400]"
```

From a Python install, use `uct2fe` or `python -m uct2fe` instead of `uCT2FE-cli`.

## Installing from source

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\uct2fe-gui            # GUI
.\.venv\Scripts\python -m pytest      # tests
```

## Building the executables

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
```

This produces `dist\uCT2FE\`, which holds `uCT2FE.exe` and `uCT2FE-cli.exe`, and a zip of that folder, `dist\uCT2FE-windows.zip`. The folder is about 260 MB (about 105 MB zipped), mostly MeshLib, SciPy and NumPy.

The app does not bundle VTK or SimpleITK. Reading, rotation and downsampling reproduce SimpleITK's results (rotation bit-identical; downsampling differs by 1 intensity unit in ~0.01 % of voxels after rotation). The surface smoothing matches VTK's `vtkSmoothPolyData` to about 0.002 voxel. On a 373×557×599 µCT volume, the final model differs from the SimpleITK/VTK version by less than 0.02 % in node count, element count, mesh volume and volume-weighted E.

The GitHub Actions workflow (`.github/workflows/build.yml`) does the same on a clean Windows machine:

- On every push, it runs the tests, builds the executables, and smoke-tests the frozen CLI.
- When you push a tag such as `v0.1.0`, it also attaches `uCT2FE-windows.zip` to the release.

> **Managed PCs:** some institutional computers block unsigned `.exe` files outside `Program Files` through AppLocker or group policy. If Windows says the program "is blocked by group policy", ask IT to allow it, or install from source and run it with Python (see above).

## Parameters

| Key | Default | Meaning |
| --- | --- | --- |
| `input_nrrd` | – | µCT volume (required) |
| `mask_nrrd` | none | Segmentation mask (>0 = bone, same size as the volume). If empty, `iso_value` is used. |
| `output_dir` | `output` | Results folder. A relative path is created inside the input volume's folder; empty = the input folder itself. |
| `output_name` | input name | Base name of the output files |
| `iso_value` | 23103 | Intensity threshold, used when there is no mask |
| `downsample_factor` | 2 | Integer ≥ 1. Higher values give a coarser mesh and a faster run. |
| `island_min_voxels` | 30 | Components smaller than this many downsampled voxels are removed |
| `roi` | `[0,0,0,0,0,0]` | Region of interest; all zeros = full volume; an upper bound of 0 = to the end (see note) |
| `rotation` | true | Align the specimen by its end centroids |
| `align_axis` | Z | Target axis for the alignment |
| `align_fraction` | 0.1 | Fraction of slices at each end used for the centroids |
| `size_blocks` | 0 | Thickness of rigid support blocks at both ends, in downsampled voxels. 0 = none. |
| `smoothing_iterations` | 100 | Laplacian smoothing of the surface |
| `tetgen_options` | `pq1.2a1.0` | TetGen switches (quality / maximum volume) |
| `density_a`, `density_b` | 2.2e-7, -6.4e-6 | `ρ = a·HU² + b·HU` (g/cm³) |
| `modulus_c`, `modulus_exp` | 1.4e4, 2 | `E = c·ρⁿ` (MPa) |
| `poisson_ratio` | 0.3 | Poisson's ratio for all materials |
| `support_hu`, `support_density`, `support_modulus` | 3000, 5.0, 1e6 | Fixed properties of the support blocks |
| `binning_tolerance` | 0.01 | Elements whose E is within 1 % of each other share a material |
| `output_units` | voxel | `voxel` = downsampled voxel indices (same as the notebook); `mm` = scaled by the physical voxel size |
| `inp_header`, `inp_footer` | none | Optional Abaqus templates. When set, the mesh is written as a Part/Assembly and materials at model level. **Use default Abaqus templates** in the GUI fills in the bundled ones. |
| `save_stl`, `save_vtk` | true | Also save the surface STL, and a VTK file with HU, density and E per element (for ParaView) |

### Coordinate conventions

- Node coordinates follow the array axis order **(z, y, x)** of the volume. Abaqus X therefore corresponds to the image Z axis.
- With the default alignment axis Z, the specimen's long axis is Abaqus X, and the support blocks sit at the two X ends.
- `roi` has two meanings, exactly as in notebook v1.3:
  - For the alignment step, `[x0,x1,y0,y1,z0,z1]` is read in full-resolution image coordinates.
  - For masking, the six values are applied to the axes of the downsampled (and, if enabled, rotated) array in order.

  When using an ROI together with rotation or downsampling, check the result in the VTK output.

## Outputs

| File | Content |
| --- | --- |
| `<name>_TETmesh.stl` | Smoothed surface mesh |
| `<name>_TETmesh_rot.vtk` | Tetrahedral mesh with HU, density and E per element |
| `<name>_TETmesh_binned_E.inp` | Abaqus input deck (C3D4, one material and section per bin) |
| `<name>_config.json` | Parameters used for the run |

## Citation

Borgiani, E. (2026). uCT2FE: µCT to finite element reconstruction pipeline.
