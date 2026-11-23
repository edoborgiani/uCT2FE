"""Run configuration: every user-tunable parameter of the pipeline lives here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

AXES = ("X", "Y", "Z")
OUTPUT_UNITS = ("voxel", "mm")


@dataclass
class Config:
    # ---- Input / output -------------------------------------------------
    input_nrrd: str = ""
    """µCT volume (NRRD). Required."""
    mask_nrrd: Optional[str] = None
    """Optional segmentation mask (NRRD, >0 = bone). If empty, `iso_value` is used."""
    output_dir: Optional[str] = "output"
    """Folder for results. A relative path is taken inside the input volume's
    folder (default: <input folder>/output). Empty -> the input folder itself."""
    output_name: Optional[str] = None
    """Base name for output files. Empty -> input file stem."""

    # ---- Segmentation ---------------------------------------------------
    iso_value: float = 23103
    """Intensity threshold, used only when no mask file is given."""
    downsample_factor: int = 2
    island_min_voxels: int = 30
    """Connected components smaller than this (in downsampled voxels) are removed."""
    roi: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0, 0])
    """[x0, x1, y0, y1, z0, z1] voxel indices. All zeros -> full volume. An upper
    bound of 0 means 'until the end of that axis'."""

    # ---- Alignment ------------------------------------------------------
    rotation: bool = True
    align_axis: str = "Z"
    align_fraction: float = 0.1

    # ---- Support blocks -------------------------------------------------
    size_blocks: int = 0
    """Thickness (downsampled voxels) of rigid blocks added at both specimen ends. 0 = none."""

    # ---- Meshing --------------------------------------------------------
    smoothing_iterations: int = 100
    tetgen_options: str = "pq1.2a1.0"

    # ---- Material law ---------------------------------------------------
    # density [g/cm3] = density_a * HU^2 + density_b * HU
    density_a: float = 2.2e-7
    density_b: float = -6.4e-6
    # E [MPa] = modulus_c * density ^ modulus_exp
    modulus_c: float = 1.4e4
    modulus_exp: float = 2.0
    poisson_ratio: float = 0.3
    support_hu: float = 3000.0
    support_density: float = 5.0
    support_modulus: float = 1.0e6

    # ---- Export ---------------------------------------------------------
    binning_tolerance: float = 0.01
    """Relative tolerance for grouping elements into materials (0.01 = 1 %)."""
    output_units: str = "voxel"
    """'voxel' (coordinates in downsampled voxel indices, as the original notebook)
    or 'mm' (coordinates scaled by the physical voxel size)."""
    inp_header: Optional[str] = None
    """Optional Abaqus header template; if set together with inp_footer the .inp is
    written as Part/Assembly structure."""
    inp_footer: Optional[str] = None
    save_stl: bool = True
    save_vtk: bool = True

    # ------------------------------------------------------------------
    def validate(self) -> None:
        errors = []
        if not self.input_nrrd:
            errors.append("input_nrrd is required.")
        elif not Path(self.input_nrrd).is_file():
            errors.append(f"Input file not found: {self.input_nrrd}")
        if self.mask_nrrd and not Path(self.mask_nrrd).is_file():
            errors.append(f"Mask file not found: {self.mask_nrrd}")
        if int(self.downsample_factor) < 1:
            errors.append("downsample_factor must be >= 1.")
        if len(self.roi) != 6:
            errors.append("roi must have 6 values [x0, x1, y0, y1, z0, z1].")
        if self.align_axis.upper() not in AXES:
            errors.append(f"align_axis must be one of {AXES}.")
        if not (0.0 < self.align_fraction < 0.5):
            errors.append("align_fraction must be between 0 and 0.5.")
        if self.size_blocks < 0:
            errors.append("size_blocks must be >= 0.")
        if self.binning_tolerance < 0:
            errors.append("binning_tolerance must be >= 0.")
        if self.output_units not in OUTPUT_UNITS:
            errors.append(f"output_units must be one of {OUTPUT_UNITS}.")
        if bool(self.inp_header) != bool(self.inp_footer):
            errors.append("Provide both inp_header and inp_footer, or neither.")
        for p in (self.inp_header, self.inp_footer):
            if p and not Path(p).is_file():
                errors.append(f"Template file not found: {p}")
        if errors:
            raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        cfg = cls(**data)
        # Treat empty strings as "not set" for optional paths.
        for name in ("mask_nrrd", "output_dir", "output_name", "inp_header", "inp_footer"):
            if getattr(cfg, name) == "":
                setattr(cfg, name, None)
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
