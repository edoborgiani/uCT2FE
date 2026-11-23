"""End-to-end run on a small synthetic, slightly tilted cylinder."""

import nrrd
import numpy as np
import pytest

from uct2fe import Config, run


def make_volume(path, shape=(60, 32, 32)):
    z, y, x = np.indices(shape)
    cy = 16 + 0.05 * (z - 30)  # small tilt so alignment has something to do
    r = np.sqrt((y - cy) ** 2 + (x - 16) ** 2)
    vol = np.where((r < 8) & (z > 4) & (z < 56), 20000 + 30 * z, 1000).astype(np.uint16)
    header = {"space": "left-posterior-superior", "space directions": np.eye(3) * 0.02,
              "space origin": np.zeros(3)}
    nrrd.write(str(path), vol, header, index_order="C")


@pytest.mark.parametrize("rotation,blocks,units", [(False, 0, "voxel"), (True, 3, "mm")])
def test_end_to_end(tmp_path, rotation, blocks, units):
    vol = tmp_path / "sample.nrrd"
    make_volume(vol)
    cfg = Config(
        input_nrrd=str(vol), iso_value=10000, downsample_factor=2, rotation=rotation,
        size_blocks=blocks, output_units=units, smoothing_iterations=20,
    )
    res = run(cfg, log=lambda m: None)
    assert res.n_elements > 100 and res.n_materials >= 1
    for p in res.outputs.values():
        assert p.is_file()

    text = res.outputs["inp"].read_text()
    assert text.count("*Material") == res.n_materials
    assert text.count("*Solid Section") == res.n_materials
    pv = pytest.importorskip("pyvista")
    grid = pv.read(str(res.outputs["vtk"]))
    assert grid.n_cells == res.n_elements and grid.n_points == res.n_nodes
    assert set(grid.cell_data.keys()) == {"HU (-)", "Density (g/cm3)", "YM (MPa)"}
    if blocks:
        assert (grid.cell_data["YM (MPa)"] == cfg.support_modulus).sum() > 0

    # node coordinates: voxel units fit the downsampled grid; mm units are ~0.04 mm/voxel
    nodes = text.split("*Node\n")[1].split("*Element")[0].strip().splitlines()
    xyz = np.array([[float(v) for v in ln.split(",")[1:]] for ln in nodes])
    if units == "voxel":
        assert xyz.max() < 40
    else:
        assert xyz.max() < 40 * 0.04 + 0.1


def test_templates(tmp_path):
    from uct2fe.gui import templates_dir

    vol = tmp_path / "s.nrrd"
    make_volume(vol)
    cfg = Config(
        input_nrrd=str(vol), iso_value=10000, downsample_factor=2, rotation=False,
        inp_header=str(templates_dir() / "inp_header.txt"),
        inp_footer=str(templates_dir() / "inp_footer.txt"),
        save_stl=False, save_vtk=False,
    )
    res = run(cfg, log=lambda m: None)
    text = res.outputs["inp"].read_text()
    assert text.index("*Part") < text.index("*End Part") < text.index("*Material")
    assert "stl" not in res.outputs
