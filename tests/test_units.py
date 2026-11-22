import numpy as np
import pytest

from uct2fe.config import Config
from uct2fe.materials import bin_moduli
from uct2fe.volume import create_blocks, mask_region_of_interest, remove_small_islands


def reference_binning(values, tol):
    """Verbatim algorithm from notebook v1.3."""
    sorted_elements = sorted([(i + 1, E) for i, E in enumerate(values)], key=lambda x: x[1])
    E_groups, group_values = [], []
    for elem_id, E in sorted_elements:
        placed = False
        for idx, g_val in enumerate(group_values):
            if abs(E - g_val) / g_val <= tol:
                E_groups[idx].append(elem_id)
                group_values[idx] = (group_values[idx] * (len(E_groups[idx]) - 1) + E) / len(E_groups[idx])
                placed = True
                break
        if not placed:
            group_values.append(E)
            E_groups.append([elem_id])
    return group_values, E_groups


@pytest.mark.parametrize("tol", [0.001, 0.01, 0.05, 0.3])
@pytest.mark.parametrize("dist", ["uniform", "lognormal", "repeated"])
def test_binning_matches_notebook(tol, dist):
    rng = np.random.default_rng(0)
    E = {
        "uniform": rng.uniform(100, 20000, 3000),
        "lognormal": rng.lognormal(8, 2, 3000),
        "repeated": rng.choice([1.0, 1.005, 2.0, 50.0], 3000),
    }[dist]
    vals, groups = bin_moduli(E, tol)
    ref_vals, ref_groups = reference_binning(E.tolist(), tol)
    assert groups == ref_groups
    assert np.allclose(vals, ref_vals)


def test_binning_handles_zero_modulus():
    vals, groups = bin_moduli(np.array([0.0, 0.0, 5.0]), 0.01)
    assert groups == [[1, 2], [3]]


def test_remove_small_islands():
    m = np.zeros((20, 20, 20), bool)
    m[2:10, 2:10, 2:10] = True  # 512 voxels
    m[15, 15, 15] = True  # 1 voxel
    out = remove_small_islands(m.copy(), 30)
    assert out.sum() == 512 and not out[15, 15, 15]


def test_roi_zero_upper_bound_means_end():
    m = np.ones((10, 10, 10))
    out = mask_region_of_interest(m, [2, 0, 0, 0, 0, 0])
    assert out[:2].sum() == 0 and out[2:].sum() == 800


def test_create_blocks_axis0():
    m = np.zeros((30, 10, 10))
    m[5:25, 3:7, 3:7] = 1
    out = create_blocks(m, 3, 0)
    assert (out[5:8, 3:7, 3:7] == 3).all() and (out[22:25, 3:7, 3:7] == 3).all()
    assert (out[8:22, 3:7, 3:7] == 1).all()


def test_config_roundtrip(tmp_path):
    cfg = Config(input_nrrd="a.nrrd", roi=[1, 2, 3, 4, 5, 6], downsample_factor=3)
    p = tmp_path / "c.json"
    cfg.save(p)
    assert Config.load(p) == cfg


def test_config_rejects_unknown_key():
    with pytest.raises(ValueError):
        Config.from_dict({"not_a_key": 1})
