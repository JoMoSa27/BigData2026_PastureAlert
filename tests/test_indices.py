"""Fórmulas NDVI/NDMI y comprobaciones físicas."""
import numpy as np
import pytest

from pasturealert.sources.sentinel2 import ndmi, ndvi


@pytest.mark.parametrize(
    "nir,red,expected",
    [(0.5, 0.1, 0.4 / 0.6),
     (0.4, 0.05, 0.35 / 0.45),
     (0.3, 0.3, 0.0),
     (0.1, 0.4, -0.3 / 0.5)],
)
def test_ndvi_formula(nir, red, expected):
    assert abs(ndvi(nir, red) - expected) < 1e-9


def test_ndvi_range_random():
    rng = np.random.default_rng(0)
    nir = rng.uniform(0.01, 1, 1000)
    red = rng.uniform(0.01, 1, 1000)
    v = ndvi(nir, red)
    assert np.all(v >= -1 - 1e-9)
    assert np.all(v <= 1 + 1e-9)


def test_ndvi_high_for_vegetation():
    assert ndvi(0.4, 0.05) > 0.6


def test_ndvi_low_for_water_and_bare_soil():
    assert ndvi(0.02, 0.05) < 0     # agua
    assert ndvi(0.15, 0.20) < 0.1   # suelo desnudo


def test_ndvi_antisymmetric():
    assert abs(ndvi(0.4, 0.1) + ndvi(0.1, 0.4)) < 1e-9


def test_ndvi_broadcasts_over_arrays():
    nir = np.array([0.4, 0.2])
    red = np.array([0.1, 0.1])
    out = ndvi(nir, red)
    assert out.shape == (2,)
    assert abs(out[0] - 0.6) < 1e-9


@pytest.mark.parametrize(
    "nir,swir,expected",
    [(0.4, 0.1, 0.6),
     (0.3, 0.3, 0.0),
     (0.1, 0.4, -0.3 / 0.5)],
)
def test_ndmi_formula(nir, swir, expected):
    assert abs(ndmi(nir, swir) - expected) < 1e-9


def test_ndmi_range_random():
    rng = np.random.default_rng(1)
    nir = rng.uniform(0.01, 1, 1000)
    swir = rng.uniform(0.01, 1, 1000)
    v = ndmi(nir, swir)
    assert np.all(v >= -1 - 1e-9)
    assert np.all(v <= 1 + 1e-9)


def test_ndmi_wet_gt_dry():
    assert ndmi(0.4, 0.10) > ndmi(0.3, 0.35)
