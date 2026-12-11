"""Máscara SCL. Invalida: 0,1,3,8,9,10,11. Válida: 2,4,5,6,7."""
import numpy as np
import pytest

from pasturealert.sources.sentinel2 import SCL_INVALID, valid_mask


def test_invalid_set_matches_docstring():
    """El docstring declara exactamente estas clases."""
    assert SCL_INVALID == {0, 1, 3, 8, 9, 10, 11}


def test_required_classes_are_invalid():
    """Regresión: sombra (3), nube media (8), nube alta (9), cirros (10)."""
    assert {3, 8, 9, 10}.issubset(SCL_INVALID)


@pytest.mark.parametrize(
    "scl_val,expected",
    [(2, True), (4, True), (5, True), (6, True), (7, True),
     (0, False), (1, False), (3, False), (8, False),
     (9, False), (10, False), (11, False)],
)
def test_scl_single_pixel(scl_val, expected):
    scl = np.array([[scl_val]])
    inside = np.array([[True]])
    assert bool(valid_mask(scl, inside)[0, 0]) is expected


def test_outside_paddock_always_invalid():
    scl = np.array([[4, 4]])
    inside = np.array([[True, False]])
    mask = valid_mask(scl, inside)
    assert bool(mask[0, 0]) is True
    assert bool(mask[0, 1]) is False


def test_negative_red_after_offset_is_invalid():
    """Reflectancia negativa tras restar offset 04.00 = píxel no usable."""
    scl = np.array([[4, 4]])
    inside = np.array([[True, True]])
    red = np.array([[-0.001, 0.1]])
    nir = np.array([[0.3, 0.3]])
    mask = valid_mask(scl, inside, red=red, nir=nir)
    assert bool(mask[0, 0]) is False
    assert bool(mask[0, 1]) is True


def test_negative_nir_is_invalid():
    scl = np.array([[4]])
    inside = np.array([[True]])
    red = np.array([[0.1]])
    nir = np.array([[-0.5]])
    assert bool(valid_mask(scl, inside, red=red, nir=nir)[0, 0]) is False
