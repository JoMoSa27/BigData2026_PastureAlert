"""THI: fórmula y umbrales de Ruiz-Jaramillo et al. 2019."""
import pytest

from pasturealert.rules import THRESHOLDS
from pasturealert.sources.open_meteo import thi


def test_reference_value_from_source():
    # T=30, RH=70 -> 86 - 0.165*28 = 81.38
    assert round(thi(30, 70), 2) == 81.38


def test_thresholds_match_source():
    assert THRESHOLDS["thi_moderate"] == 72
    assert THRESHOLDS["thi_severe"] == 80


def test_monotonic_in_temperature():
    assert thi(35, 60) > thi(20, 60)


def test_monotonic_in_humidity():
    assert thi(30, 80) > thi(30, 40)


@pytest.mark.parametrize(
    "t,rh,lo,hi",
    [(20, 40, None, 72),   # normal
     (28, 70, 72, 80),     # moderado
     (35, 80, 80, None)],  # severo
)
def test_crosses_thresholds(t, rh, lo, hi):
    v = thi(t, rh)
    if lo is not None:
        assert v >= lo
    if hi is not None:
        assert v < hi
