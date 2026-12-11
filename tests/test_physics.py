"""Comprobaciones físicas sobre data/records.jsonl.

Se saltan limpiamente si el fichero no existe o está vacío.
Los tests marcados skip requieren campos (season, land_cover) que los records
mock actuales no tienen; se reactivarán con los 20 potreros reales.
"""
import json
from pathlib import Path

import pytest

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "records.jsonl"


@pytest.fixture(scope="module")
def records():
    if not DATA_PATH.exists():
        pytest.skip(f"Falta {DATA_PATH}")
    rows = [json.loads(line) for line in DATA_PATH.read_text().splitlines() if line.strip()]
    if not rows:
        pytest.skip("records.jsonl está vacío")
    return rows


def _ndvi(r):
    s = r.get("sentinel2")
    return s.get("ndvi_mean") if isinstance(s, dict) else r.get("ndvi_mean")


def _ndmi(r):
    s = r.get("sentinel2")
    return s.get("ndmi_mean") if isinstance(s, dict) else r.get("ndmi_mean")


def test_ndvi_physical_range(records):
    bad = [(r.get("paddock"), _ndvi(r))
           for r in records
           if _ndvi(r) is not None and not (-1 <= _ndvi(r) <= 1)]
    assert not bad, f"NDVI fuera de [-1,1]: {bad[:5]}"


def test_ndmi_physical_range(records):
    bad = [(r.get("paddock"), _ndmi(r))
           for r in records
           if _ndmi(r) is not None and not (-1 <= _ndmi(r) <= 1)]
    assert not bad, f"NDMI fuera de [-1,1]: {bad[:5]}"


def test_mock_records_are_plausible(records):
    """Con records mock, al menos detectamos bugs burdos de agregación."""
    vals = [_ndvi(r) for r in records if _ndvi(r) is not None]
    if not vals:
        pytest.skip("No hay valores de NDVI en los records")
    if len(set(round(v, 3) for v in vals)) <= 1:
        pytest.skip("Records mock con NDVI constante; reactivar con datos reales.")
    assert 0.0 < sum(vals) / len(vals) < 0.95


@pytest.mark.skip(reason="pendiente: records reales con campo 'season'")
def test_dry_season_lower_ndvi_than_rainy(records):
    """En el mismo potrero, NDVI seco < NDVI lluvioso (Guanacaste)."""
    ...


@pytest.mark.skip(reason="pendiente: records reales con campo 'land_cover'")
def test_low_ndvi_for_water_and_bare_soil(records):
    """Agua y suelo desnudo tienen NDVI bajo (< 0.3)."""
    ...
