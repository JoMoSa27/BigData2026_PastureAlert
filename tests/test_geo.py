"""Paddock geometry: catch typos before any API is called."""

import pytest

from pasturealert import geo, service

SQUARE_1HA = [[-84.5200, 10.4700], [-84.51909, 10.4700], [-84.51909, 10.47090], [-84.5200, 10.47090]]


def test_area_of_one_hectare():
    assert geo.area_ha(SQUARE_1HA) == pytest.approx(1.0, rel=0.03)


def test_valid_paddock_has_no_problems():
    assert geo.validate_polygon(SQUARE_1HA) == []


def test_swapped_lat_lon_is_detected():
    swapped = [[lat, lon] for lon, lat in SQUARE_1HA]
    assert any("outside Costa Rica" in p for p in geo.validate_polygon(swapped))


def test_too_small_and_too_few_corners():
    tiny = [[-84.52, 10.47], [-84.51999, 10.47], [-84.51999, 10.47001]]
    assert any("too small" in p for p in geo.validate_polygon(tiny))
    assert geo.validate_polygon(SQUARE_1HA[:2]) == ["needs at least 3 corners"]


def test_example_config_is_valid():
    for p in service.load_paddocks("config/paddocks.geojson"):
        assert geo.validate_polygon(p.polygon) == []
        assert geo.expected_pixels_10m(p.polygon) >= 10
