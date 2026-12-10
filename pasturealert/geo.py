"""Paddock geometry checks.

Limits used here are project decisions, documented in docs/PIPELINE.md.
"""

from __future__ import annotations

import math

# Rough bounding box of Costa Rica's land area (lon/lat), used to catch
# swapped coordinates or typos. Islands such as Isla del Coco are outside it.
CR_BBOX = (-86.0, 8.0, -82.5, 11.3)

MIN_AREA_HA = 0.1  # smaller than ~10 Sentinel-2 pixels (10 m) is not measurable
MAX_AREA_HA = 500.0  # larger than a paddock; probably a whole farm or a mistake
PIXEL_10M_HA = 0.01  # one 10 m x 10 m pixel


def area_ha(ring_lonlat: list[list[float]]) -> float:
    """Planar area on a local equirectangular projection. Accurate enough for paddocks."""
    if len(ring_lonlat) < 3:
        return 0.0
    r = 6_371_000.0
    lat0 = math.radians(sum(p[1] for p in ring_lonlat) / len(ring_lonlat))
    xy = [(math.radians(lon) * r * math.cos(lat0), math.radians(lat) * r) for lon, lat in ring_lonlat]
    s = 0.0
    for i in range(len(xy)):
        x1, y1 = xy[i]
        x2, y2 = xy[(i + 1) % len(xy)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2 / 10_000


def validate_polygon(ring_lonlat: list[list[float]]) -> list[str]:
    """Return a list of problems; an empty list means the paddock is usable."""
    problems = []
    ring = list(ring_lonlat)
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 3:
        return ["needs at least 3 corners"]
    lon_min, lat_min, lon_max, lat_max = CR_BBOX
    outside = [p for p in ring if not (lon_min <= p[0] <= lon_max and lat_min <= p[1] <= lat_max)]
    if outside:
        problems.append(f"{len(outside)} corner(s) outside Costa Rica (are latitude and longitude swapped?)")
    a = area_ha(ring)
    if a < MIN_AREA_HA:
        problems.append(f"area {a:.2f} ha is below {MIN_AREA_HA} ha: too small to measure with 10 m pixels")
    if a > MAX_AREA_HA:
        problems.append(f"area {a:.0f} ha is above {MAX_AREA_HA:.0f} ha: split it into paddocks")
    return problems


def expected_pixels_10m(ring_lonlat: list[list[float]]) -> int:
    return int(area_ha(ring_lonlat) / PIXEL_10M_HA)
