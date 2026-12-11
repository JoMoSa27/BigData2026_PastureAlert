"""Collect every source for a paddock, on demand or on a schedule.

- On demand: get_record() uses the cached value if it is younger than the
  source's TTL, otherwise it fetches again.
- On a schedule: refresh_all() forces a fetch for every paddock; the
  scheduler (pasturealert.scheduler) calls it every N hours.

New sources are added to SOURCES with a fetch function and a TTL.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import geo, rules
from .store import Store


@dataclass
class Paddock:
    id: str
    name: str
    polygon: list[list[float]]  # [[lon, lat], ...] as in GeoJSON

    @property
    def centroid(self) -> tuple[float, float]:
        lons = [p[0] for p in self.polygon]
        lats = [p[1] for p in self.polygon]
        return sum(lats) / len(lats), sum(lons) / len(lons)  # (lat, lon)


@dataclass
class Source:
    name: str
    fetch: Callable[[Paddock], dict]
    ttl: dt.timedelta


def _weather(p: Paddock) -> dict:
    from .sources import open_meteo

    lat, lon = p.centroid
    return open_meteo.fetch(lat, lon)


def _sentinel2(p: Paddock) -> dict:
    from .sources import sentinel2

    return sentinel2.fetch(p.polygon)


SOURCES: dict[str, Source] = {
    "weather": Source("weather", _weather, dt.timedelta(hours=3)),
    "sentinel2": Source("sentinel2", _sentinel2, dt.timedelta(hours=12)),
}


def load_paddocks(path: str | Path = "config/paddocks.geojson", strict: bool = True) -> list[Paddock]:
    """Read paddock polygons. With strict=True an invalid polygon raises ValueError."""
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for f in gj["features"]:
        ring = f["geometry"]["coordinates"][0]
        if ring[0] == ring[-1]:
            ring = ring[:-1]
        props = f.get("properties", {})
        problems = geo.validate_polygon(ring)
        if problems and strict:
            raise ValueError(f"paddock {props.get('id')}: " + "; ".join(problems))
        out.append(Paddock(str(props.get("id")), props.get("name", str(props.get("id"))), ring))
    return out


def get_source(store: Store, p: Paddock, src: Source, force: bool = False) -> dict:
    cached, when = store.latest(p.id, src.name)
    fresh = when is not None and dt.datetime.now(dt.timezone.utc) - when < src.ttl
    if cached is not None and fresh and not force:
        cached["_cache"] = {"hit": True, "fetched_at": when.isoformat()}
        return cached
    try:
        data = src.fetch(p)
        store.save(p.id, src.name, data)
        data["_cache"] = {"hit": False, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        return data
    except Exception as e:  # keep the last good value if the API fails
        store.save(p.id, src.name, None, error=f"{type(e).__name__}: {e}")
        if cached is not None:
            cached["_cache"] = {"hit": True, "stale": True, "fetched_at": when.isoformat(), "error": str(e)}
            return cached
        return {"_error": str(e)}


def get_record(store: Store, p: Paddock, force: bool = False) -> dict:
    rec = {"paddock_id": p.id, "paddock": p.name, "centroid_latlon": p.centroid}
    for name, src in SOURCES.items():
        rec[name] = get_source(store, p, src, force=force)
    img = rec.get("sentinel2", {}).get("image_date")
    age = (dt.date.today() - dt.date.fromisoformat(img)).days if img else None
    rec["image_age_days"] = age
    rec["decision"] = rules.decide(rec, age)
    return rec


def refresh_all(store: Store, paddocks: list[Paddock]) -> list[dict]:
    return [get_record(store, p, force=True) for p in paddocks]


def model_context(rec: dict) -> dict:
    """The compact record the language model receives (no raw series, no cache info)."""
    s2, wx = rec.get("sentinel2", {}), rec.get("weather", {})
    return {
        "paddock": rec["paddock"],
        "image_date": s2.get("image_date"),
        "image_age_days": rec.get("image_age_days"),
        "ndvi_mean": s2.get("ndvi_mean"),
        "ndvi_delta_15d": s2.get("ndvi_delta_15d"),
        "ndmi_mean": s2.get("ndmi_mean"),
        "valid_pixels_pct": s2.get("valid_pixels_pct"),
        "rain_7d_mm": wx.get("rain_7d_mm"),
        "forecast_7d_mm": wx.get("forecast_7d_mm"),
        "thi_max_next_7d": wx.get("thi_max_next_7d"),
        "thi_mean_next_7d": wx.get("thi_mean_next_7d"),  # used by rules.py; not part of the model context
        "rule_decision": rec["decision"],
    }
