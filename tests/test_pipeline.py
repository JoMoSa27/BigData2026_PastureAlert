import datetime as dt

from pasturealert import rules, service
from pasturealert.sources import open_meteo, sentinel2
from pasturealert.store import Store


def fake_open_meteo(today):
    days = [today + dt.timedelta(days=i) for i in range(-7, 7)]
    hours, temps, rhs = [], [], []
    for d in days:
        for h in range(24):
            hours.append(f"{d}T{h:02d}:00")
            temps.append(32.0 if d >= today and h == 14 else 24.0)
            rhs.append(70.0)
    return {
        "daily": {
            "time": [str(d) for d in days],
            "precipitation_sum": [2.0] * 7 + [0.0] * 7,
            "temperature_2m_max": [30.0] * 14,
            "et0_fao_evapotranspiration": [4.0] * 14,
        },
        "hourly": {"time": hours, "temperature_2m": temps, "relative_humidity_2m": rhs},
    }


def test_thi_formula():
    # THI = (1.8*30+32) - (0.55-0.0055*70)*(1.8*30-26) = 86 - 0.165*28 = 81.38
    assert round(open_meteo.thi(30, 70), 2) == 81.38


def test_open_meteo_summary():
    today = dt.date(2026, 12, 10)
    s = open_meteo.summarize(fake_open_meteo(today), today=today)
    assert s["rain_7d_mm"] == 14.0
    assert s["forecast_7d_mm"] == 0.0
    assert s["thi_max_next_7d"] > s["thi_max_7d"]


def test_sentinel_latest_and_delta():
    rows = [
        {
            "date": "2026-11-20",
            "ndvi_mean": 0.50,
            "ndmi_mean": 0.1,
            "valid_pixels": 200,
            "valid_pixels_pct": 90,
            "pixels_in_paddock": 220,
        },
        {
            "date": "2026-12-02",
            "ndvi_mean": 0.45,
            "ndmi_mean": 0.1,
            "valid_pixels": 20,
            "valid_pixels_pct": 9,
            "pixels_in_paddock": 220,
        },
        {
            "date": "2026-12-05",
            "ndvi_mean": 0.38,
            "ndmi_mean": 0.0,
            "valid_pixels": 210,
            "valid_pixels_pct": 95,
            "pixels_in_paddock": 220,
        },
    ]
    out = sentinel2.latest(rows)
    assert out["image_date"] == "2026-12-05" and out["reliable"]
    assert out["ndvi_delta_15d"] == -0.12  # cloudy 12-02 is skipped


def test_sentinel_all_cloudy_is_unreliable():
    rows = [
        {
            "date": "2026-12-05",
            "ndvi_mean": None,
            "ndmi_mean": None,
            "valid_pixels": 0,
            "valid_pixels_pct": 0,
            "pixels_in_paddock": 220,
        }
    ]
    assert sentinel2.latest(rows)["reliable"] is False


def test_rules():
    rec = {"sentinel2": {"reliable": True, "ndvi_mean": 0.31}, "weather": {"forecast_7d_mm": 4, "thi_max_next_7d": 70}}
    assert rules.decide(rec, 3)["level"] == "red"
    rec["weather"]["forecast_7d_mm"] = 40
    assert rules.decide(rec, 3)["level"] == "yellow"
    rec["sentinel2"]["reliable"] = False
    assert rules.decide(rec, 3)["grass"] == "grey"
    rec["weather"]["thi_max_next_7d"] = 85
    assert rules.decide(rec, 3)["level"] == "red"


def test_cache_on_demand_and_fallback(tmp_path, monkeypatch):
    calls = {"n": 0}

    def ok(p):
        calls["n"] += 1
        return {"value": calls["n"]}

    def boom(p):
        raise RuntimeError("API down")

    store = Store(tmp_path / "t.sqlite")
    p = service.Paddock("1", "P1", [[-84.52, 10.47], [-84.51, 10.47], [-84.51, 10.46], [-84.52, 10.46]])
    src = service.Source("x", ok, dt.timedelta(hours=1))
    assert service.get_source(store, p, src)["value"] == 1
    assert service.get_source(store, p, src)["_cache"]["hit"] is True  # fresh -> cached
    assert service.get_source(store, p, src, force=True)["value"] == 2  # forced -> fetch
    bad = service.Source("x", boom, dt.timedelta(hours=1))
    out = service.get_source(store, p, bad, force=True)
    assert out["value"] == 2 and out["_cache"]["stale"] is True  # API down -> last good value


def test_load_paddocks():
    # The file holds the real paddocks (contract C1), so check structure, not a fixed count.
    ps = service.load_paddocks("config/paddocks.geojson")
    assert ps and len({p.id for p in ps}) == len(ps)
    assert all(len(p.polygon) >= 3 for p in ps)


def test_heat_uses_mean_thi_when_present():
    # The hourly maximum of a week is ~5 units above the mean; the 72/80 levels apply to the mean.
    rec = {
        "sentinel2": {"reliable": True, "ndvi_mean": 0.6},
        "weather": {"thi_max_next_7d": 83, "thi_mean_next_7d": 77},
    }
    assert rules.decide(rec, 2)["heat"] == "yellow"
    rec["weather"]["thi_mean_next_7d"] = None  # older records without the mean: fall back to the maximum
    assert rules.decide(rec, 2)["heat"] == "red"
