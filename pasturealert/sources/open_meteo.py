"""Open-Meteo weather for a paddock (zone scale).

Open-Meteo is a free HTTP API (no key for non-commercial use):
https://open-meteo.com/en/docs

The grid is several kilometres wide, so every value here is labelled
scale="zone": it describes the area around the farm, not the paddock.
"""

from __future__ import annotations

import datetime as dt

import requests

URL = "https://api.open-meteo.com/v1/forecast"
# Historical weather (reanalysis), same variable names: https://open-meteo.com/en/docs/historical-weather-api
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def thi(temp_c: float, rh_pct: float) -> float:
    """Temperature-humidity index for cattle.

    THI = (1.8T + 32) - (0.55 - 0.0055*RH)(1.8T - 26)
    Source: Ruiz-Jaramillo et al. 2019, Agronomía Mesoamericana 30(3).
    """
    return (1.8 * temp_c + 32) - (0.55 - 0.0055 * rh_pct) * (1.8 * temp_c - 26)


def fetch_raw(lat: float, lon: float, timeout: int = 30) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m",
        "daily": "precipitation_sum,temperature_2m_max,et0_fao_evapotranspiration",
        "past_days": 7,
        "forecast_days": 7,
        "timezone": "America/Costa_Rica",
    }
    r = requests.get(URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def summarize(raw: dict, today: dt.date | None = None) -> dict:
    """Turn the API answer into the numbers the rules and the model use."""
    today = today or dt.date.today()
    days = [dt.date.fromisoformat(d) for d in raw["daily"]["time"]]
    rain = raw["daily"]["precipitation_sum"]
    et0 = raw["daily"]["et0_fao_evapotranspiration"]

    past = [i for i, d in enumerate(days) if d < today]
    future = [i for i, d in enumerate(days) if d >= today]

    def total(values, idx):
        vals = [values[i] for i in idx if values[i] is not None]
        return round(sum(vals), 1) if vals else None

    # daily maximum THI over the next 7 days, from hourly temperature and humidity
    hours = raw["hourly"]["time"]
    temps = raw["hourly"]["temperature_2m"]
    rhs = raw["hourly"]["relative_humidity_2m"]
    thi_future = [
        thi(t, h)
        for ts, t, h in zip(hours, temps, rhs, strict=True)
        if t is not None and h is not None and dt.date.fromisoformat(ts[:10]) >= today
    ]
    thi_past = [
        thi(t, h)
        for ts, t, h in zip(hours, temps, rhs, strict=True)
        if t is not None and h is not None and dt.date.fromisoformat(ts[:10]) < today
    ]

    return {
        "rain_7d_mm": total(rain, past),
        "forecast_7d_mm": total(rain, future),
        "et0_7d_mm": total(et0, past),
        "thi_max_7d": round(max(thi_past), 1) if thi_past else None,
        "thi_max_next_7d": round(max(thi_future), 1) if thi_future else None,
        # Mean of the hourly THI: what rules.py compares with the 72/80 levels. The hourly
        # maximum of a week passes 80 almost every week in Guanacaste, so it cannot separate weeks.
        "thi_mean_next_7d": round(sum(thi_future) / len(thi_future), 1) if thi_future else None,
    }


def fetch(lat: float, lon: float) -> dict:
    out = summarize(fetch_raw(lat, lon))
    out["_meta"] = {"source": "open-meteo", "scale": "zone", "url": URL}
    return out


def fetch_archive(lat: float, lon: float, start: dt.date, end: dt.date, timeout: int = 60) -> dict:
    """Past weather for a date range, used to build the training history."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": str(start),
        "end_date": str(end),
        "hourly": "temperature_2m,relative_humidity_2m",
        "daily": "precipitation_sum,temperature_2m_max,et0_fao_evapotranspiration",
        "timezone": "America/Costa_Rica",
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def summarize_window(raw: dict, day: dt.date) -> dict:
    """Weather around one past date, as if it were 'today'.

    The 7 days after `day` are observed rain, used in place of the forecast
    the farmer would have seen. The record marks this with forecast_is_observed=True.
    """
    lo, hi = day - dt.timedelta(days=7), day + dt.timedelta(days=7)
    hourly = raw["hourly"]
    hkeep = [i for i, ts in enumerate(hourly["time"]) if lo <= dt.date.fromisoformat(ts[:10]) < hi]
    window = {
        "daily": {k: v for k, v in raw["daily"].items()},
        "hourly": {k: [hourly[k][i] for i in hkeep] for k in hourly},
    }
    days = [dt.date.fromisoformat(d) for d in window["daily"]["time"]]
    keep = [i for i, d in enumerate(days) if lo <= d < hi]
    for k in window["daily"]:
        window["daily"][k] = [window["daily"][k][i] for i in keep]
    out = summarize(window, today=day)
    out["forecast_is_observed"] = True
    return out
