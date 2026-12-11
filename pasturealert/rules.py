"""Business rules that decide the alert before the language model writes the message.

Each threshold carries its source. Values marked "team" are project decisions,
and NDVI_ALARM is the example rule from the team pitch until it is replaced by
per-paddock percentiles.
"""

from __future__ import annotations

THRESHOLDS = {
    "ndvi_alarm": 0.40,  # team pitch example rule ("alarm if NDVI below 0.40")
    "rain_rescue_mm": 25,  # team placeholder
    "thi_moderate": 72,  # Ruiz-Jaramillo et al. 2019: 72-79 moderate stress
    "thi_severe": 80,  # Ruiz-Jaramillo et al. 2019: 80-89 severe
    "max_image_age_days": 15,  # team decision
}


def decide(rec: dict, image_age_days: int | None, t: dict = THRESHOLDS) -> dict:
    reasons = []
    sat = rec.get("sentinel2", {})
    wx = rec.get("weather", {})
    # Heat stress uses the MEAN hourly THI of the next 7 days (team decision, 2026-12-11).
    # With the hourly maximum, 86% of the real records were "severe" and no paddock was ever green:
    # the hottest hour of a Guanacaste week is almost always above 80. Older records without the
    # mean fall back to the maximum.
    thi = wx.get("thi_mean_next_7d")
    if thi is None:
        thi = wx.get("thi_max_next_7d")

    if thi is not None and thi >= t["thi_severe"]:
        heat = "red"
        reasons.append(f"mean THI {thi} >= {t['thi_severe']} (severe heat stress)")
    elif thi is not None and thi >= t["thi_moderate"]:
        heat = "yellow"
        reasons.append(f"mean THI {thi} >= {t['thi_moderate']} (moderate heat stress)")
    else:
        heat = "green"

    if not sat.get("reliable") or image_age_days is None or image_age_days > t["max_image_age_days"]:
        grass = "grey"
        reasons.append("no reliable satellite image (clouds or image too old)")
    elif sat["ndvi_mean"] < t["ndvi_alarm"]:
        fc = wx.get("forecast_7d_mm") or 0
        grass = "yellow" if fc >= t["rain_rescue_mm"] else "red"
        reasons.append(f"NDVI {sat['ndvi_mean']} < {t['ndvi_alarm']}, forecast rain {fc} mm")
    else:
        grass = "green"

    order = {"red": 3, "yellow": 2, "grey": 1, "green": 0}
    level = max([grass, heat], key=lambda x: order[x])
    return {"level": level, "grass": grass, "heat": heat, "alarm": level == "red", "reasons": reasons}
