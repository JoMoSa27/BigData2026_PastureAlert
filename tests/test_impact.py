"""Impact tests: do the numbers actually change the analysis in the right direction?

Each test changes ONE input and checks that the decision and the message
react the way the rules say they should. If someone edits a threshold or a
rule and breaks the logic, these tests fail.
"""

import itertools

import pytest

from pasturealert import rules
from pasturealert.message import paddock_message, validate

SEVERITY = {"green": 0, "grey": 1, "yellow": 2, "red": 3}


def record(ndvi=0.6, forecast=10, thi=70, reliable=True):
    """Smallest record that rules.decide() needs."""
    return {
        "sentinel2": {"reliable": reliable, "ndvi_mean": ndvi},
        "weather": {"forecast_7d_mm": forecast, "thi_max_next_7d": thi},
    }


def context(ndvi=0.6, forecast=10, thi=70, rain=20, reliable=True, delta=0.0, age=3):
    """What service.model_context() returns, built by hand for tests."""
    rec = record(ndvi, forecast, thi, reliable)
    return {
        "paddock": "Paddock 3",
        "image_date": "2026-12-07",
        "image_age_days": age,
        "ndvi_mean": ndvi if reliable else None,
        "ndvi_delta_15d": delta if reliable else None,
        "ndmi_mean": None,
        "valid_pixels_pct": 90 if reliable else 5,
        "rain_7d_mm": rain,
        "forecast_7d_mm": forecast,
        "thi_max_next_7d": thi,
        "rule_decision": rules.decide(rec, age),
    }


# --- 1. Lower greenness can never make the paddock look better ----------------
@pytest.mark.parametrize("forecast,thi", list(itertools.product([0, 10, 40], [65, 75, 85])))
def test_lower_ndvi_never_improves(forecast, thi):
    levels = [SEVERITY[rules.decide(record(n, forecast, thi), 3)["level"]] for n in (0.8, 0.6, 0.45, 0.39, 0.2)]
    assert levels == sorted(levels), levels


# --- 2. More forecast rain can never make it worse ----------------------------
@pytest.mark.parametrize("ndvi,thi", list(itertools.product([0.2, 0.39, 0.6], [65, 75, 85])))
def test_more_rain_never_worsens(ndvi, thi):
    levels = [SEVERITY[rules.decide(record(ndvi, f, thi), 3)["level"]] for f in (0, 10, 24, 25, 60)]
    assert levels == sorted(levels, reverse=True), levels


# --- 3. More heat can never make it better ------------------------------------
@pytest.mark.parametrize("ndvi,forecast", list(itertools.product([0.2, 0.6], [0, 40])))
def test_more_heat_never_improves(ndvi, forecast):
    levels = [SEVERITY[rules.decide(record(ndvi, forecast, t), 3)["level"]] for t in (60, 71, 72, 79, 80, 90)]
    assert levels == sorted(levels), levels


# --- 4. Thresholds sit exactly where the sources put them ---------------------
def test_thresholds_match_sources():
    assert rules.decide(record(thi=71.9), 3)["heat"] == "green"
    assert rules.decide(record(thi=72), 3)["heat"] == "yellow"  # Ruiz-Jaramillo et al. 2019
    assert rules.decide(record(thi=80), 3)["heat"] == "red"  # Ruiz-Jaramillo et al. 2019
    assert rules.decide(record(ndvi=0.40), 3)["grass"] == "green"
    assert rules.decide(record(ndvi=0.399, forecast=0), 3)["grass"] == "red"  # pitch example rule


# --- 5. Old or cloudy images block grass claims --------------------------------
def test_old_image_is_grey():
    assert rules.decide(record(), 16)["grass"] == "grey"
    assert rules.decide(record(), 15)["grass"] == "green"
    assert rules.decide(record(reliable=False), 3)["grass"] == "grey"


# --- 6. The message reports the real numbers ----------------------------------
def test_message_carries_the_real_rain():
    msg = paddock_message(context(rain=37.6, forecast=4.2), "es")
    assert "38 mm" in msg and "4 mm" in msg


def test_message_changes_when_the_paddock_changes():
    good = paddock_message(context(ndvi=0.7), "es")
    bad = paddock_message(context(ndvi=0.3, forecast=0), "es")
    assert good != bad
    assert "descansar" in bad and "descansar" not in good


# --- 7. Every generated message stays inside the limits -----------------------
@pytest.mark.parametrize("lang", ["es", "en"])
@pytest.mark.parametrize(
    "ndvi,forecast,thi,reliable,delta",
    [
        (0.7, 10, 65, True, 0.08),
        (0.3, 0, 85, True, -0.12),
        (0.3, 40, 75, True, 0.0),
        (0.6, 5, 90, False, 0.0),
        (0.45, 12, 70, True, -0.06),
    ],
)
def test_template_messages_pass_validator(lang, ndvi, forecast, thi, reliable, delta):
    ctx = context(ndvi, forecast, thi, reliable=reliable, delta=delta)
    assert validate(paddock_message(ctx, lang), ctx, lang) == []
