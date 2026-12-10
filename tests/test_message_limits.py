"""The validator must catch a model that goes beyond what the data supports."""

from pasturealert.message import farm_summary, safe_message, validate
from tests.test_impact import context


def test_rejects_raw_indices():
    ctx = context()
    assert any("technical index" in e for e in validate("NDVI de 0.62 👉 mueva el ganado", ctx))


def test_rejects_invented_numbers():
    ctx = context(rain=20, forecast=10)
    errs = validate("Llovió 95 mm. 👉 Saque el ganado.", ctx)
    assert any("not backed" in e for e in errs)


def test_rejects_grass_claims_without_image():
    ctx = context(reliable=False)
    errs = validate("El pasto está verde. 👉 Pida a su encargado que revise.", ctx)
    assert any("no reliable image" in e for e in errs)


def test_requires_an_action():
    assert any("action" in e for e in validate("Todo bien.", context()))


def test_bad_model_text_falls_back_to_template():
    ctx = context(ndvi=0.3, forecast=0)
    text, errs = safe_message(ctx, "es", model_text="NDVI 0.31, vende las vacas 👉 ya")
    assert errs and "descansar" in text


def test_good_model_text_is_kept():
    ctx = context(rain=20, forecast=10)
    model = "El potrero está bien. Llovió 20 mm. 👉 Puede meter el ganado, máximo 3 días."
    text, errs = safe_message(ctx, "es", model_text=model)
    assert errs == [] and text == model


def test_owner_summary_names_worst_paddock_first():
    a = context(ndvi=0.7)
    b = context(ndvi=0.3, forecast=0)
    b["paddock"] = "Paddock 9"
    s = farm_summary([a, b], "es")
    assert "1 de 2" in s and "Paddock 9" in s
