"""The Telegram-bot answer path (pasturealert/bot_like.py) without any model running: the rules answer."""

from pasturealert import bot_like

REC = {
    "paddock": "GTE-01",
    "date": "2026-02-10",  # dry season
    "ndvi_mean": 0.28,
    "ndvi_delta_15d": -0.05,
    "thi_mean_next_7d": 80.5,
    "thi_max_next_7d": 85.0,
    "forecast_7d_mm": 3,
}


def test_fixed_texts_need_no_model():
    assert bot_like.answer("Hola", REC, "es", None, None)["route"] == "fixed"
    assert "veterinario" in bot_like.answer("Mi vaca tiene fiebre", REC, "es", None, None)["answer"]
    assert bot_like.answer("¿Qué es el NDVI?", REC, "es", None, None)["route"] == "fixed"


def test_short_question_without_model_gives_the_rule_level_and_action():
    r = bot_like.answer("¿Qué hago?", REC, "es", None, None)
    assert r["route"] == "tuned" and r["origin"] == "rules"
    assert "Pasto (NDVI 0,28): crítico." in r["answer"]  # dry season: critical below 0.30
    assert "no pastorear" in r["answer"]


def test_value_in_question_uses_the_rule():
    r = bot_like.answer("¿Y si el NDVI fuera 0,45?", REC, "es", None, None)
    assert r["route"] == "value" and "bien" in r["answer"]  # dry season: good from 0.43


def test_validator_rejects_a_wrong_level_and_new_numbers():
    row = {"rule": "thi", "value": 76, "v": "76", "level": 1}
    _, errs = bot_like.check_tuned("Crítico. Umbrales: ... Qué hacer: Dar 40 litros de agua.", row, "es")
    assert any("level" in e for e in errs) and any("numbers" in e for e in errs)
    action, errs = bot_like.check_tuned(
        "Merece atención. Umbrales: bien < 72. Qué hacer: Calor que molesta al ganado: asegurar sombra y agua de "
        "sobra; pastorear temprano en la mañana y al final de la tarde.",
        row,
        "es",
    )
    assert errs == [] and action.startswith("Calor que molesta")


def test_open_question_without_base_model_falls_back_to_the_rule_text():
    r = bot_like.answer("¿Cuántos días debo dejar descansar el potrero?", REC, "es", None, None)
    assert r["route"] == "conversa" and "35" in r["answer"]
