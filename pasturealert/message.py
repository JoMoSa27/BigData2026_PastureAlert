"""Farmer messages in plain language, plus a validator.

The template writer is the safe baseline. When the fine-tuned Qwen3 writes
the message instead, its output must pass validate(); if it does not, the
template message is sent. This keeps the model inside the limits:
- no raw indices (NDVI, NDMI, THI) or decimals the farmer cannot use,
- every number must come from the data or from a cited rule,
- no statement about the grass when there is no reliable image,
- always one concrete action, and a short message.
"""

from __future__ import annotations

import re

ACTIONS = {
    "es": {
        "rest": "Saque el ganado y deje descansar el potrero de 35 a 60 días (guía INTA 2022).",
        "short": "Puede usarlo unos días más, máximo 3 días seguidos (guía INTA 2022).",
        "graze": "Buen potrero para meter el ganado, máximo 3 días seguidos (guía INTA 2022).",
        "heat": "Asegure sombra y agua, y mueva el ganado en horas frescas.",
        "check": "Pida a su encargado que revise el potrero a pie y le cuente cómo está.",
    },
    "en": {
        "rest": "Move the cattle out and rest the paddock for 35 to 60 days (INTA 2022 guide).",
        "short": "You can use it a few more days, at most 3 days in a row (INTA 2022 guide).",
        "graze": "Good paddock to graze, at most 3 days in a row (INTA 2022 guide).",
        "heat": "Make sure there is shade and water, and move the cattle in cool hours.",
        "check": "Ask your farm worker to walk the paddock and tell you how it looks.",
    },
}

TEXT = {
    "es": {
        "grass": {
            "green": "El pasto está verde y en buen estado.",
            "yellow": "El pasto está seco, pero viene lluvia.",
            "red": "El pasto está seco y no viene suficiente lluvia.",
            "grey": "Esta semana no pude ver el pasto por las nubes.",
        },
        "trend": {"down": "Viene bajando en las últimas semanas.", "up": "Viene mejorando.", "flat": ""},
        "heat": {"yellow": "Hará calor fuerte para el ganado.", "red": "Hará calor muy fuerte para el ganado."},
        "rain": "Llovió {rain} mm esta semana y se esperan {fc} mm en los próximos 7 días.",
        "rain_none": "No llovió esta semana y se esperan {fc} mm en los próximos 7 días.",
        "age": "Imagen de hace {age} días.",
        "status": {"red": "🔴 Necesita atención", "yellow": "🟡 Atención", "green": "🟢 Bien", "grey": "⚪ Sin imagen"},
        "summary_ok": "Todos los potreros están bien.",
        "summary_n": "{n} de {total} potreros necesitan atención. Empiece por {first}.",
        "summary_grey": "{n} potrero(s) sin imagen clara.",
    },
    "en": {
        "grass": {
            "green": "The grass is green and in good shape.",
            "yellow": "The grass is dry, but rain is coming.",
            "red": "The grass is dry and not enough rain is coming.",
            "grey": "I could not see the grass this week because of clouds.",
        },
        "trend": {"down": "It has been getting worse in recent weeks.", "up": "It is improving.", "flat": ""},
        "heat": {
            "yellow": "Strong heat is coming for the cattle.",
            "red": "Very strong heat is coming for the cattle.",
        },
        "rain": "It rained {rain} mm this week and {fc} mm are expected in the next 7 days.",
        "rain_none": "No rain this week; {fc} mm are expected in the next 7 days.",
        "age": "Image from {age} days ago.",
        "status": {"red": "🔴 Needs attention", "yellow": "🟡 Caution", "green": "🟢 Good", "grey": "⚪ No image"},
        "summary_ok": "All paddocks are fine.",
        "summary_n": "{n} of {total} paddocks need attention. Start with {first}.",
        "summary_grey": "{n} paddock(s) without a clear image.",
    },
}

TREND_STEP = 0.05  # team decision: NDVI change smaller than this is "flat"


def _num(x) -> str:
    return str(int(round(x))) if x is not None else "?"


def _actions(dec: dict) -> list[str]:
    keys = {"red": ["rest"], "yellow": ["short"], "green": ["graze"], "grey": ["check"]}[dec["grass"]]
    if dec.get("heat") in ("yellow", "red"):
        keys.append("heat")
    return keys


def paddock_message(ctx: dict, lang: str = "es") -> str:
    """ctx is the output of service.model_context()."""
    t, dec = TEXT[lang], ctx["rule_decision"]
    lines = [f"{t['status'][dec['level']]} · {ctx['paddock']}", t["grass"][dec["grass"]]]
    d = ctx.get("ndvi_delta_15d")
    if dec["grass"] != "grey" and d is not None:
        trend = "down" if d <= -TREND_STEP else "up" if d >= TREND_STEP else "flat"
        if t["trend"][trend]:
            lines.append(t["trend"][trend])
    if dec.get("heat") in ("yellow", "red"):
        lines.append(t["heat"][dec["heat"]])
    if ctx.get("rain_7d_mm") is not None and ctx.get("forecast_7d_mm") is not None:
        rain, fc = _num(ctx["rain_7d_mm"]), _num(ctx["forecast_7d_mm"])
        lines.append((t["rain_none"] if rain == "0" else t["rain"]).format(rain=rain, fc=fc))
    lines += ["👉 " + ACTIONS[lang][k] for k in _actions(dec)]
    if ctx.get("image_age_days") is not None and dec["grass"] != "grey":
        lines.append(t["age"].format(age=ctx["image_age_days"]))
    return "\n".join(lines)


def farm_summary(contexts: list[dict], lang: str = "es") -> str:
    """Owner view: one short paragraph for the whole farm, worst paddock first."""
    t = TEXT[lang]
    order = {"red": 0, "yellow": 1, "grey": 2, "green": 3}
    ranked = sorted(contexts, key=lambda c: order[c["rule_decision"]["level"]])
    bad = [c for c in ranked if c["rule_decision"]["level"] in ("red", "yellow")]
    grey = [c for c in ranked if c["rule_decision"]["level"] == "grey"]
    parts = (
        [t["summary_n"].format(n=len(bad), total=len(contexts), first=bad[0]["paddock"])] if bad else [t["summary_ok"]]
    )
    if grey:
        parts.append(t["summary_grey"].format(n=len(grey)))
    return " ".join(parts)


# ---------------------------------------------------------------- validator

FORBIDDEN = re.compile(r"\b(NDVI|NDMI|THI|EVI|índice|index|reflectancia|reflectance)\b", re.IGNORECASE)
DECIMAL = re.compile(r"\b\d+[.,]\d+\b")
NUMBER = re.compile(r"\b\d+\b")
GRASS_CLAIMS = {
    "es": ["buen estado", "seco", "verde", "bajando", "mejorando"],
    "en": ["good shape", "dry", "green", "worse", "improving"],
}
MAX_CHARS = 700


def allowed_numbers(ctx: dict, lang: str) -> set[str]:
    nums = set()
    for key in ("rain_7d_mm", "forecast_7d_mm"):
        if ctx.get(key) is not None:
            nums.add(_num(ctx[key]))
    if ctx.get("image_age_days") is not None:
        nums.add(str(ctx["image_age_days"]))
    nums |= set(NUMBER.findall(ctx.get("paddock", "")))
    nums |= {"7"}  # forecast window
    for a in ACTIONS[lang].values():  # numbers inside cited rules (35, 60, 3, 2022)
        nums |= set(NUMBER.findall(a))
    return nums


def validate(message: str, ctx: dict, lang: str = "es") -> list[str]:
    """Return the list of broken limits; an empty list means the message can be sent."""
    errors = []
    if len(message) > MAX_CHARS:
        errors.append(f"too long ({len(message)} > {MAX_CHARS} characters)")
    if FORBIDDEN.search(message):
        errors.append("mentions a technical index the farmer does not use")
    if DECIMAL.search(message):
        errors.append("contains decimal numbers (raw values)")
    extra = set(NUMBER.findall(message)) - allowed_numbers(ctx, lang)
    if extra:
        errors.append(f"numbers not backed by the data or a cited rule: {sorted(extra)}")
    dec = ctx["rule_decision"]
    if dec["grass"] == "grey":
        low = message.lower()
        if any(w in low for w in GRASS_CLAIMS[lang]):
            errors.append("describes the grass although there is no reliable image")
    if "👉" not in message:
        errors.append("no concrete action")
    return errors


def safe_message(ctx: dict, lang: str = "es", model_text: str | None = None) -> tuple[str, list[str]]:
    """Use the model's text if it passes validate(); otherwise fall back to the template."""
    if model_text:
        errs = validate(model_text, ctx, lang)
        if not errs:
            return model_text, []
        return paddock_message(ctx, lang), errs
    return paddock_message(ctx, lang), []
