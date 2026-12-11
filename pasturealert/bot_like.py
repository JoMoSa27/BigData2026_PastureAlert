"""Answer a farmer's question the way Arturo's Telegram bot does (bot_telegram_local, 11-dic-2026).

The bot does not let the 0.6B model decide or improvise:
  1. fixed texts for greetings, definitions and out-of-scope questions (no model),
  2. a question with a value ("¿y si el NDVI fuera 0,45?"): the rule gives the level, the
     fine-tuned model explains it,
  3. a short question about the paddock: the fine-tuned model (v2) gets the question rewritten
     with the exact template it saw in training, and a validator checks the answer against the
     rule (same level, "Qué hacer:", no new numbers, latin letters, action close to the rule's);
     a rejected answer is replaced by the rule's action,
  4. any other question: the base Qwen3 (no fine-tuning) answers in plain language with the
     rules written as prose in the prompt, and a validator rejects new numbers or advice to
     graze a critical paddock,
  5. a paddock question without data: a fixed text.
Each question goes alone (no history), greedy decoding with repetition penalty 1.1.

The rules below are the ones the fine-tuned model was trained on (the "Umbrales" and "Qué hacer"
of the SFT answers, logs_kabre/sft_es_653825.jsonl and sft_en_653828.jsonl), so the model and the
validator agree. They are NOT pasturealert/rules.py: e.g. NDVI alert 0.43/0.30 in the dry season,
THI critical from 79. The paddock status in the interface still comes from rules.py.
"""

from __future__ import annotations

import difflib
import json
import re
import time
import unicodedata
import urllib.request

from . import chat

LEVEL_WORDS = {"es": ("Bien", "Merece atención", "Crítico"), "en": ("Good", "Needs attention", "Critical")}
LEVEL_LOWER = {"es": ("bien", "merece atención", "crítico"), "en": ("good", "needs attention", "critical")}
SFT_SYSTEM = {
    "es": "Eres el módulo técnico de PastureAlert para potreros de Guanacaste, Costa Rica. Clasificas índices de "
    "vegetación, lluvia, calor y datos de manejo como Bien, Merece atención o Crítico según reglas sacadas de la "
    "literatura científica, das una acción concreta y citas la fuente. Si no hay consenso o no hay dato confiable, lo dices.",
    "en": "You are the technical module of PastureAlert for paddocks in Guanacaste, Costa Rica. You classify vegetation "
    "indices, rain, heat and management data as Good, Needs attention or Critical according to rules taken from the "
    "scientific literature, give one concrete action and cite the source. If there is no consensus or no reliable data, "
    "you say so.",
}
WHAT_TO_DO = {"es": "Qué hacer:", "en": "What to do:"}
STOP = {"es": ["Fuentes"], "en": ["Sources"]}
MONTHS = {
    "es": "enero febrero marzo abril mayo junio julio agosto setiembre octubre noviembre diciembre".split(),
    "en": "January February March April May June July August September October November December".split(),
}


def num(v: float, lang: str, nd: int = 2) -> str:
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else str(round(v))
    return s.replace(".", ",") if lang == "es" else s


def dry_season(date: str) -> bool:
    return int(date[5:7]) in (12, 1, 2, 3, 4)  # Guanacaste: dry December to April


# ---------- The rules the model was trained on ----------
# level(v) -> 0 good, 1 needs attention, 2 critical
RULES = {
    "ndvi_dry": {
        "level": lambda v: 0 if v >= 0.43 else 1 if v >= 0.3 else 2,
        "name": {"es": "el pasto en época seca (NDVI)", "en": "the grass in the dry season (NDVI)"},
        "prose": {
            "es": "Está bien si el NDVI es 0,43 o más; merece atención entre 0,3 y 0,43; crítico si es menor de 0,3.",
            "en": "It is good if NDVI is 0.43 or more; needs attention between 0.3 and 0.43; critical if it is below 0.3.",
        },
        "numbers": {"0.43", "0.3"},
        "action": {
            "es": [
                "Pasto aceptable para la época seca: pastorear con carga baja y sin pasar del residuo mínimo.",
                "Poco pasto verde: bajar la carga o suplementar (heno, ensilaje, bancos forrajeros) y alargar el descanso.",
                "Casi sin pasto verde: no pastorear este potrero; alimentar con forraje conservado hasta que vuelvan las lluvias.",
            ],
            "en": [
                "Acceptable grass for the dry season: graze at a low stocking rate and do not go below the minimum residue.",
                "Little green grass: lower the stocking rate or supplement (hay, silage, fodder banks) and lengthen the rest.",
                "Almost no green grass: do not graze this paddock; feed conserved forage until the rains return.",
            ],
        },
        "ask": {
            "es": "Estamos en {month}, en plena seca. El potrero tiene NDVI de {v}. ¿Cómo está?",
            "en": "Is an NDVI of {v} in {month} in Guanacaste a concern?",
        },
        "label": {"es": "Pasto (NDVI {v})", "en": "Grass (NDVI {v})"},
    },
    "ndvi_rainy": {
        "level": lambda v: 0 if v >= 0.6 else 1 if v >= 0.4 else 2,
        "name": {"es": "el pasto en época lluviosa (NDVI)", "en": "the grass in the rainy season (NDVI)"},
        "prose": {
            "es": "Está bien si el NDVI es 0,6 o más; merece atención entre 0,4 y 0,6; crítico si es menor de 0,4.",
            "en": "It is good if NDVI is 0.6 or more; needs attention between 0.4 and 0.6; critical if it is below 0.4.",
        },
        "numbers": {"0.6", "0.4"},
        "action": {
            "es": [
                "Pasto con buen vigor: se puede pastorear respetando los días de ocupación y descanso.",
                "Vigor bajo para la época: revisar el potrero a pie, no alargar la ocupación y dar el descanso completo.",
                "Vigor muy bajo en época de lluvias, señal de degradación o sobrepastoreo: sacar el ganado y dejar descansar; revisar malezas y suelo desnudo.",
            ],
            "en": [
                "Grass with good vigour: it can be grazed, keeping to occupation and rest days.",
                "Low vigour for the season: walk the paddock, do not extend occupation and give the full rest period.",
                "Very low vigour in the rainy season, a sign of degradation or overgrazing: remove the cattle and let it rest; check for weeds and bare soil.",
            ],
        },
        "ask": {
            "es": "Un potrero en Guanacaste tiene NDVI de {v} en {month} (época lluviosa). ¿Cómo está?",
            "en": "What does an NDVI of {v} mean in a brachiaria paddock in {month}?",
        },
        "label": {"es": "Pasto (NDVI {v})", "en": "Grass (NDVI {v})"},
    },
    "ndvi_drop": {
        "level": lambda v: 0 if v >= -0.12 else 1 if v >= -0.2 else 2,
        "name": {"es": "la caída del NDVI en 15 días", "en": "the NDVI drop in 15 days"},
        "prose": {
            "es": "Está bien si el NDVI baja menos de 0,12 en 15 días; merece atención si baja entre 0,12 y 0,2; crítico si baja más de 0,2.",
            "en": "It is good if NDVI drops less than 0.12 in 15 days; needs attention if it drops between 0.12 and 0.2; critical if it drops more than 0.2.",
        },
        "numbers": {"0.12", "0.2", "15"},
        "action": {
            "es": [
                "Sin pérdida importante de pasto.",
                "Caída fuerte, típica de un pastoreo o un corte. Si el ganado no estuvo en ese potrero, revisarlo a pie (sequía, plaga, quema).",
                "Caída muy grande: el potrero perdió mucho pasto en dos semanas. Sacar el ganado y revisarlo.",
            ],
            "en": [
                "No important loss of grass.",
                "Sharp drop, typical of grazing or cutting. If the cattle were not in that paddock, walk it (drought, pest, fire).",
                "Very large drop: the paddock lost a lot of grass in two weeks. Remove the cattle and check it.",
            ],
        },
        "ask": {
            "es": "El NDVI del potrero cambió {v} en los últimos 15 días. ¿Qué indica?",
            "en": "Between two clear images about 15 days apart, NDVI changed by {v}. How do I interpret it?",
        },
        "label": {"es": "Cambio del pasto (NDVI {v} en 15 días)", "en": "Grass change (NDVI {v} in 15 days)"},
    },
    "thi": {
        "level": lambda v: 0 if v < 72 else 1 if v < 79 else 2,
        "name": {"es": "el calor para el ganado (THI)", "en": "heat for the cattle (THI)"},
        "prose": {
            "es": "Está bien si el THI es menor de 72; merece atención entre 72 y 79; crítico si es 79 o más.",
            "en": "It is good if THI is below 72; needs attention between 72 and 79; critical if it is 79 or more.",
        },
        "numbers": {"72", "79"},
        "action": {
            "es": [
                "Sin estrés por calor.",
                "Calor que molesta al ganado: asegurar sombra y agua de sobra; pastorear temprano en la mañana y al final de la tarde.",
                "Calor peligroso: dejar el ganado en potreros con sombra y agua, no moverlo ni manejarlo en las horas de más calor; si hay jadeo fuerte, llamar al veterinario.",
            ],
            "en": [
                "No heat stress.",
                "Heat that bothers the cattle: make sure there is shade and plenty of water; graze early in the morning and late in the afternoon.",
                "Dangerous heat: keep the cattle in paddocks with shade and water, do not move or handle them in the hottest hours; if there is heavy panting, call the vet.",
            ],
        },
        # Mean hourly THI of the next 7 days (the value rules.py uses), with the training template.
        "ask": {
            "es": "Pronóstico: THI de {v} esta semana. ¿Cómo afecta al ganado en el potrero?",
            "en": "Forecast: THI of {v} this week. How does it affect the cattle in the paddock?",
        },
        "label": {"es": "Calor (THI promedio {v})", "en": "Heat (mean THI {v})"},
    },
    "rain": {
        "level": lambda v: 0 if v >= 50 else 1,
        "name": {"es": "la lluvia para el rebrote", "en": "rain for regrowth"},
        "prose": {
            "es": "Con 50 mm o más en la semana el pasto empieza a rebrotar; con menos de 50 mm todavía no alcanza.",
            "en": "With 50 mm or more in the week the grass starts to regrow; with less than 50 mm it is not enough yet.",
        },
        "numbers": {"50"},
        "action": {
            "es": [
                "Con esa lluvia el pasto empieza a rebrotar: dejarlo descansar hasta la altura de entrada antes de meter el ganado.",
                "Todavía no llueve lo suficiente para el rebrote: mantener el forraje de reserva.",
                "Todavía no llueve lo suficiente para el rebrote: mantener el forraje de reserva.",
            ],
            "en": [
                "With that rain the grass starts to regrow: let it rest until the entry height before bringing the cattle in.",
                "Not enough rain yet for regrowth: keep using reserve forage.",
                "Not enough rain yet for regrowth: keep using reserve forage.",
            ],
        },
        "ask": {
            "es": "El pronóstico da {v} mm para la semana. ¿Alcanza para el rebrote después de la seca?",
            "en": "The forecast gives {v} mm for the week. Is it enough for regrowth after the dry season?",
        },
        "label": {"es": "Lluvia (pronóstico {v} mm)", "en": "Rain (forecast {v} mm)"},
    },
    "occupation": {
        "level": lambda v: 0 if v <= 3 else 1 if v <= 7 else 2,
        "name": {"es": "los días de ocupación del potrero", "en": "the days the cattle stay in a paddock"},
        "prose": {
            "es": "Está bien hasta 3 días seguidos en el mismo potrero; merece atención de 4 a 7 días; crítico con 8 días o más.",
            "en": "It is good up to 3 days in a row in the same paddock; needs attention from 4 to 7 days; critical with 8 days or more.",
        },
        "numbers": {"3", "4", "7", "8"},
        "action": {
            "es": [
                "Ocupación corta: buen aprovechamiento sin dañar el rebrote.",
                "Aceptable para ganado de carne, pero el ganado empieza a comer el rebrote: mover pronto.",
                "Demasiados días: el ganado come el rebrote. Mover el ganado ya.",
            ],
            "en": [
                "Short occupation: good use without harming regrowth.",
                "Acceptable for beef cattle, but the animals start eating the regrowth: move them soon.",
                "Too many days: the cattle eat the regrowth. Move the cattle now.",
            ],
        },
        "ask": {
            "es": "El ganado lleva {v} días en el mismo potrero. ¿Está bien?",
            "en": "The cattle have been in the same paddock for {v} days. Is that OK?",
        },
        "label": {"es": "Ocupación ({v} días)", "en": "Occupation ({v} days)"},
    },
    "rest": {  # prose only (conversation route)
        "name": {"es": "los días de descanso del potrero", "en": "the paddock's rest days"},
        "prose": {
            "es": "Pastoreo rotacional de gramíneas tropicales. En época seca se recomiendan al menos 35 días de descanso; menos de 28 es crítico. En época lluviosa, al menos 28 días; menos de 21 es crítico.",
            "en": "Rotational grazing of tropical grasses. In the dry season at least 35 rest days are recommended; less than 28 is critical. In the rainy season, at least 28 days; less than 21 is critical.",
        },
        "numbers": {"35", "28", "21"},
    },
}

# Which rules a conversation question is about (GRUPOS_CONTEXTO in the bot), by keyword.
CONTEXT_GROUPS = [
    (r"descans|rest\b|rotac|rotat|volver|bring back|regres", ["rest"]),
    (r"ocupac|dias en el|days in|cuantos dias|how many days|mover|move", ["occupation", "rest"]),
    (r"lluv|llov|rain|agua|water|rebrot|regrow|seca\b|dry season|invierno|verano", ["rain"]),
    (r"calor|heat|thi|temperatura|sombra|shade|jade|pant", ["thi"]),
    (r"ndvi|pasto|grass|verde|green|forraje|forage|vigor", ["ndvi_dry", "ndvi_rainy"]),
    (r"caida|drop|bajo el|perdi|lost", ["ndvi_drop"]),
]
ABOUT_MY_PADDOCK = r"\b(mi|mis|este|esta|ese|ganado|vacas?|volver|meter|my|this|cattle|cows?|graze|bring)\b"
SHORT_ALERT = (  # _ALERTA_CORTA: short questions about the paddock's current alert
    r"(que (hago|debo hacer|deberia hacer|me recomienda|hacer con)|por que (esta|sale)|"
    r"como (esta|va|anda) (mi|el|este) (potrero|pasto)|como esta\b|puedo meter|meto el ganado|"
    r"puedo pastorear|hace (mucho )?calor|calor para el ganado|va a llover|llovera|"
    r"what (should|do) i do|why is (it|my|the)|how is (my|the|this) (paddock|grass)|can i graze|"
    r"too hot|heat stress|will it rain)"
)
GREETING = r"^\s*(hola|buenas|buenos dias|buenas tardes|buenas noches|saludos|hello|hi|hey|good (morning|afternoon|evening))\b[\s!.,¡¿?]*$"
GLOSSARY = {
    "es": {
        "ndvi": "El NDVI mide qué tan verde y vigoroso está el pasto, a partir de imágenes del satélite Sentinel-2. Va de 0 a 1: más alto es más pasto verde.",
        "ndmi": "El NDMI mide la humedad de las hojas del pasto, a partir de imágenes del satélite Sentinel-2.",
        "thi": "El THI (índice de temperatura y humedad) mide el calor que siente el ganado: junta la temperatura y la humedad del aire.",
        "et0": "La ET0 es el agua que el pasto pierde por evaporación y transpiración en un día; se compara con la lluvia.",
        "spi": "El SPI compara la lluvia de un periodo con lo normal en la zona: negativo es más seco de lo normal.",
        "sentinel": "Sentinel-2 son satélites europeos que fotografían la zona cada 5 días aproximadamente; con sus imágenes se calcula el NDVI.",
    },
    "en": {
        "ndvi": "NDVI measures how green and vigorous the grass is, from Sentinel-2 satellite images. It goes from 0 to 1: higher means more green grass.",
        "ndmi": "NDMI measures the moisture of the grass leaves, from Sentinel-2 satellite images.",
        "thi": "THI (temperature-humidity index) measures the heat the cattle feel: it combines air temperature and humidity.",
        "et0": "ET0 is the water the grass loses by evaporation and transpiration in a day; it is compared with the rain.",
        "spi": "SPI compares the rain of a period with what is normal for the area: negative means drier than normal.",
        "sentinel": "Sentinel-2 are European satellites that photograph the area about every 5 days; NDVI is computed from their images.",
    },
}
SYS_CONVERSA = {
    "es": "Eres PastureAlert, asistente de ganaderos de Guanacaste, Costa Rica. Respondes la pregunta del ganadero de "
    "forma directa, en español sencillo y en 2 o 3 oraciones, hablándole de usted. Usa solo la información que se te da. "
    "Si esa información no alcanza para responder, dilo y recomienda consultar a un técnico. No inventes cifras ni datos "
    "del potrero. Si la pregunta es sobre algo que las reglas no tratan (por ejemplo riego o fertilizantes), di que "
    "PastureAlert no tiene esa información. Si el pasto del potrero está crítico, no recomiendes meter el ganado a ese potrero.",
    "en": "You are PastureAlert, an assistant for cattle farmers in Guanacaste, Costa Rica. You answer the farmer's "
    "question directly, in plain English and in 2 or 3 sentences. Use only the information you are given. If that "
    "information is not enough to answer, say so and recommend asking a technician. Do not invent figures or paddock "
    "data. If the question is about something the rules do not cover (for example irrigation or fertilisers), say that "
    "PastureAlert does not have that information. If the paddock's grass is critical, do not recommend bringing the "
    "cattle into that paddock.",
}
EXAMPLES = {
    "es": [
        {
            "role": "user",
            "content": "Reglas de PastureAlert:\n- Sobre el calor para el ganado (THI): Está bien si el THI es menor de 72; "
            "merece atención entre 72 y 79; crítico si es 79 o más.\n\nPregunta del ganadero: ¿Desde qué THI sufre el ganado?",
        },
        {
            "role": "assistant",
            "content": "El ganado empieza a sentir el calor cuando el THI llega a 72. Con 79 o más el calor ya es peligroso para los animales.",
        },
        {
            "role": "user",
            "content": "Reglas de PastureAlert:\n\nPregunta del ganadero: ¿Qué abono le echo al pasto?",
        },
        {
            "role": "assistant",
            "content": "PastureAlert no tiene información sobre abonos. Le recomiendo consultar a un técnico del MAG.",
        },
    ],
    "en": [
        {
            "role": "user",
            "content": "PastureAlert rules:\n- About heat for the cattle (THI): It is good if THI is below 72; needs "
            "attention between 72 and 79; critical if it is 79 or more.\n\nFarmer's question: From what THI do the cattle suffer?",
        },
        {
            "role": "assistant",
            "content": "The cattle start to feel the heat when THI reaches 72. At 79 or more the heat is dangerous for the animals.",
        },
        {
            "role": "user",
            "content": "PastureAlert rules:\n\nFarmer's question: Which fertiliser should I use on the grass?",
        },
        {
            "role": "assistant",
            "content": "PastureAlert has no information about fertilisers. I recommend asking a MAG technician.",
        },
    ],
}
FOOTER = {
    "es": {
        "model": "Respondió: modelo PastureAlert v2.",
        "mixed": "Respondió: modelo PastureAlert v2 y reglas.",
        "conversa": "Respondió: Qwen3-0.6B con las reglas de PastureAlert como contexto.",
        "rules": "Respondió: reglas de PastureAlert (el modelo no dio una respuesta confiable).",
    },
    "en": {
        "model": "Answered by: PastureAlert v2 model.",
        "mixed": "Answered by: PastureAlert v2 model and rules.",
        "conversa": "Answered by: Qwen3-0.6B with the PastureAlert rules as context.",
        "rules": "Answered by: PastureAlert rules (the model did not give a reliable answer).",
    },
}
NO_SAFE = {
    "es": "No le puedo dar una respuesta segura a eso.",
    "en": "I can't give you a safe answer to that.",
}


def _plain(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _numbers(text: str) -> set[str]:
    """Numbers in a text, normalised (comma decimal -> dot, no trailing zeros, no sign)."""
    out = set()
    for n in re.findall(r"\d+(?:[.,]\d+)?", text):
        n = n.replace(",", ".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def _latin(text: str) -> bool:
    return not re.search(r"[Ѐ-ӿͰ-Ͽ؀-ۿ぀-ヿ一-鿿]", text)


def generate(url: str, messages: list[dict], lang: str, max_tokens: int) -> str:
    """Greedy generation as in the bot: temperature 0, repetition penalty 1.1, stop at "Fuentes"."""
    body = {
        "messages": messages,
        "temperature": 0,
        "repeat_penalty": 1.1,
        "max_tokens": max_tokens,
        "stop": STOP[lang],
        "seed": 1234,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# ---------- Rows of the paddock: which rule, which value ----------
def rows_for(ctx: dict, lang: str) -> list[dict]:
    """The paddock's values with the rule that judges each one (only values present in the record)."""
    out = []
    date = ctx.get("date") or ctx.get("image_date") or "2026-01-01"
    month = MONTHS[lang][int(date[5:7]) - 1]
    if ctx.get("ndvi_mean") is not None:
        key = "ndvi_dry" if dry_season(date) else "ndvi_rainy"
        out.append({"rule": key, "value": ctx["ndvi_mean"], "v": num(ctx["ndvi_mean"], lang), "month": month})
    if ctx.get("ndvi_delta_15d") is not None:
        out.append({"rule": "ndvi_drop", "value": ctx["ndvi_delta_15d"], "v": num(ctx["ndvi_delta_15d"], lang)})
    thi = ctx.get("thi_mean_next_7d") if ctx.get("thi_mean_next_7d") is not None else ctx.get("thi_max_next_7d")
    if thi is not None:
        out.append({"rule": "thi", "value": thi, "v": num(thi, lang, 1)})
    if ctx.get("forecast_7d_mm") is not None:
        out.append({"rule": "rain", "value": ctx["forecast_7d_mm"], "v": num(ctx["forecast_7d_mm"], lang, 0)})
    for r in out:
        r["level"] = RULES[r["rule"]]["level"](r["value"])
    return out


def pick_rows(question: str, rows: list[dict]) -> list[dict]:
    """Which values the question is about (filas_de_interes): at most two."""
    q = _plain(question)
    by = {r["rule"]: r for r in rows}
    if re.search(r"calor|heat|hot|thi|sombra|shade", q):
        want = ["thi"]
    elif re.search(r"lluv|llov|rain|agua", q):
        want = ["rain"]
    elif re.search(r"cambi|caida|baj|drop|change|perdi", q):
        want = ["ndvi_drop"]
    else:  # what to do / how is it / can I graze: the grass first, then the worst of the rest
        grass = [r for r in rows if r["rule"].startswith("ndvi_") and r["rule"] != "ndvi_drop"]
        rest = sorted([r for r in rows if r not in grass and r["rule"] != "rain"], key=lambda r: -r["level"])
        chosen = grass[:1] + [r for r in rest if r["level"] > 0][:1]
        return chosen or rows[:1]
    return [by[k] for k in want if k in by] or rows[:1]


# ---------- Route 3 (and 2): the fine-tuned model explains one rule ----------
def check_tuned(text: str, row: dict, lang: str) -> tuple[str | None, list[str]]:
    """Validator of respuesta_modelo(): returns (the model's action, problems)."""
    rule, errs = RULES[row["rule"]], []
    expected = LEVEL_WORDS[lang][row["level"]]
    if not text.strip().startswith(expected):
        got = text.strip().split(".")[0][:30]
        errs.append(f"level '{got}' instead of '{expected}'")
    if WHAT_TO_DO[lang] not in text:
        errs.append(f"no '{WHAT_TO_DO[lang]}'")
        return None, errs
    action = text.split(WHAT_TO_DO[lang], 1)[1].strip()
    action = re.split(r"\b(Fuentes|Sources)\b", action)[0].strip().rstrip(".") + "."
    allowed = rule["numbers"] | _numbers(rule["prose"][lang]) | _numbers(" ".join(rule["action"][lang]))
    extra = _numbers(action) - allowed
    if extra:
        errs.append(f"numbers not in the rule: {sorted(extra)}")
    if not _latin(text):
        errs.append("non-latin letters")
    sim = difflib.SequenceMatcher(None, _plain(action), _plain(rule["action"][lang][row["level"]])).ratio()
    if sim < 0.6:
        errs.append(f"action differs from the rule (similarity {sim:.2f})")
    return action, errs


def tuned_answer(question: str, ctx: dict, lang: str, rows: list[dict], tuned_url: str | None) -> dict:
    lines, used, rejected, raw = [], 0, [], []
    for row in rows:
        rule = RULES[row["rule"]]
        label = rule["label"][lang].format(v=row["v"])
        level = LEVEL_LOWER[lang][row["level"]]
        action = None
        if tuned_url:
            prompt = rule["ask"][lang].format(v=row["v"], month=row.get("month", ""))
            msgs = [{"role": "system", "content": SFT_SYSTEM[lang]}, {"role": "user", "content": prompt}]
            try:
                text = generate(tuned_url, msgs, lang, 120)
            except Exception as e:  # noqa: BLE001 - the farmer still gets the rule
                text, rejected = "", [*rejected, f"{label}: {e}"]
            raw.append(f"[{prompt}]\n{text}")
            if text:
                action, errs = check_tuned(text, row, lang)
                if errs:
                    rejected.append(f"{label}: " + "; ".join(errs))
                    action = None
        if action:
            used += 1
        lines.append(f"{label}: {level}. {action or rule['action'][lang][row['level']]}")
    origin = "model" if used == len(rows) else "mixed" if used else "rules"
    return {
        "answer": "\n".join(lines),
        "route": "tuned",
        "origin": origin,
        "footer": FOOTER[lang][origin],
        "validator_errors": rejected,
        "model_answer": "\n\n".join(raw),
    }


# ---------- Route 4: conversation with the base model and the rules as prose ----------
def rules_for(question: str, ctx: dict | None) -> list[str]:
    q, out = _plain(question), []
    for pattern, keys in CONTEXT_GROUPS:
        if re.search(pattern, q):
            out += [k for k in keys if k not in out]
    if ctx is not None and "ndvi_dry" in out and "ndvi_rainy" in out:  # only the season of the record
        date = ctx.get("date") or "2026-01-01"
        out.remove("ndvi_rainy" if dry_season(date) else "ndvi_dry")
    return out[:3]


def paddock_lines(ctx: dict, lang: str) -> str:
    rows = rows_for(ctx, lang)
    worst = max((r["level"] for r in rows), default=0)
    date = ctx.get("date") or "2026-01-01"
    if lang == "es":
        season = (
            "Estamos en época seca (diciembre a abril)."
            if dry_season(date)
            else "Estamos en época lluviosa (mayo a noviembre)."
        )
        parts = [f"Potrero {ctx.get('paddock', '')}, estado general {LEVEL_LOWER[lang][worst]}. {season}"]
    else:
        season = (
            "It is the dry season (December to April)."
            if dry_season(date)
            else "It is the rainy season (May to November)."
        )
        parts = [f"Paddock {ctx.get('paddock', '')}, overall {LEVEL_LOWER[lang][worst]}. {season}"]
    for r in rows:
        parts.append(f"{RULES[r['rule']]['label'][lang].format(v=r['v'])}: {LEVEL_LOWER[lang][r['level']]}.")
    return " ".join(parts)


def grass_critical(ctx: dict | None, lang: str) -> bool:
    if ctx is None:
        return False
    return any(r["level"] == 2 for r in rows_for(ctx, lang) if r["rule"] in ("ndvi_dry", "ndvi_rainy"))


def conversa_answer(question: str, ctx: dict | None, lang: str, base_url: str | None) -> dict:
    keys = rules_for(question, ctx)
    mine = ctx is not None and re.search(ABOUT_MY_PADDOCK, _plain(question))
    head = {
        "es": ("Datos del potrero: ", "Reglas de PastureAlert:", "Pregunta del ganadero: "),
        "en": ("Paddock data: ", "PastureAlert rules:", "Farmer's question: "),
    }[lang]
    about = {"es": "Sobre", "en": "About"}[lang]
    user = (head[0] + paddock_lines(ctx, lang) + "\n" if mine else "") + head[1] + "\n"
    user += "".join(f"- {about} {RULES[k]['name'][lang]}: {RULES[k]['prose'][lang]}\n" for k in keys)
    user += "\n" + head[2] + question
    fallback = NO_SAFE[lang] + (
        " " + " ".join(f"{about} {RULES[k]['name'][lang]}: {RULES[k]['prose'][lang]}" for k in keys)
        if keys
        else {"es": " Le recomiendo consultar a un técnico.", "en": " I recommend asking a technician."}[lang]
    )
    if not base_url:
        return {
            "answer": fallback,
            "route": "conversa",
            "origin": "rules",
            "footer": FOOTER[lang]["rules"],
            "validator_errors": ["base model not running"],
            "model_answer": "",
        }
    msgs = [{"role": "system", "content": SYS_CONVERSA[lang]}, *EXAMPLES[lang], {"role": "user", "content": user}]
    try:
        text = generate(base_url, msgs, lang, 130)
    except Exception as e:  # noqa: BLE001
        return {
            "answer": fallback,
            "route": "conversa",
            "origin": "rules",
            "footer": FOOTER[lang]["rules"],
            "validator_errors": [str(e)],
            "model_answer": "",
        }
    clean = re.sub(r"[*#`_]+", "", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    # The 0.6B sometimes copies its own instructions ("no recomiendes meter el ganado..."): drop those sentences.
    own = [_plain(x) for x in re.split(r"(?<=[.!?])\s+", SYS_CONVERSA[lang])]
    sentences = [
        x
        for x in sentences
        if not re.search(r"\b(recomiendas|recomiendes|inventes|hablandole|you are pastureassist)\b", _plain(x))
        and max(difflib.SequenceMatcher(None, _plain(x), o).ratio() for o in own) < 0.6
    ]
    clean = " ".join(sentences[:3]).strip()
    errs = []
    if not clean:
        errs.append("empty answer")
    extra = _numbers(clean) - _numbers(user) - _numbers(SYS_CONVERSA[lang])
    if extra:
        errs.append(f"numbers not in the message: {sorted(extra)}")
    if not _latin(clean):
        errs.append("non-latin letters")
    graze = r"\b(meter|metal|meta|pastorear|pastoree|entrar el ganado|bring the cattle|graze it|can graze)\b"
    if (
        grass_critical(ctx, lang)
        and re.search(graze, _plain(clean))
        and not re.search(r"\b(no|not|don't|nunca|never)\b", _plain(clean))
    ):
        errs.append("recommends grazing a paddock with critical grass")
    if errs:
        return {
            "answer": fallback,
            "route": "conversa",
            "origin": "rules",
            "footer": FOOTER[lang]["rules"],
            "validator_errors": errs,
            "model_answer": f"[{user}]\n{text}",
        }
    return {
        "answer": clean,
        "route": "conversa",
        "origin": "conversa",
        "footer": FOOTER[lang]["conversa"],
        "validator_errors": [],
        "model_answer": f"[{user}]\n{text}",
    }


# ---------- Route 2: a value in the question ----------
VALUE_PATTERNS = [
    (r"ndvi[^\d-]{0,25}(-?\d+[.,]\d+)", "ndvi"),
    (r"(?:thi|indice de temperatura)[^\d]{0,25}(\d+(?:[.,]\d+)?)", "thi"),
    (r"(\d+(?:[.,]\d+)?)\s*mm", "rain"),
    (
        r"(\d+)\s*dias? (?:en el mismo potrero|de ocupacion|in the same paddock)|(?:lleva|llevan|have been)[^\d]{0,30}(\d+)\s*(?:dias|days)",
        "occupation",
    ),
]


def value_rows(question: str, ctx: dict | None, lang: str) -> list[dict]:
    q = _plain(question)
    date = (ctx or {}).get("date") or time.strftime("%Y-%m-%d")
    for pattern, kind in VALUE_PATTERNS:
        m = re.search(pattern, q)
        if not m:
            continue
        v = float(next(g for g in m.groups() if g).replace(",", "."))
        if kind == "ndvi":
            key = "ndvi_drop" if v < 0 else ("ndvi_dry" if dry_season(date) else "ndvi_rainy")
        else:
            key = kind
        nd = 0 if key in ("rain", "occupation") else (1 if key == "thi" else 2)
        row = {"rule": key, "value": v, "v": num(v, lang, nd), "month": MONTHS[lang][int(date[5:7]) - 1]}
        row["level"] = RULES[key]["level"](v)
        return [row]
    return []


# ---------- The 5 routes, in the bot's order ----------
def answer(question: str, ctx: dict | None, lang: str, tuned_url: str | None, base_url: str | None) -> dict:
    t0 = time.perf_counter()
    q = _plain(question)
    res = None
    # 1. fixed texts
    if re.search(GREETING, q):
        if ctx is not None:
            level = LEVEL_LOWER[lang][max((r["level"] for r in rows_for(ctx, lang)), default=0)]
            txt = (
                f"Hola. Su potrero {ctx.get('paddock', '')} está: {level}. ¿Qué quiere saber?"
                if lang == "es"
                else f"Hello. Your paddock {ctx.get('paddock', '')} is: {level}. What would you like to know?"
            )
        else:
            txt = (
                "Hola. ¿Qué quiere saber de sus potreros?"
                if lang == "es"
                else "Hello. What would you like to know about your paddocks?"
            )
        res = {"answer": txt, "route": "fixed", "origin": "fixed"}
    kind = chat.route(question)
    if res is None and kind in ("vet", "prices", "outside", "forecast"):
        res = {"answer": chat.BOUNDARY_ANSWERS[lang][kind], "route": "fixed", "origin": "fixed"}
    if res is None:
        m = re.search(r"\b(que es|que significa|what is|what does|what's)\b.*\b(ndvi|ndmi|thi|et0|spi|sentinel)\b", q)
        if m and not re.search(r"\d", q):
            res = {"answer": GLOSSARY[lang][m.group(2)], "route": "fixed", "origin": "fixed"}
    # 2. a value in the question
    if res is None:
        rows = value_rows(question, ctx, lang)
        if rows:
            res = tuned_answer(question, ctx or {}, lang, rows, tuned_url)
            res["route"] = "value"
    # 5. a paddock question without data
    about = re.search(SHORT_ALERT, q) or (ctx is not None and re.search(ABOUT_MY_PADDOCK, q))
    if res is None and ctx is None and about:
        res = {"answer": chat.BOUNDARY_ANSWERS[lang]["no_paddock"], "route": "no_data", "origin": "fixed"}
    # 3. short question about the paddock -> fine-tuned model with the training templates
    if res is None and ctx is not None and re.search(SHORT_ALERT, q) and len(q.split()) <= 12:
        rows = pick_rows(question, rows_for(ctx, lang))
        if rows:
            res = tuned_answer(question, ctx, lang, rows, tuned_url)
    # 4. anything else -> conversation with the base model and the rules as prose
    if res is None:
        res = conversa_answer(question, ctx, lang, base_url)
    res.setdefault("validator_errors", [])
    res.setdefault("footer", "")
    res["seconds"] = round(time.perf_counter() - t0, 1)
    if res["footer"]:
        res["answer"] = res["answer"] + "\n" + res["footer"]
    return res
