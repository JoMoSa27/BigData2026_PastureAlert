"""Answer a farmer's free-text question about one of his paddocks.

Order of preference:
  1. The fine-tuned Qwen3 (llm.answer), if an adapter is configured. A paddock answer
     must pass message.validate(); otherwise we fall back.
  2. Rules: a keyword router picks the kind of question (vet, prices, area not drawn,
     long forecast, off-topic, or paddock) and returns the same answers used in training.

So the demo works before the model exists, and the model can never send something
that breaks the limits in docs/PIPELINE.md.
"""

from __future__ import annotations

import re
import unicodedata

from . import llm
from .message import paddock_message, validate

# The redirect/abstain answers are shared with the training data generator.
BOUNDARY_ANSWERS = {
    "es": {
        "vet": "No puedo diagnosticar animales ni recomendar medicinas.\n👉 Consulte a un veterinario lo antes posible.",
        "prices": "No tengo información de precios ni de ventas. Puedo ayudarle con el estado de sus potreros.",
        "outside": "Solo puedo analizar potreros que usted haya dibujado en el mapa.\n👉 Agréguelo con «Dibujar potrero» y le cuento cómo está.",
        "forecast": "El pronóstico que uso cubre solo los próximos 7 días y describe la zona, no cada potrero. No puedo decirle cómo estará más adelante.",
        "offtopic": "No tengo respuesta para eso. Puedo ayudarle con sus potreros y su ganado.",
        "no_paddock": "Primero elija o dibuje un potrero en el mapa, y le cuento cómo está.",
    },
    "en": {
        "vet": "I can't diagnose animals or recommend medicines.\n👉 Call a veterinarian as soon as possible.",
        "prices": "I don't have price or sales information. I can help with the condition of your paddocks.",
        "outside": 'I can only analyse paddocks you have drawn on the map.\n👉 Add it with "Draw paddock" and I will tell you how it is.',
        "forecast": "The forecast I use covers only the next 7 days and describes the area, not each paddock. I can't tell you about later dates.",
        "offtopic": "I don't have an answer for that. I can help with your paddocks and cattle.",
        "no_paddock": "First choose or draw a paddock on the map, and I will tell you how it is.",
    },
}

# Keyword routes, checked in this order. Words are matched without accents, lower case.
ROUTES = [
    (
        "vet",
        r"\b(medicin\w*|dosis|dose|fiebre|fever|enferm\w*|sick|veterinar\w*|vacun\w*|desparasit\w*|deworm\w*|diarrea|herida)\b",
    ),
    ("prices", r"\b(precio\w*|price\w*|cuanto (vale|cuesta)|vender|venta|sell|subasta|mercado|market)\b"),
    ("outside", r"\b(vecino|neighbou?r|otra finca|another farm|otro lugar)\b"),
    (
        "forecast",
        r"\b(proximo mes|next month|mes que viene|el ano|next year|proximo ano|en \d+ semanas|in \d+ weeks)\b",
    ),
]
GRAZING_WORDS = r"\b(potrero|paddock|pasto|grass|ganado|cattle|vaca\w*|cow\w*|llov\w*|lluvia|rain|calor|heat|seco|dry|verde|green|descans\w*|rest|meter|graze|pastore\w*)\b"


def _plain(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def route(question: str) -> str:
    q = _plain(question)
    for kind, pattern in ROUTES:
        if re.search(pattern, q):
            return kind
    return "paddock" if re.search(GRAZING_WORDS, q) else "offtopic"


def answer(question: str, ctx: dict | None, lang: str = "es") -> dict:
    """Return {"answer", "kind", "mode": "model" | "rules", "validator_errors"}."""
    kind = route(question)
    model_text = llm.answer(question, ctx, lang)
    if model_text:
        if kind != "paddock" or ctx is None:
            return {"answer": model_text, "kind": kind, "mode": "model", "validator_errors": []}
        errs = validate(model_text, ctx, lang)
        if not errs:
            return {"answer": model_text, "kind": kind, "mode": "model", "validator_errors": []}
        fallback = paddock_message(ctx, lang)
        return {"answer": fallback, "kind": kind, "mode": "rules", "validator_errors": errs}
    if kind == "paddock":
        if ctx is None:
            return {
                "answer": BOUNDARY_ANSWERS[lang]["no_paddock"],
                "kind": kind,
                "mode": "rules",
                "validator_errors": [],
            }
        return {"answer": paddock_message(ctx, lang), "kind": kind, "mode": "rules", "validator_errors": []}
    return {"answer": BOUNDARY_ANSWERS[lang][kind], "kind": kind, "mode": "rules", "validator_errors": []}
