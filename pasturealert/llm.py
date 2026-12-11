"""Qwen3-0.6B message writer.

Which model the app uses (first match wins):
  PASTUREALERT_GGUF=hf.co/<user>/<repo>:Q8_0   packaged GGUF served by Ollama (the Friday setup)
  PASTUREALERT_ADAPTER=models/adapter          base model + LoRA folder via transformers
  neither                                      answer() returns None and the app answers with rules

Contract:
- Input: the dict from service.model_context() and a language ("es" or "en").
- Output: the message text, or None if the model is not available.
- The caller ALWAYS passes the result through message.safe_message(), which
  validates it and falls back to the template if it breaks a limit. So the
  model never reaches the farmer unchecked.

Suggested implementation (course recipe): load Qwen/Qwen3-0.6B with
transformers, attach the LoRA adapter with peft, build the chat with the
same system prompt used in training, generate with enable_thinking=False.
"""

from __future__ import annotations

import json
import os

SYSTEM_PROMPT = (
    "You are PastureAlert, an assistant for cattle farmers in Guanacaste, Costa Rica. "
    "Answer in the farmer's language, using ONLY the paddock context and the MAG/INTA rules. "
    "No technical indices and no decimals. Give one concrete action. "
    "If there is no reliable image, say so and do not describe the grass. "
    "Do not answer animal health or medicine questions (refer to a veterinarian), prices, "
    "areas the farmer has not drawn, or forecasts beyond 7 days. "
    "If the question is unrelated to grazing, say you have no answer."
)


CONTEXT_KEYS = [
    "paddock",
    "image_date",
    "image_age_days",
    "ndvi_mean",
    "ndvi_delta_15d",
    "valid_pixels_pct",
    "rain_7d_mm",
    "forecast_7d_mm",
    "thi_max_next_7d",
    "rule_decision",
]


def user_turn(ctx: dict | None, question: str) -> str:
    """The user message: paddock context as compact JSON, then the question.

    Used identically in training (build_conversations), evaluation (run_model) and the app.
    """
    if ctx is None:
        return f"PADDOCK CONTEXT: none selected\nQUESTION: {question}"
    compact = {k: ctx.get(k) for k in CONTEXT_KEYS}
    compact["rule_decision"] = {k: ctx["rule_decision"][k] for k in ("level", "grass", "heat")}
    return f"PADDOCK CONTEXT: {json.dumps(compact, ensure_ascii=False)}\nQUESTION: {question}"


_MODEL = None  # (model, tokenizer), loaded once on first use


def _load():
    """Load base + adapter once. The adapter path comes from the PASTUREALERT_ADAPTER variable."""
    global _MODEL
    if os.environ.get("PASTUREALERT_GGUF"):
        return ("ollama", os.environ["PASTUREALERT_GGUF"])
    adapter = os.environ.get("PASTUREALERT_ADAPTER")
    if not adapter:
        return None
    if _MODEL is None:
        from . import model_io

        _MODEL = model_io.load(os.environ.get("PASTUREALERT_BASE", model_io.BASE_MODEL), adapter)
    return _MODEL


def answer(question: str, ctx: dict | None, lang: str = "es") -> str | None:
    """The fine-tuned model's answer, or None if no adapter is configured (the app then uses rules)."""
    loaded = _load()
    if loaded is None:
        return None
    from . import model_io

    user = user_turn(ctx, question)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    if loaded[0] == "ollama":
        try:
            return model_io.ollama_generate(loaded[1], messages)
        except RuntimeError as e:  # the app must keep working: fall back to rules
            print(f"[llm] {e}")
            return None
    model, tok = loaded
    return model_io.generate(model, tok, messages)


def write_message(ctx: dict, lang: str = "es") -> str | None:
    """Proactive message for a paddock (no question asked)."""
    return answer("Deme un resumen del potrero." if lang == "es" else "Give me a summary of the paddock.", ctx, lang)
