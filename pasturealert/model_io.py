"""Load Qwen3-0.6B (optionally with a LoRA adapter) and generate one answer.

Shared by scripts/run_model.py (evaluation) and llm.py (the app), so the base and
the fine-tuned model are always called with the same settings:
  - same system prompt (llm.SYSTEM_PROMPT)
  - enable_thinking=False in the Qwen3 chat template
  - temperature 0.3 and a fixed seed (course evaluation rule, day4-sprint.md)

Heavy imports (torch, transformers, peft) happen inside the functions, so the rest
of the package works on machines without them.
"""

from __future__ import annotations

BASE_MODEL = "Qwen/Qwen3-0.6B"
GEN_SETTINGS = {"temperature": 0.3, "top_p": 0.9, "max_new_tokens": 220, "seed": 1234}


def load(base: str = BASE_MODEL, adapter: str | None = None):
    """Return (model, tokenizer). With `adapter`, the LoRA weights are attached on top of the base."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def chat_prompt(tok, messages: list[dict]) -> str:
    """Qwen3 chat template without the thinking block (as in training)."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def generate(model, tok, messages: list[dict], settings: dict | None = None) -> str:
    import torch

    s = {**GEN_SETTINGS, **(settings or {})}
    torch.manual_seed(s["seed"])
    inputs = tok(chat_prompt(tok, messages), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=s["temperature"] > 0,
            temperature=s["temperature"],
            top_p=s["top_p"],
            max_new_tokens=s["max_new_tokens"],
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
    return tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
