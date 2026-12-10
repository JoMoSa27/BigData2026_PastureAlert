"""Upload the LoRA adapter to Hugging Face with a model card (checklist: Hugging Face model upload).

    export HF_TOKEN=hf_...            # a "write" token from huggingface.co/settings/tokens (never commit it)
    python scripts/upload_hf.py --repo <hf-user>/pasturealert-qwen3-0.6b-lora

The model card (README.md in the adapter folder) is generated from
models/adapter/training_info.json and results/summary.md, so it states what the model does,
how it was trained, on what hardware, for how long, and the test results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
language: [es, en]
tags: [lora, qwen3, agriculture, cattle, costa-rica, sentinel-2]
---

# PastureAlert: Qwen3-0.6B LoRA adapter

Answers questions from cattle farmers in Guanacaste, Costa Rica, about their own paddocks.
It uses only the paddock context it is given (Sentinel-2 greenness, rain, 7-day forecast, heat stress)
and MAG/INTA grazing rules, and it redirects or abstains on animal health, prices, areas the farmer
has not drawn, long-range forecasts and unrelated questions.

Built at the Costa Rica Big Data School 2026. Code: {repo_url}

## How it was trained

| Setting | Value |
|---|---|
| Base model | {base} |
| Method | LoRA (r={r}, alpha={alpha}, dropout={dropout}, modules {modules}) |
| Training / validation examples | {n_train} / {n_val} |
| Epochs / steps | {epochs} / {steps} |
| Learning rate, batch, grad. accumulation, max length | {lr}, {batch}, {accum}, {max_len} |
| Hardware | {hardware} |
| Training time | {minutes} minutes |
| Final training loss | {loss} |

## Test results (base vs. fine-tuned)

{results}

## Limits

Trained only on paddocks in Guanacaste. Not a veterinary or financial tool. Its answers must pass
the validator in the PastureAlert code before reaching a farmer.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="<hf-user>/<model-name>")
    ap.add_argument("--adapter", default=str(ROOT / "models" / "adapter"))
    ap.add_argument("--repo-url", default="https://github.com/JoMoSa27/BigData2026_PastureAlert")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--card-only", action="store_true", help="write README.md, do not upload")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    info = json.loads((adapter / "training_info.json").read_text())
    summary = ROOT / "results" / "summary.md"
    results = summary.read_text().split("\n", 2)[-1] if summary.exists() else "Pending."
    hw = info["hardware"]
    card = CARD.format(
        base=info["base_model"],
        repo_url=args.repo_url,
        r=info["lora"]["r"],
        alpha=info["lora"]["alpha"],
        dropout=info["lora"]["dropout"],
        modules=", ".join(info["lora"]["target_modules"]),
        n_train=info["train_examples"],
        n_val=info["val_examples"],
        epochs=info["epochs"],
        steps=info["steps_done"],
        lr=info["learning_rate"],
        batch=info["batch_size"],
        accum=info["grad_accum"],
        max_len=info["max_len"],
        hardware=f"{'GPU' if hw['cuda'] else 'CPU'}, {hw['cpu_threads']} threads, {hw['platform']}",
        minutes=round(info["seconds"] / 60, 1),
        loss=info["final_train_loss"],
        results=results,
    )
    (adapter / "README.md").write_text(card, encoding="utf-8")
    print("model card written to", adapter / "README.md")
    if args.card_only:
        return 0

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set")
        return 1
    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(adapter), repo_id=args.repo, repo_type="model", ignore_patterns=["checkpoints/*"])
    print(f"uploaded: https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
