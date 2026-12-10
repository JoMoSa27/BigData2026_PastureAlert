"""Fine-tune Qwen3-0.6B with LoRA on data/train.jsonl (contract C4 -> C6).

    python scripts/train_lora.py --epochs 2                    # full run
    python scripts/train_lora.py --max-steps 5                 # 5-step pilot: measures seconds per step
    nohup python scripts/train_lora.py > logs/train.log 2>&1 & # long run on the cluster

What it does:
  1. Formats each conversation with the Qwen3 chat template (enable_thinking=False).
  2. Masks the loss so the model only learns the assistant answer, not the prompt.
  3. Trains a LoRA adapter (the base weights stay frozen) and saves it to models/adapter/.
  4. Writes models/adapter/training_info.json: settings, number of examples, time taken.
     The course asks for these numbers in the slides and the Hugging Face model card.

Owner: Elías (model training).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert.model_io import BASE_MODEL  # noqa: E402


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def tokenize_example(tok, conv: dict, max_len: int) -> dict:
    """input_ids for the whole chat; labels = -100 on every token that is not the answer."""
    msgs = conv["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels[: len(f_ids)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--train", default=str(ROOT / "data" / "train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data" / "val.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models" / "adapter"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (pilot run)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    if args.threads:
        torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base)
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = [tokenize_example(tok, c, args.max_len) for c in load_jsonl(args.train)]
    val = [tokenize_example(tok, c, args.max_len) for c in load_jsonl(args.val)] if Path(args.val).exists() else None

    targs = TrainingArguments(
        output_dir=str(Path(args.out) / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch" if val else "no",
        report_to=[],
        use_cpu=not torch.cuda.is_available(),
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    t0 = time.time()
    result = trainer.train()
    seconds = time.time() - t0

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    info = {
        "base_model": args.base,
        "train_examples": len(train),
        "val_examples": len(val) if val else 0,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "steps_done": result.global_step,
        "seconds": round(seconds, 1),
        "seconds_per_step": round(seconds / max(result.global_step, 1), 2),
        "final_train_loss": round(result.training_loss, 4),
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "learning_rate": args.lr,
        "batch_size": args.batch,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "hardware": {
            "cpu_threads": torch.get_num_threads(),
            "cuda": torch.cuda.is_available(),
            "platform": platform.platform(),
        },
    }
    (Path(args.out) / "training_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
