"""Evaluación estadística (Matriz de confusión, Bootstrap, Kappa)."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLIND = ROOT / "data" / "test_blind.jsonl"
PRED = ROOT / "data" / "test_predictions.jsonl"
OUT = ROOT / "results" / "summary.md"

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def cohen_kappa(r1, r2):
    if len(r1) != len(r2) or len(r1) == 0: return float("nan")
    n = len(r1)
    po = float((r1 == r2).mean())
    pe = 0.0
    for lab in np.unique(np.concatenate([r1, r2])):
        pe += (r1 == lab).sum() / n * (r2 == lab).sum() / n
    return (po - pe) / (1 - pe) if pe != 1.0 else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", type=Path, default=BLIND)
    ap.add_argument("--pred", type=Path, default=PRED)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    blind = read_jsonl(args.blind)
    pred = read_jsonl(args.pred)
    if not blind or not pred:
        print("Faltan datos.")
        return 1

    pred_by_id = {p["id"]: p for p in pred}
    pairs = [(b, pred_by_id[b["id"]]) for b in blind if b["id"] in pred_by_id]
    
    y_true, y_pred = [], []
    r1_list, r2_list = [], []
    
    for b, p in pairs:
        if b.get("expected_alarm") is not None and p.get("alarm") is not None:
            y_true.append(int(bool(b["expected_alarm"])))
            y_pred.append(int(bool(p["alarm"])))
        if b.get("rater1_alarm") is not None and b.get("rater2_alarm") is not None:
            r1_list.append(int(bool(b["rater1_alarm"])))
            r2_list.append(int(bool(b["rater2_alarm"])))

    if not y_true:
        print("No hay datos evaluables.")
        return 1

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    
    acc = (tp + tn) / len(y_true)
    kappa = cohen_kappa(np.array(r1_list), np.array(r2_list)) if r1_list else float("nan")

    txt = f"# Evaluación\n\n- n = {len(y_true)}\n- Accuracy: {acc:.3f}\n- Kappa (rater1 vs rater2): {kappa:.3f}\n\n"
    txt += f"| | pred=no | pred=si |\n|---|---|---|\n| real=no | {tn} | {fp} |\n| real=si | {fn} | {tp} |\n"
    
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(txt, encoding="utf-8")
    print(f"Escrito {args.out}")
    print(txt)
    return 0

if __name__ == "__main__":
    sys.exit(main())