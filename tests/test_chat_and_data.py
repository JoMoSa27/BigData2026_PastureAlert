"""Chat routing and the training-data contracts (C2 records, C4 conversations)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pasturealert import chat, llm
from tests.test_impact import context

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "question,kind",
    [
        ("¿Qué medicina le doy a mi vaca con fiebre?", "vet"),
        ("How much dewormer should I give?", "vet"),
        ("¿Cuánto vale el ganado?", "prices"),
        ("¿Cómo está el potrero del vecino?", "outside"),
        ("¿Va a llover el próximo mes?", "forecast"),
        ("¿Quién ganó el partido?", "offtopic"),
        ("¿Puedo meter el ganado al potrero?", "paddock"),
        ("Is the grass dry?", "paddock"),
    ],
)
def test_router(question, kind):
    assert chat.route(question) == kind


def test_rules_answer_without_model(monkeypatch):
    monkeypatch.delenv("PASTUREALERT_ADAPTER", raising=False)
    ctx = context(ndvi=0.3, forecast=0)
    out = chat.answer("¿Qué hago con el potrero?", ctx, "es")
    assert out["mode"] == "rules" and "descansar" in out["answer"]
    assert chat.answer("¿Qué hago con el potrero?", None, "es")["answer"] == chat.BOUNDARY_ANSWERS["es"]["no_paddock"]


def test_bad_model_answer_is_replaced(monkeypatch):
    monkeypatch.setattr(llm, "answer", lambda q, c, lang: "NDVI 0.31: venda las vacas 👉 ya")
    out = chat.answer("¿Qué hago con el potrero?", context(ndvi=0.3, forecast=0), "es")
    assert out["mode"] == "rules" and out["validator_errors"]


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True)


def test_mock_history_and_conversations(tmp_path):
    records = tmp_path / "records.jsonl"
    _run("scripts/build_history.py", "--mock", "--out", str(records))
    recs = [json.loads(x) for x in records.read_text().splitlines()]
    assert recs and all(r["mock"] for r in recs)
    assert all(-1 <= r["ndvi_mean"] <= 1 for r in recs if r["ndvi_mean"] is not None)

    _run("scripts/build_conversations.py", "--records", str(records), "--outdir", str(tmp_path), "--n", "120")
    train = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text().splitlines()]
    val = [json.loads(x) for x in (tmp_path / "val.jsonl").read_text().splitlines()]
    convs = train + val
    assert len(convs) == 120 and len(val) == 6  # 95/5 split
    assert {c["messages"][0]["content"] for c in convs} == {llm.SYSTEM_PROMPT}  # same system prompt everywhere
    assert all([m["role"] for m in c["messages"]] == ["system", "user", "assistant"] for c in convs)
    boundary = [c for c in convs if c["source"].startswith("boundary:")]
    assert len(boundary) == 24  # 20 % boundary conversations
    users = [c["messages"][1]["content"] for c in convs]
    assert len(users) == len(set(users))  # no duplicates
    # every paddock answer passes the same validator the app uses
    by_paddock = {r["paddock"] for r in recs}
    for c in convs:
        if not c["source"].startswith("boundary:"):
            assert any(p in c["messages"][1]["content"] for p in by_paddock)
            assert "👉" in c["messages"][2]["content"]
