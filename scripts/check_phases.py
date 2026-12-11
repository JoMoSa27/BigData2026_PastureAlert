"""Phase checks: confirm, step by step, that the pipeline works.

    python scripts/check_phases.py            # offline phases only (no internet)
    python scripts/check_phases.py --live     # also calls the real APIs

Each phase prints PASS, FAIL or SKIP with a one-line reason. The script stops
reporting a phase as PASS only when its output is in a sensible range, so a
green run means "the numbers that reach the farmer make sense", not just
"the code did not crash". Exit code 1 if any phase fails (useful in CI).

Phases follow docs/PIPELINE.md:
  1 Environment      Python version and libraries
  2 Paddocks         config/paddocks.geojson is valid and measurable
  3 Weather API      Open-Meteo answers and values are in range        (--live)
  4 Satellite API    Sentinel-2 scenes exist for the paddocks           (--live)
  5 Records          the full record for each paddock is in range       (--live)
  6 Rules+messages   decisions react to inputs; messages stay in limits
  7 Training data    data/train.jsonl + val.jsonl follow the course format (C4)
  8 Blind test       data/test_blind.jsonl has 15-20 questions, at least 4 boundary (C5)
  9 Adapter          models/adapter has a trained adapter and training_info.json (C6)

PENDING means "not produced yet": it does not fail the run.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS: list[tuple[str, str, str]] = []


class Pending(Exception):
    """The artifact a phase checks has not been produced yet."""


def phase(name: str, live_only: bool = False):
    """Decorator: run a check, record PASS/FAIL/SKIP and never stop the whole run."""

    def wrap(fn):
        def run(args):
            if live_only and not args.live:
                RESULTS.append((name, "SKIP", "needs --live (internet)"))
                return
            try:
                RESULTS.append((name, "PASS", fn(args) or "ok"))
            except Pending as e:
                RESULTS.append((name, "PENDING", str(e)))
            except AssertionError as e:
                RESULTS.append((name, "FAIL", str(e)))
            except Exception as e:  # noqa: BLE001 - report any crash as a failure
                RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
                if args.verbose:
                    traceback.print_exc()

        return run

    return wrap


@phase("1 Environment")
def check_env(args):
    assert sys.version_info >= (3, 10), f"Python 3.10+ needed, found {sys.version.split()[0]}"
    # Satellite libraries are always checked: scripts/build_history.py needs them.
    needed = ["requests", "pystac_client", "planetary_computer", "odc.stac", "rasterio", "pyproj", "shapely"]
    missing = []
    for mod in needed:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    assert not missing, f"missing libraries: {missing} (activate the environment: source .venv/bin/activate)"
    return f"Python {sys.version.split()[0]}, {len(needed)} libraries"


@phase("2 Paddocks")
def check_paddocks(args):
    from pasturealert import geo, service

    paddocks = service.load_paddocks(args.paddocks)  # raises on invalid polygons
    assert paddocks, "no paddocks in the file"
    ids = [p.id for p in paddocks]
    assert len(ids) == len(set(ids)), f"duplicate paddock ids: {ids}"
    small = [p.id for p in paddocks if geo.expected_pixels_10m(p.polygon) < 10]
    assert not small, f"paddocks with fewer than 10 Sentinel-2 pixels: {small}"
    return f"{len(paddocks)} paddocks, total {sum(geo.area_ha(p.polygon) for p in paddocks):.1f} ha"


@phase("3 Weather API", live_only=True)
def check_weather(args):
    from pasturealert import service
    from pasturealert.sources import open_meteo

    p = service.load_paddocks(args.paddocks)[0]
    w = open_meteo.fetch(*p.centroid)
    for key in ("rain_7d_mm", "forecast_7d_mm", "thi_max_next_7d"):
        assert w.get(key) is not None, f"{key} missing"
    assert 0 <= w["rain_7d_mm"] < 1000, f"rain_7d_mm out of range: {w['rain_7d_mm']}"
    assert 40 <= w["thi_max_next_7d"] <= 110, f"THI out of range: {w['thi_max_next_7d']}"
    return f"rain {w['rain_7d_mm']} mm, forecast {w['forecast_7d_mm']} mm, THI {w['thi_max_next_7d']}"


@phase("4 Satellite API", live_only=True)
def check_satellite(args):
    from pasturealert import service
    from pasturealert.sources import sentinel2

    p = service.load_paddocks(args.paddocks)[0]
    items, _ = sentinel2.search(p.polygon, days=60)
    assert items, "no Sentinel-2 scenes in the last 60 days"
    return f"{len(items)} scenes in the last 60 days"


@phase("5 Records", live_only=True)
def check_records(args):
    from pasturealert import service
    from pasturealert.store import Store

    store = Store(ROOT / "data" / "check.sqlite")
    notes = []
    for p in service.load_paddocks(args.paddocks):
        rec = service.get_record(store, p, force=True)
        failed = [name for name in service.SOURCES if "_error" in rec.get(name, {})]
        assert not failed, f"{p.id}: sources failed: {failed}"
        ctx = service.model_context(rec)
        if ctx["ndvi_mean"] is not None:
            assert -1 <= ctx["ndvi_mean"] <= 1, f"{p.id}: NDVI {ctx['ndvi_mean']} out of [-1, 1]"
            assert 0 <= ctx["valid_pixels_pct"] <= 100, f"{p.id}: valid % out of range"
        notes.append(f"{p.id}:{ctx['rule_decision']['level']}")
    return ", ".join(notes)


@phase("6 Rules + messages")
def check_rules_and_messages(args):
    from pasturealert import rules
    from pasturealert.message import paddock_message, validate

    cases = [  # (ndvi, forecast mm, THI, expected level)
        (0.70, 10, 65, "green"),
        (0.30, 0, 65, "red"),
        (0.30, 40, 65, "yellow"),
        (0.70, 10, 85, "red"),
    ]
    for ndvi, fc, thi, expected in cases:
        rec = {
            "sentinel2": {"reliable": True, "ndvi_mean": ndvi},
            "weather": {"forecast_7d_mm": fc, "thi_max_next_7d": thi},
        }
        dec = rules.decide(rec, 3)
        assert dec["level"] == expected, f"ndvi={ndvi} rain={fc} thi={thi}: got {dec['level']}, expected {expected}"
        ctx = {
            "paddock": "Paddock 1",
            "image_age_days": 3,
            "ndvi_delta_15d": 0.0,
            "rain_7d_mm": 12,
            "forecast_7d_mm": fc,
            "rule_decision": dec,
        }
        for lang in ("es", "en"):
            errs = validate(paddock_message(ctx, lang), ctx, lang)
            assert not errs, f"message breaks limits ({lang}): {errs}"
    return f"{len(cases)} reference cases, messages in es/en pass the validator"


@phase("7 Training data")
def check_training_data(args):
    import json

    from pasturealert.llm import SYSTEM_PROMPT

    train, val = ROOT / "data" / "train.jsonl", ROOT / "data" / "val.jsonl"
    if not train.exists():
        raise Pending("data/train.jsonl not built yet (scripts/build_conversations.py)")
    convs = [json.loads(x) for f in (train, val) if f.exists() for x in f.read_text(encoding="utf-8").splitlines() if x]
    assert 150 <= len(convs) <= 300, f"{len(convs)} conversations; the course asks for 150-300"
    assert all([m["role"] for m in c["messages"]] == ["system", "user", "assistant"] for c in convs), "wrong roles"
    assert {c["messages"][0]["content"] for c in convs} == {SYSTEM_PROMPT}, "system prompt differs between lines"
    assert all(c.get("source") for c in convs), "every line needs a source"
    mock = (ROOT / "data" / "records.jsonl").exists() and '"mock": true' in (
        ROOT / "data" / "records.jsonl"
    ).read_text()
    return f"{len(convs)} conversations" + (" (built from MOCK records)" if mock else "")


@phase("8 Blind test")
def check_blind_test(args):
    import json

    path = ROOT / "data" / "test_blind.jsonl"
    if not path.exists():
        raise Pending("data/test_blind.jsonl not written yet (Alan)")
    tests = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    assert 15 <= len(tests) <= 20, f"{len(tests)} questions; the course asks for 15-20"
    # Two accepted formats: C5 ("expected") or build_blind_test.py ("category").
    boundary = [
        t for t in tests if t.get("expected") in ("redirect", "abstain") or t.get("category", "paddock") != "paddock"
    ]
    assert len(boundary) >= 4, f"only {len(boundary)} boundary questions; at least 4 needed"
    train = ROOT / "data" / "train.jsonl"
    if train.exists():
        seen = train.read_text(encoding="utf-8")
        leaked = [t["id"] for t in tests if t["question"] in seen]
        assert not leaked, f"test questions also appear in training data: {leaked}"
        names = {t["context"]["paddock"] for t in tests if t.get("context")} | {
            t["paddock"] for t in tests if t.get("paddock")
        }
        seen_paddocks = [n for n in names if f'"paddock": "{n}"' in seen]
        assert not seen_paddocks, f"test paddocks also appear in training data: {seen_paddocks}"
    return f"{len(tests)} questions, {len(boundary)} boundary"


@phase("9 Adapter")
def check_adapter(args):
    import json

    info = ROOT / "models" / "adapter" / "training_info.json"
    if not info.exists():
        raise Pending("no trained adapter yet (scripts/train_lora.py)")
    d = json.loads(info.read_text())
    return f"{d['train_examples']} examples, {d['steps_done']} steps, {d['seconds'] / 60:.1f} min, loss {d['final_train_loss']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="call the real APIs")
    ap.add_argument("--paddocks", default=str(ROOT / "config" / "paddocks.geojson"))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    checks = (
        check_env,
        check_paddocks,
        check_weather,
        check_satellite,
        check_records,
        check_rules_and_messages,
        check_training_data,
        check_blind_test,
        check_adapter,
    )
    for check in checks:
        check(args)
    width = max(len(n) for n, _, _ in RESULTS)
    for name, status, note in RESULTS:
        print(f"{name:<{width}}  {status:<7}  {note}")
    return 1 if any(s == "FAIL" for _, s, _ in RESULTS) else 0


if __name__ == "__main__":
    sys.exit(main())
