"""Local server for the interface: serves web/ and answers chat questions.

    python scripts/serve.py                                   # rules only (no model needed)
    PASTUREALERT_ADAPTER=models/adapter python scripts/serve.py   # with the fine-tuned Qwen3
    then open http://localhost:8000

POST /api/ask   {"question": "...", "lang": "es" | "en", "paddock": {...interface paddock...} | null}
  -> {"answer": "...", "kind": "paddock" | "vet" | ..., "mode": "model" | "rules", "validator_errors": [...]}

Only the standard library is needed for the rules mode. Runs on the farmer's machine or a
cluster node; nothing is sent to external services.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert import chat, rules  # noqa: E402


def context_from_interface(p: dict | None) -> dict | None:
    """Turn the interface's paddock object into the context the model and rules use."""
    if not p:
        return None
    ndvi, valid = p.get("ndvi"), p.get("valid") or 0
    img = p.get("img")
    try:
        age = (dt.date.today() - dt.date.fromisoformat(img)).days
    except (TypeError, ValueError):
        age = None
    rec = {
        "sentinel2": {"reliable": ndvi is not None and valid >= 60, "ndvi_mean": ndvi},
        "weather": {"forecast_7d_mm": p.get("fc7"), "thi_max_next_7d": p.get("thi") or None},
    }
    return {
        "paddock": str(p.get("name", "")).split(" · ")[0],
        "image_date": img,
        "image_age_days": age,
        "ndvi_mean": ndvi,
        "ndvi_delta_15d": p.get("dndvi"),
        "valid_pixels_pct": valid,
        "rain_7d_mm": p.get("rain7"),
        "forecast_7d_mm": p.get("fc7"),
        "thi_max_next_7d": p.get("thi") or None,
        "rule_decision": rules.decide(rec, age),
    }


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - name required by http.server
        if self.path != "/api/ask":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            question = str(body.get("question", "")).strip()[:500]
            lang = body.get("lang") if body.get("lang") in ("es", "en") else "es"
            result = chat.answer(question, context_from_interface(body.get("paddock")), lang)
            data, code = json.dumps(result, ensure_ascii=False).encode(), 200
        except Exception as e:  # noqa: BLE001 - report the error to the interface
            data, code = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(ROOT / "web")))
    print(f"PastureAlert on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
