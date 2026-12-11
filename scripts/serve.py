"""Local server for the interface: serves web/ and answers chat questions.

    python scripts/serve.py                                   # rules only (no model needed)
    PASTUREALERT_ADAPTER=models/adapter python scripts/serve.py   # with the fine-tuned Qwen3
    then open http://localhost:8000

GET  /api/farm   the paddocks of config/paddocks.geojson, each with its records from data/records.jsonl
POST /api/ask    {"question": "...", "lang": "es" | "en", "paddock_id": "3" | null, "date": "YYYY-MM-DD" | null}
  -> {"answer": "...", "kind": "paddock" | "vet" | ..., "mode": "model" | "rules", "validator_errors": [...]}
     The server looks up the record itself (latest date if "date" is missing), so the model gets
     exactly the context it was trained on. A paddock without records gets a "no data yet" answer.
POST /api/message  {"paddock_id": "3", "date": ..., "lang": ...} -> {"message": "..."}  first chat bubble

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

from pasturealert import chat, geo, llm, message, rules, service  # noqa: E402

PADDOCKS = ROOT / "config" / "paddocks.geojson"
RECORDS = ROOT / "data" / "records.jsonl"
NO_DATA = {
    "es": "Todavía no tengo datos de este potrero. Le aviso cuando llegue la primera imagen clara.",
    "en": "I have no data for this paddock yet. I will tell you when the first clear image arrives.",
}


def load_farm(paddocks_path: Path | None = None, records_path: Path | None = None) -> dict:
    """The study paddocks and their records (C1 + C2), read fresh on every call.

    Records are matched to paddocks by name, as build_history.py writes them.
    Polygons go out as [lat, lon] for Leaflet.
    """
    paddocks_path = Path(paddocks_path or PADDOCKS)
    records_path = Path(records_path or RECORDS)
    by_name: dict[str, list[dict]] = {}
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_name.setdefault(r["paddock"], []).append(r)
    paddocks = []
    for p in service.load_paddocks(paddocks_path, strict=False):
        recs = sorted(by_name.get(p.name, []), key=lambda r: r["date"])
        paddocks.append(
            {
                "id": p.id,
                "name": p.name,
                "area_ha": round(geo.area_ha(p.polygon), 1),
                "polygon": [[lat, lon] for lon, lat in p.polygon],
                "centroid": list(p.centroid),
                "records": recs,
            }
        )
    mock = any(r.get("mock") for p in paddocks for r in p["records"])
    return {"paddocks": paddocks, "mock": mock, "thresholds": rules.THRESHOLDS, "context_keys": llm.CONTEXT_KEYS}


def find_record(paddock_id: str | None, date: str | None) -> tuple[dict | None, dict | None]:
    """(paddock, record) for the farmer's choice; the latest record when no date is given."""
    if paddock_id is None:
        return None, None
    p = next((x for x in load_farm()["paddocks"] if x["id"] == str(paddock_id)), None)
    if p is None or not p["records"]:
        return p, None
    rec = next((r for r in p["records"] if r["date"] == date), None) if date else None
    return p, rec or p["records"][-1]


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


def ask(body: dict) -> dict:
    question = str(body.get("question", "")).strip()[:500]
    lang = body.get("lang") if body.get("lang") in ("es", "en") else "es"
    if "paddock_id" not in body:  # older interface: it sends its own paddock numbers
        return chat.answer(question, context_from_interface(body.get("paddock")), lang)
    p, rec = find_record(body.get("paddock_id"), body.get("date"))
    result = chat.answer(question, rec, lang)
    if p is not None and rec is None and result["kind"] == "paddock":
        result["answer"] = NO_DATA[lang]  # a study paddock whose data has not been downloaded yet
    return result


def first_message(body: dict) -> dict:
    lang = body.get("lang") if body.get("lang") in ("es", "en") else "es"
    p, rec = find_record(body.get("paddock_id"), body.get("date"))
    return {"message": message.paddock_message(rec, lang) if rec else NO_DATA[lang]}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - name required by http.server
        if self.path == "/api/farm":
            self._reply(lambda: load_farm())
        else:
            super().do_GET()

    def do_POST(self):  # noqa: N802 - name required by http.server
        routes = {"/api/ask": ask, "/api/message": first_message}
        if self.path not in routes:
            self.send_error(404)
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._reply(lambda: routes[self.path](json.loads(raw or b"{}")))  # bad JSON -> error reply

    def _reply(self, make):
        try:
            data, code = json.dumps(make(), ensure_ascii=False).encode(), 200
        except Exception as e:  # noqa: BLE001 - report the error to the interface
            data, code = json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    import argparse

    global PADDOCKS, RECORDS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--paddocks", default=str(PADDOCKS), help="paddock polygons (C1)")
    ap.add_argument("--records", default=str(RECORDS), help="records per paddock and date (C2)")
    args = ap.parse_args()
    PADDOCKS, RECORDS = Path(args.paddocks), Path(args.records)
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(ROOT / "web")))
    print(f"PastureAlert on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
