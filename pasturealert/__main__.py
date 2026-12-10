"""Command line.

python -m pasturealert record 3            # one paddock, on demand (uses cache if fresh)
python -m pasturealert record 3 --force    # ignore the cache
python -m pasturealert refresh             # fetch every paddock now
python -m pasturealert schedule --hours 6  # agent loop: refresh every 6 hours
python -m pasturealert export              # write data/latest.json for the interface
python -m pasturealert message 3 --lang es # the farmer message for one paddock
python -m pasturealert summary --lang es   # one paragraph for the whole farm (owner view)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .message import farm_summary, safe_message
from .service import get_record, load_paddocks, model_context, refresh_all
from .store import Store


def main() -> None:
    ap = argparse.ArgumentParser(prog="pasturealert")
    ap.add_argument("--paddocks", default="config/paddocks.geojson")
    ap.add_argument("--db", default="data/pasturealert.sqlite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("paddock_id")
    r.add_argument("--force", action="store_true")
    r.add_argument("--context", action="store_true", help="print only what the model receives")
    sub.add_parser("refresh")
    s = sub.add_parser("schedule")
    s.add_argument("--hours", type=float, default=6)
    e = sub.add_parser("export")
    e.add_argument("--out", default="data/latest.json")
    m = sub.add_parser("message")
    m.add_argument("paddock_id")
    m.add_argument("--lang", default="es", choices=["es", "en"])
    sm = sub.add_parser("summary")
    sm.add_argument("--lang", default="es", choices=["es", "en"])
    a = ap.parse_args()

    store = Store(a.db)
    paddocks = load_paddocks(a.paddocks)

    if a.cmd == "record":
        p = next(x for x in paddocks if x.id == a.paddock_id)
        rec = get_record(store, p, force=a.force)
        print(json.dumps(model_context(rec) if a.context else rec, indent=2, ensure_ascii=False, default=str))
    elif a.cmd == "refresh":
        for rec in refresh_all(store, paddocks):
            print(rec["paddock"], rec["decision"]["level"], rec["decision"]["reasons"])
    elif a.cmd == "schedule":
        while True:
            print(time.strftime("%Y-%m-%d %H:%M"), "refreshing", len(paddocks), "paddocks", flush=True)
            refresh_all(store, paddocks)
            time.sleep(a.hours * 3600)
    elif a.cmd == "export":
        recs = [get_record(store, p) for p in paddocks]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([model_context(r) for r in recs], indent=2, ensure_ascii=False, default=str))
        print("wrote", a.out)
    elif a.cmd == "message":
        p = next(x for x in paddocks if x.id == a.paddock_id)
        text, _ = safe_message(model_context(get_record(store, p)), a.lang)
        print(text)
    elif a.cmd == "summary":
        ctxs = [model_context(get_record(store, p)) for p in paddocks]
        print(farm_summary(ctxs, a.lang))
        for c in ctxs:
            print()
            print(safe_message(c, a.lang)[0])


if __name__ == "__main__":
    main()
