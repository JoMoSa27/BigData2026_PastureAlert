"""Local server for the interface: serves web/ and answers chat questions.

    python scripts/serve.py                                   # rules only (no model needed)
    PASTUREALERT_ADAPTER=models/adapter python scripts/serve.py   # with the fine-tuned Qwen3
    then open http://localhost:8000

GET  /api/farm   the paddocks of config/paddocks.geojson, each with its records from data/records.jsonl
POST /api/ask    {"question": "...", "lang": "es" | "en", "paddock_id": "3" | null, "date": "YYYY-MM-DD" | null}
  -> {"answer": "...", "kind": "paddock" | "vet" | ..., "mode": "model" | "rules", "validator_errors": [...]}
     The server looks up the record itself (latest date if "date" is missing), so the model gets
     exactly the context it was trained on. A paddock without records gets a "no data yet" answer.
GET  /api/system   CPU and memory of the machine and of each model process (Linux /proc)
POST /api/message  {"paddock_id": "3", "date": ..., "lang": ...} -> {"message": "..."}  first chat bubble

Comparing models (paddocks.html): register each GGUF model with --model NAME=TAG, where TAG is an
Ollama model name or the URL of a llama.cpp llama-server (http://127.0.0.1:8081),
    python scripts/serve.py --model base=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0 \
                            --model es=hf.co/<user>/<repo-es>:Q8_0 --model en=hf.co/<user>/<repo-en>:Q8_0
and add "model": NAME (or "rules") to /api/ask. Each model gets the same system prompt, context and
settings (model_io.GEN_SETTINGS). Its raw text is returned with the validator's findings instead of
being replaced by the template, so the differences between models stay visible.

Only the standard library is needed for the rules mode. Runs on the farmer's machine or a
cluster node; nothing is sent to external services.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert import bot_like, chat, geo, llm, message, model_io, rules, service  # noqa: E402

PADDOCKS = ROOT / "config" / "paddocks.geojson"
RECORDS = ROOT / "data" / "records.jsonl"
HOLDOUT = ROOT / "data" / "holdout_records.jsonl"  # paddocks kept out of training (blind test)
MODELS: dict[str, str] = {}  # name -> Ollama model tag, from --model NAME=TAG
MODEL_LABELS = {"base": "Qwen3 base", "es": "Fine-tuned ES", "en": "Fine-tuned EN"}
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
    holdout = set()
    if HOLDOUT.exists():
        holdout = {json.loads(x)["paddock"] for x in HOLDOUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    for p in paddocks:
        p["holdout"] = p["name"] in holdout
    mock = any(r.get("mock") for p in paddocks for r in p["records"])
    models = [{"name": "rules", "label": "Rules (no model)"}]
    models += [{"name": n, "label": MODEL_LABELS.get(n, n), "tag": t} for n, t in MODELS.items()]
    return {
        "paddocks": paddocks,
        "mock": mock,
        "thresholds": rules.THRESHOLDS,
        "context_keys": llm.CONTEXT_KEYS,
        "models": models,
    }


_CPU_PREV: dict[str, tuple[float, float]] = {}  # key -> (busy seconds, wall time) at the last call


def _cpu_pct(key: str, busy: float, cores: int = 1) -> float | None:
    """CPU use since the previous call, in % of `cores` cores."""
    now = time.monotonic()
    prev = _CPU_PREV.get(key)
    _CPU_PREV[key] = (busy, now)
    if prev is None or now <= prev[1]:
        return None
    return round(100 * (busy - prev[0]) / (now - prev[1]) / cores, 1)


def _proc_usage(pid: int) -> tuple[float, int]:
    """(CPU seconds used, resident memory in MB) of one process, from /proc."""
    tick = os.sysconf("SC_CLK_TCK")
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    busy = (int(fields[11]) + int(fields[12])) / tick  # utime + stime
    rss = next(int(x.split()[1]) for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS"))
    return busy, rss // 1024


def _llama_pids() -> dict[int, int]:
    """port -> pid of every running llama-server, read from the process command lines."""
    out = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if args and args[0].endswith(b"llama-server") and b"--port" in args:
            out[int(args[args.index(b"--port") + 1])] = int(d.name)
    return out


def system_usage() -> dict:
    """How hard the machine running the models is working: whole machine and each model process."""
    if not Path("/proc/stat").exists():
        return {"available": False}
    cores = os.cpu_count() or 1
    cpu = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    tick = os.sysconf("SC_CLK_TCK")
    busy_all = (sum(cpu) - cpu[3] - cpu[4]) / tick  # everything but idle and iowait
    mem = {x.split(":")[0]: int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()}
    total, avail = mem["MemTotal"] // 1024, mem["MemAvailable"] // 1024
    procs = [{"name": "server", "label": "Web server (serve.py)", "pid": os.getpid()}]
    pids = _llama_pids()
    for name, tag in MODELS.items():
        port = urllib.parse.urlparse(tag).port if tag.startswith("http") else None
        procs.append({"name": name, "label": MODEL_LABELS.get(name, name), "pid": pids.get(port)})
    for p in procs:
        if p["pid"] is None:
            p.update(cpu_pct=None, ram_mb=None, running=False)
            continue
        try:
            busy, rss = _proc_usage(p["pid"])
            p.update(cpu_pct=_cpu_pct(f"pid{p['pid']}", busy), ram_mb=rss, running=True)
        except (OSError, StopIteration, ValueError):
            p.update(cpu_pct=None, ram_mb=None, running=False)
    return {
        "available": True,
        "cores": cores,
        "cpu_pct": _cpu_pct("all", busy_all, cores),
        "load_1min": round(os.getloadavg()[0], 2),
        "ram_total_mb": total,
        "ram_used_mb": total - avail,
        "processes": procs,
    }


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


def rules_answer(question: str, ctx: dict | None, lang: str) -> dict:
    """The rule-based answer (template or fixed boundary answer), without any model."""
    kind = chat.route(question)
    if kind != "paddock":
        text = chat.BOUNDARY_ANSWERS[lang][kind]
    elif ctx is None:
        text = chat.BOUNDARY_ANSWERS[lang]["no_paddock"]
    else:
        text = message.paddock_message(ctx, lang)
    return {"answer": text, "kind": kind, "mode": "rules", "model": "rules", "validator_errors": []}


LAST_TIMINGS: dict[str, dict] = {}  # llama-server URL -> token counts of its last answer


def llamacpp_generate(url: str, messages: list[dict], timeout: float = 180) -> str:
    """One answer from a GGUF model served by llama.cpp (llama-server), with model_io.GEN_SETTINGS.

    Same settings as model_io.ollama_generate; enable_thinking=False goes to the Qwen3 chat template.
    """
    s = model_io.GEN_SETTINGS
    body = {
        "messages": messages,
        "temperature": s["temperature"],
        "top_p": s["top_p"],
        "max_tokens": s["max_new_tokens"],
        "seed": s["seed"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - one readable message for the interface
        raise RuntimeError(f"llama-server at {url} did not answer ({e}). Is it running?") from e
    text = reply["choices"][0]["message"]["content"]
    t = reply.get("timings") or {}
    LAST_TIMINGS[url] = {
        "tokens": t.get("predicted_n"),
        "tokens_per_s": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
        "prompt_tokens": t.get("prompt_n"),
    }
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # empty think block, if any


def model_answer(name: str, question: str, ctx: dict | None, lang: str) -> dict:
    """One registered model's raw answer, with the validator's findings (not replaced by the template)."""
    if name == "rules":
        return rules_answer(question, ctx, lang)
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; start serve.py with --model {name}=<ollama tag or llama-server URL>")
    kind = chat.route(question)
    messages = [
        {"role": "system", "content": llm.SYSTEM_PROMPT},
        {"role": "user", "content": llm.user_turn(ctx, question)},
    ]
    t0 = time.perf_counter()
    try:
        tag = MODELS[name]
        text = llamacpp_generate(tag, messages) if tag.startswith("http") else model_io.ollama_generate(tag, messages)
    except RuntimeError as e:
        return {"answer": "", "kind": kind, "mode": "error", "model": name, "error": str(e), "validator_errors": []}
    errs = message.validate(text, ctx, lang) if kind == "paddock" and ctx is not None else []
    speed = LAST_TIMINGS.get(tag, {}) if tag.startswith("http") else {}
    return {
        **speed,
        "answer": text,
        "kind": kind,
        "mode": "model",
        "model": name,
        "seconds": round(time.perf_counter() - t0, 1),
        "validator_errors": errs,
    }


def ask(body: dict) -> dict:
    question = str(body.get("question", "")).strip()[:500]
    lang = body.get("lang") if body.get("lang") in ("es", "en") else "es"
    if "paddock_id" not in body:  # older interface: it sends its own paddock numbers
        return chat.answer(question, context_from_interface(body.get("paddock")), lang)
    p, rec = find_record(body.get("paddock_id"), body.get("date"))
    if body.get("model") == "bot":  # like Arturo's Telegram bot: routes, training templates, validators
        url = lambda k: MODELS.get(k) if str(MODELS.get(k, "")).startswith("http") else None  # noqa: E731
        result = bot_like.answer(question, rec, lang, url(lang), url("base"))
        result.update(kind=result["route"], mode=result["origin"], model="bot")
    elif body.get("model") == "app":  # what the app sends: fine-tuned model of the language, validated
        result = app_answer(question, rec, lang)
    elif body.get("model"):  # comparison: one named model, raw answer
        result = model_answer(str(body["model"]), question, rec, lang)
    else:
        result = chat.answer(question, rec, lang)
    if p is not None and rec is None and result["kind"] == "paddock":
        result["answer"] = NO_DATA[lang]  # a study paddock whose data has not been downloaded yet
    return result


def app_answer(question: str, rec: dict | None, lang: str) -> dict:
    """The app's answer: the fine-tuned model of the same language (--model es / en), checked by the
    validator; when the validator rejects it (or the model fails) the farmer gets the rules template.
    Questions outside the app's scope get the fixed boundary answer, as in chat.answer."""
    if lang not in MODELS or rec is None or chat.route(question) != "paddock":
        return {**chat.answer(question, rec, lang), "model": "app"}
    r = model_answer(lang, question, rec, lang)
    if r["mode"] == "error" or r["validator_errors"] or not r["answer"].strip():
        return {
            **r,
            "model": "app",
            "mode": "template",
            "answer": message.paddock_message(rec, lang),
            "model_answer": r["answer"] or r.get("error", ""),
        }
    return {**r, "model": "app", "mode": "model"}


def first_message(body: dict) -> dict:
    lang = body.get("lang") if body.get("lang") in ("es", "en") else "es"
    p, rec = find_record(body.get("paddock_id"), body.get("date"))
    return {"message": message.paddock_message(rec, lang) if rec else NO_DATA[lang]}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - name required by http.server
        if self.path == "/api/farm":
            self._reply(lambda: load_farm())
        elif self.path == "/api/system":
            self._reply(system_usage)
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
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=TAG",
        help="a GGUF model: an Ollama name (base=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0) or a llama-server URL "
        "(es=http://127.0.0.1:8082); repeatable",
    )
    args = ap.parse_args()
    PADDOCKS, RECORDS = Path(args.paddocks), Path(args.records)
    for spec in args.model:
        name, sep, tag = spec.partition("=")
        if not sep or not name or not tag or name == "rules":
            ap.error(f"--model expects NAME=TAG (NAME not 'rules'), got {spec!r}")
        MODELS[name] = tag
    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=str(ROOT / "web")))
    print(f"PastureAlert on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    for name, tag in MODELS.items():
        print(f"  model {name}: {tag}" + ("" if tag.startswith("http") else f" (Ollama at {model_io.OLLAMA_URL})"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
