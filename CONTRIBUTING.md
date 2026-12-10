# How to continue your part

## First time

```bash
bash setup.sh          # or: make setup
source .venv/bin/activate
make test && make check
```

## Who owns what

The full plan, contracts and timeline are in [docs/SCOPE_AND_PLAN.md](docs/SCOPE_AND_PLAN.md).

| Part | Owner | Files |
|---|---|---|
| Integration, interface chat, history script | Josué Morera Salas (Group Leader) | `web/`, `pasturealert/service.py`, `scripts/` |
| Training sites, manuals corpus, rules | Fabián (Subject Lead) | `config/paddocks.geojson`, `data/corpus/`, `pasturealert/rules.py` |
| Training conversations | Arturo Arrieta (Model: data) | `data/train.jsonl`, `data/val.jsonl` |
| LoRA training and local inference | Elías Alvarado (Model: training) | `pasturealert/llm.py`, `models/` |
| Blind test set, evaluation, physics checks | Alan González (Evaluation) | `data/test_blind.jsonl`, `tests/` |

## Rules for every change

1. **One change at a time,** with a test that shows it works.
2. **Run `make lint test check` before sharing.** All of them must pass.
3. **Explain why in the comments, not what.** Every threshold has its source next to it.
4. **No secrets in the code.** Tokens go in environment variables (`TELEGRAM_BOT_TOKEN`).
5. **One owner per file.** Work on a branch per part (`sites/fabian`, `data/arturo`, `model/elias`, `eval/alan`); Josué merges into `main`.

## Where things are

```
pasturealert/
  geo.py           paddock polygon checks (area, inside Costa Rica)
  sources/         one file per external API
  store.py         SQLite cache of every fetch
  service.py       collects all sources for a paddock (on demand or scheduled)
  rules.py         alert levels, with their sources
  message.py       plain-language messages + validator (the limits)
  llm.py           Qwen3 writer (to implement)
  telegram.py      sending messages
scripts/check_phases.py   PASS/FAIL per pipeline phase
tests/            unit, impact and limit tests
web/index.html    interface prototype (farmer + admin)
docs/             pipeline limits and API guide
```
