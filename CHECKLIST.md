# Course deliverables checklist

From the course page "Deliverables and team checklist". Status: ✅ done, 🟡 in progress, ⬜ not started.
Update this table when an item changes. `python scripts/check_phases.py` shows the state of the data and model items.

See [docs/HANDOFF.md](docs/HANDOFF.md) for the current status and who does what next.

## Before Friday

| # | Item | Owner | Status | Where |
|---|---|---|---|---|
| 1 | Project roles | Josué | ✅ | [docs/SCOPE_AND_PLAN.md](docs/SCOPE_AND_PLAN.md) §2 |
| 2 | Project plan with time frame | Josué | ✅ | [docs/SCOPE_AND_PLAN.md](docs/SCOPE_AND_PLAN.md) §4 |
| 3 | GitHub repo created | Josué | ✅ | this repository |
| 4 | Team members added to the repo | Josué | ✅ | GitHub → Settings → Collaborators |
| 5 | README: description and question | Josué | ✅ | [README.md](README.md) |
| 6 | README: pitch deck slide | Josué | ✅ | `docs/pitch_slide.png` + link in README |
| 7 | README: project plan | Josué | ✅ | [README.md](README.md) → Plan |
| 8 | README: team members section | everyone | 🟡 | [README.md](README.md) → Team |
| 9 | README: photo of each member | everyone | 🟡 | Josué, Elías, Allan done; Fabián, Arturo missing (`docs/team/raw/` + `scripts/team_photos.py`) |
| 10 | README: university of each member | everyone | ✅ | README → Team |
| 11 | README: contact of each member | everyone | 🟡 | Fabián, Arturo missing |
| 12 | Dataset collection or creation | Fabián (sites), Josué (history), Arturo (conversations) | 🟡 | `config/paddocks.geojson`, `data/records.jsonl`, `data/train.jsonl` |
| 13 | Base model testing (Qwen3-0.6B) | Alan | ⬜ | `scripts/run_model.py --tag base` → `results/answers_base.jsonl` |
| 14 | Fine-tuning | Elías, Arturo | ✅ | Kabré (CPT on manuals → SFT); packaged as GGUF |
| 15 | Model testing (base vs. fine-tuned) | Alan, Josué | 🟡 | `scripts/run_model.py --gguf …` (base and tuned), `scripts/compare.py` → `results/summary.md` |
| 16 | Hugging Face model upload | Elías | ⬜ | `scripts/upload_hf.py` (writes the model card) |
| 17 | Slides: team members | Josué | 🟡 | `docs/slides.pdf` |
| 18 | Slides: description and question | Josué | ✅ | |
| 19 | Slides: dataset description | Arturo | 🟡 | numbers from `scripts/build_conversations.py` output |
| 20 | Slides: compute resources | Elías | 🟡 | `models/adapter/training_info.json` |
| 21 | Slides: method | Elías | 🟡 | |
| 22 | Slides: test results | Alan | ⬜ | `results/summary.md` |
| 23 | Live demo plan | Arturo (laptop) | ✅ | [docs/DEMO.md](docs/DEMO.md); `python scripts/serve.py`, 4 questions: one paddock, one rain, one vet (redirect), one off-topic (abstain) |
| 24 | Repo: Hugging Face model URL | Elías | ⬜ | README |
| 25 | Repo: dataset (or link) | Arturo | 🟡 | `data/` |
| 26 | Repo: fine-tuning description and method | Elías | ⬜ | README → Method |
| 27 | Repo: slides as PDF | team | ⬜ | `docs/slides.pdf` |
| 28 | Repo: test results | Alan | ⬜ | `results/summary.md` |
| 29 | Practice 1 and 2, demo recording as backup | everyone | ⬜ | `docs/demo.mp4` (or link) |
| 30 | Hackathon deliverables form (one per team) | team | ⬜ | course page → deliverables form: question, HF model URL, GitHub URL, members |

## Commands for each step

```bash
python scripts/build_history.py --days 365        # C2 real records for the 20 paddocks (--mock for synthetic)
python scripts/build_conversations.py --n 250 --holdout 4   # C4 + data/holdout_records.jsonl for the blind test
python scripts/train_lora.py --max-steps 5        # pilot: seconds per step
python scripts/train_lora.py --epochs 2           # full run (nohup on the cluster)
python scripts/run_model.py --tag base            # 13
python scripts/run_model.py --tag tuned --adapter models/adapter   # 15
python scripts/compare.py sheet                   # scoring sheet for 2 blind raters
python scripts/compare.py summary --sheets results/scores_alan.csv results/scores_fabian.csv
# Friday setup: both models as GGUF through Ollama (same runtime, fair comparison)
ollama pull hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
ollama pull hf.co/<hf-user>/<repo>:Q8_0
python scripts/build_blind_test.py --template     # questions only about held-out paddocks
python scripts/run_model.py --tag base  --gguf hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
python scripts/run_model.py --tag tuned --gguf hf.co/<hf-user>/<repo>:Q8_0
PASTUREALERT_GGUF=hf.co/<hf-user>/<repo>:Q8_0 python scripts/serve.py   # demo with the fine-tuned model
python scripts/upload_hf.py --repo <hf-user>/pasturealert-qwen3-0.6b-lora   # 16
python scripts/serve.py                           # 23: demo on http://localhost:8000
```
