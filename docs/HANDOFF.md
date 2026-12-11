# Handoff (Josué, Friday Dec 11, 10:20)

Josué leaves the project here. This page is everything the team needs to finish without him.
Presentation: **Friday 14:00**, 7 minutes. Checklist: [CHECKLIST.md](../CHECKLIST.md).

## 1. What is done

| Part | Status | Where |
|---|---|---|
| 20 Guanacaste paddocks | done (169.5 ha) | `config/paddocks.geojson` (private locations: never publish the polygons) |
| One year of real data | done: 761 cloud-free records, Dec 2025 to Nov 2026 | `data/records.jsonl` |
| Training set | done: 250 conversations from the real data, 4 paddocks held out (GTE-01, 04, 08, 09) | `data/train.jsonl`, `data/val.jsonl`, `data/holdout_records.jsonl` |
| Blind test | regenerated: questions only about the 4 held-out paddocks | `data/test_blind.jsonl` |
| Fine-tuning | done on Kabré by Arturo (CPT on manuals, then SFT), packaged as GGUF | Arturo's Kabré folder / Hugging Face |
| App + chat | done; uses the GGUF through Ollama, falls back to rules if Ollama is down | `scripts/serve.py`, `pasturealert/llm.py` |
| Figures | 7 of 10 done; 08 to 10 appear when the evaluation exists | `figures/`, `scripts/make_figures.py` |
| GitHub Pages | workflow ready (map and app; the chat needs a server) | `.github/workflows/pages.yml` |
| Slides | draft of 11 slides with speaker notes and timing | Canva, "PastureAlert · Final presentation (draft)" (ask Josué to share the edit link if you lost it) |

## 2. What is left, by person

**Arturo** (demo laptop)
1. Follow [docs/DEMO.md](DEMO.md): copy the GGUF from Kabré, `ollama create pasturealert`, run `serve.py` and the Cloudflare tunnel.
2. Run the comparison on the same laptop and push `results/`:
   ```bash
   python scripts/run_model.py --tag base  --gguf qwen3:0.6b
   python scripts/run_model.py --tag tuned --gguf pasturealert
   python scripts/compare.py sheet
   ```
3. Put the Hugging Face repo URL in the README ("Hugging Face model") and on the last slide.
4. Confirm for the "Teaching the model" slide: GPU and node on Kabré, training time, LoRA r / alpha / epochs / learning rate, examples per stage, exact NLLB model, and whether the corpus is 309 of 405 documents.
5. Photo + contact for the README and the team slide.

**Allan**
1. `git pull`: the blind test was regenerated (the previous one asked about mock paddocks and one question was also in the training data). Fill `rater1_alarm` again.
2. Score the anonymous sheet from `compare.py sheet` with Fabián (second rater), then
   `python scripts/compare.py summary --sheets results/scores_allan.csv results/scores_fabian.csv`
   and `python scripts/make_figures.py` (figures 09 and 10). Paste `results/summary.md` in the README.
3. Results slide: replace the placeholder with figure 10 and the one number that matters.

**Elías**
1. README "Computational resources" and "Method": hardware, time, LoRA settings (from `training_info.json` or Arturo).
2. Model card on Hugging Face (`scripts/upload_hf.py --card-only` writes it from the README data).

**Fabián**
1. Photo + contact. Second rater for the blind test.
2. Say which tool he used to choose the paddocks (slide 5 says "high-resolution satellite imagery").

**Everyone**
- Rehearse with the speaker notes (each slide says who talks and the time).
- Record the 4 demo questions as a backup video (checklist #29).
- Export the slides as PDF to `docs/slides.pdf` (#27) and send the deliverables form (#30).

## 3. Known issues and open decisions

- **The adapter was trained with the old mock `train.jsonl`.** It still learned the format and the redirects (the paddock data arrives in the question), but if there is time, retrain the SFT stage with the current `data/train.jsonl`.
- **Heat dominates the overall alert level.** THI is severe in 86% of the weeks, so 91% of the records come out "critical" overall, while the grass label is balanced (56% good, 40% critical). See `figures/06_label_balance.png`. Proposed fix: let the overall level follow the grass and give heat as separate advice (`pasturealert/rules.py`). Decide before the next training run; mention it as a limitation in the talk.
- **Thresholds differ** between `rules.py` (NDVI 0.40 all year, THI 80, rain 25 mm) and Arturo's `reglas.json` (seasonal NDVI, THI 79, rain 50 mm). Use one source of truth.
- **Privacy:** paddock codes only (GTE-01 to GTE-20), no owner or farm names; `figures/01_study_area.*` is ignored by git on purpose.
- **Tokens** (HF_TOKEN) only in environment variables, never in code.

## 4. Useful commands

```bash
source .venv/bin/activate
python -m pytest -q && python scripts/check_phases.py   # everything should PASS except 3-5 (need --live) and 9
python scripts/make_figures.py                         # rebuild all figures
python scripts/team_photos.py                          # circular portraits from docs/team/raw/<name>.jpg
```

Contact: josue.morerasalas@ucr.ac.cr
