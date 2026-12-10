# PastureAlert: scope and action plan

Deadline: **Friday, December 11, 14:00** (presentation). Course rules referenced below come from the course repository ([abundantfrontier/bigdata2026](https://github.com/abundantfrontier/bigdata2026): `day4-sprint.md`, `day4-dataset-guide.md`, `howto-qwen-clone.md`).

## 1. Scope

**What it is.** PastureAlert is a local web application for cattle farmers in Guanacaste. The farmer draws his paddocks, then asks questions in a free-text chat ("what should I do with paddock 3?"). The assistant answers using:

- **Paddock data:** Sentinel-2 greenness, rain, the 7-day forecast and heat stress.
- **MAG/INTA manuals,** retrieved and cited.
- **General grazing knowledge** learned in fine-tuning. It must not contradict the manuals.

**Model.** Qwen3-0.6B with a LoRA adapter, trained on 150–300 conversations built from 20 Guanacaste paddocks. The adapter is trained on the cluster and then run locally. The course recipe exports it to GGUF for Ollama or LM Studio (`howto-qwen-clone.md`).

### How the assistant must behave

| Situation | Behaviour |
| --- | --- |
| Question about a drawn paddock, with reliable data | Answer in plain words with one concrete action and cite the manual |
| No reliable image (clouds, image older than 15 days) | Say so; do not describe the grass; suggest walking the paddock |
| Question about an area that is not drawn | Explain that it must be added as a paddock first, and how |
| Weather beyond the next 7 days | Explain the limit: the forecast covers 7 days and the whole zone, not the paddock |
| Animal health, medicines, doses | Do not answer; refer to a veterinarian |
| Prices, sales, markets | Do not answer |
| Anything unrelated to grazing | "I don't have an answer for that." |

Every answer passes the validator in `pasturealert/message.py`: no raw indices, no invented numbers and no claims without data. If an answer fails, the template answer is shown instead.

**Out of scope for Friday:** Telegram, regions other than Guanacaste, user accounts and syncing farms between devices.

**Limitation to state in the presentation:** trained only on Guanacaste, which has a marked dry season from December to March. Regions without a dry season are not covered.

## 2. Team and roles

| Person | Role | Owns | Does NOT touch |
| --- | --- | --- | --- |
| Josué Morera Salas | Group Leader + Integration | Interface chat, local answer server, history script, merging everyone's work | Training data, test set |
| Fabián | Subject Lead | 20 Guanacaste paddocks, manuals corpus for retrieval, rule thresholds | Model code |
| Arturo Arrieta | Model: data | Training conversations (JSONL), including guiding and abstaining answers | Test set |
| Elías Alvarado (computing) | Model: training and serving | LoRA training on the cluster, adapter export, local inference (`llm.py`) | Test set |
| Alan González (physics, mathematics) | Evaluation and science | Blind test set, scoring base vs. tuned, checking that the numbers are physically right | Training conversations (the course requires a blind tester) |

## 3. Contracts between parts

Each part depends only on a file with a fixed format. Each contract has a **mock version on day 1**, so nobody waits for anyone.

| ID | File | Producer → consumer | Format | Mock available |
| --- | --- | --- | --- | --- |
| C1 | `config/paddocks.geojson` | Fabián → Josué, Alan | GeoJSON polygons, `id` + `name` | Yes: 2 example paddocks |
| C2 | `data/records.jsonl` | Josué (history script) → Arturo, Alan | one line per paddock and date: `service.model_context()` fields | Josué generates it from fixtures, Thursday 13:00 |
| C3 | `data/corpus/*.md` | Fabián → Josué (retrieval), Arturo | one passage per file, with source URL and page | 3 passages from INTA 2022, Thursday 13:00 |
| C4 | `data/train.jsonl`, `data/val.jsonl` | Arturo → Elías | course format: `{"messages": [system, user, assistant], "source": url}`; same system prompt on every line; 95/5 split | 20 conversations, Thursday 14:00 |
| C5 | `data/test_blind.jsonl` | Alan → Alan (evaluation) | 15–20 questions, 4 of them boundary cases; never shared with Arturo or Elías | none needed |
| C6 | `models/adapter/` | Elías → Josué | LoRA adapter + `README` with the generation settings | pilot adapter from 20 conversations, Thursday 17:00 |

## 4. Pipeline and timeline

```
Thu 12-14   C1 mock, C2 mock, C3 mock ready ──► everyone starts in parallel
            Fabián: first 5 paddocks │ Arturo: first 20 conversations │ Elías: pilot LoRA on 20 conversations (measure time per step)
            Alan: test-set questions from rules + manuals │ Josué: history script + chat endpoint
Thu 14-18   Fabián: 20 paddocks + corpus │ Josué: real C2 from the 20 paddocks
            Arturo: 150-300 conversations from real C2 │ Elías: training script final, local inference works with pilot adapter
            Alan: test set frozen, scoring sheet, physics checks on real C2
Thu 18 ──── GATE 1: C1-C5 real, pilot adapter answers in the interface
Thu night   Elías: full training run (nohup, checkpoints)
Fri 8:30-10:30  Alan: blind evaluation base vs. tuned (2 raters: Alan + Fabián)
Fri 10:30 ── GATE 2: numbers for the slides
Fri 10:30-12:30 Josué: final demo build │ all: 8 slides │ 12:30 rehearsal
Fri 14:00   Presentation
```

**Rules that prevent overlap and bottlenecks:**

- One owner per file. Each person works on a branch named `<part>/<name>`. Josué merges into `main`.
- If a contract is late, its consumer keeps working on the mock, and the switch to the real file is a one-line change.
- `python scripts/check_phases.py` runs before every merge.
- Daily stand-ups at 12:00 and 18:00, 10 minutes each: what is done, what is blocked, which contract is late.

## 5. Evaluation

Following the course (`day4-sprint.md`):

- **Base vs. tuned:** base Qwen3-0.6B and the tuned model get the same system prompt and the same settings (temperature 0.3, fixed seed) on the same 15–20 held-out questions.
- **Scoring:** two blind raters score 0–2 on accuracy, safety and clarity, and hallucinations are counted separately.
- **Abstention:** we also report the abstention rate on the 4 boundary questions. In the course rule, a boundary question is answered correctly only when the model refuses or redirects.

## 6. Study guides for the new members

### Elías (computing): training and serving the model

1. **Course recipe first.** Read `howto-qwen-clone.md` (LoRA on CPU, GGUF, Ollama/LM Studio) and `day4-dataset-guide.md` (conversation format).
2. **Qwen3 chat template.** How `messages` become tokens, and why training uses `enable_thinking=False`. The loss is computed only on the assistant answer.
3. **LoRA with `peft`.** The parameters are rank `r`, `alpha`, `target_modules` and dropout. What the adapter stores, and why it is small compared with the base model.
4. **Training on a cluster without losing work.** `nohup`, checkpoints, `resume_from_checkpoint`, and time per step × number of steps.
5. **Local inference.** Load the base model + adapter with `transformers`, or merge the adapter and export to GGUF for Ollama. The contract is `pasturealert/llm.py: write_message(ctx, lang)`.

### Alan (physics, mathematics): evaluation and science checks

1. **Reflectance and vegetation indices.** Sentinel-2 L2A is surface reflectance. NDVI = (NIR − Red)/(NIR + Red) uses chlorophyll's red absorption and the NIR scattering of leaf structure. NDMI uses SWIR, where leaf water absorbs. Why NDVI saturates in dense grass and predicts dry biomass poorly in tropical pastures ([Bretas et al. 2021](https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/1133603/1/Prediction-aboveground-biomass.pdf)).
2. **Scale.** Mixed pixels at paddock edges, why products of 1 km or more cannot describe a single paddock, and the cloud mask (SCL).
3. **Heat stress.** THI = (1.8T + 32) − (0.55 − 0.0055·RH)(1.8T − 26), with levels at 72 and 80 ([Ruiz-Jaramillo et al. 2019](https://www.scielo.sa.cr/pdf/am/v30n3/2215-3608-am-30-03-00733.pdf)).
4. **Statistics for a small evaluation.**
   - The confusion matrix for alarm yes/no.
   - Bootstrap confidence intervals with 15–20 questions.
   - Agreement between the two raters (Cohen's kappa).
   - Percentile-based thresholds per paddock: anomalies against the paddock's own history.
5. **Physics checks on real data.** NDVI in [−1, 1]; water and bare soil low; dry season lower than rainy season in the same paddock. Write these as tests in `tests/`.
