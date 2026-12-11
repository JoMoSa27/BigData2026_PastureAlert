# BigData2026_PastureAlert

BIG DATA 2026 FINAL PROJECT - Satellite pasture alerts for Costa Rican cattle farmers: Sentinel-2 greenness + weather + MAG/INTA grazing rules, answered in a local chat by a fine-tuned Qwen3-0.6B. Focus: Guanacaste.

Capstone project of the Costa Rica Big Data School 2026 ("From Tokens to Inference", CeNAT). Deliverables tracker: [CHECKLIST.md](CHECKLIST.md).

## Project description

PastureAlert is a local web app for cattle farmers in Guanacaste. A farm owner whose workers run the farm draws his paddocks on a map and asks, in his own words, how they are and what to do.

The assistant answers from that paddock's data:
- greenness from Sentinel-2,
- rain of the last 7 days and the 7-day forecast,
- heat stress for the cattle,
- grazing rules from Costa Rica's MAG/INTA guides.

It answers in plain words, with no raw indices. It redirects questions about animal health and prices, and it says so when it has no data or no answer.

The answers come from Qwen3-0.6B fine-tuned with LoRA on Kabré in two stages: first on 309 papers and manuals about tropical pastures, then on questions about the grazing rules and on farmer conversations built from example paddocks. The 20 real Guanacaste paddocks were not used for training: their data reach the model only when it answers, and they are the source of the blind test. Every answer passes a validator before the farmer sees it. If it fails, the app uses the rule-based answer.

## The question

**Can a LoRA-tuned local model decide when to alert a farmer and explain why?**

This is the question on our pitch slide. It is the one the deliverables form asks for.

## Pitch slide

![PastureAlert pitch slide](docs/pitch_slide.png)

Pitch proposed by Fabián Díaz Sánchez, updated to what the team built: the rules set each paddock's level and the fine-tuned model explains it, in a local web app and a Telegram bot. The 0.40 NDVI alarm is an example rule (see [Grazing rules](#grazing-rules-and-their-sources)).

## How it works

```
paddock polygon → Sentinel-2 + weather → per-paddock numbers → MAG/INTA rules → Qwen3 + LoRA → validator → chat answer
```

1. **Satellite and weather.** Sentinel-2 L2A (10–20 m) for each paddock polygon, and Open-Meteo weather for the zone around the farm.
2. **Per-paddock numbers.** Mean NDVI and NDMI, the share of valid pixels, and the change over about 15 days. Clouds are masked with the Sentinel-2 scene classification (SCL).
3. **Rules.** Thresholds with their sources decide the level: green, yellow, red, or grey when there is no reliable image.
4. **Model.** The fine-tuned Qwen3-0.6B answers the farmer's question from that context.
5. **Validator.** It blocks raw indices, invented numbers and claims made without data. If the answer fails, the rule-based answer is shown instead.

The stages and their limits are described in [docs/PIPELINE.md](docs/PIPELINE.md), and the APIs in [docs/APIS.md](docs/APIS.md).

### What the assistant does not answer

| Question | Behaviour |
| --- | --- |
| Animal health, medicines, doses | Refers the farmer to a veterinarian |
| Prices and sales | Says it has no such information |
| An area that is not drawn | Explains that the area must be added first |
| Weather beyond 7 days | Explains that the forecast covers 7 days and the whole zone |
| Unrelated questions | "I don't have an answer for that." |

## Data sources

| Source | What | Resolution | Access |
| --- | --- | --- | --- |
| [Sentinel-2 L2A, Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) | NDVI, NDMI, cloud mask | 10–20 m, about every 5 days | `pystac-client` + `odc-stac`, no account to read |
| [Open-Meteo](https://open-meteo.com/en/docs) and [historical API](https://open-meteo.com/en/docs/historical-weather-api) | Rain, forecast, temperature, humidity | model grid (zone) | HTTP, no key for non-commercial use |

## Grazing rules and their sources

| Rule | Source |
| --- | --- |
| Graze at most 3 days (ideally 1); rest 35–60 days depending on the grass; at most 3 AU/ha | [INTA 2022](https://www.mag.go.cr/bibliotecavirtual/L01-9818.pdf) |
| Heat stress: THI 72–79 moderate, 80–89 severe, applied to the **mean hourly THI of the next 7 days** (the hourly maximum was above 80 in 86% of the real records); THI = (1.8T + 32) − (0.55 − 0.0055·RH)(1.8T − 26) | [Ruiz-Jaramillo et al. 2019](https://www.scielo.sa.cr/pdf/am/v30n3/2215-3608-am-30-03-00733.pdf) |
| Alarm if NDVI is below 0.40 | Example rule from the team pitch. To be replaced by each paddock's own monthly percentiles: Costa Rica has no official NDVI threshold for pastures. |

## Dataset

| Part | File | Status |
| --- | --- | --- |
| 20 paddocks in Guanacaste, chosen by the Subject Lead ([criteria](docs/SITE_SELECTION.md)) | `config/paddocks.geojson` | in progress (2 examples now) |
| One record per paddock and clear Sentinel-2 date, with the weather around it | `data/records.jsonl` | mock now; real after the 20 paddocks |
| Manual passages used for citations | `data/corpus/` | starting set of 5 |
| Training conversations in the course format: 150–300, 95/5 split, about 20% redirect/abstain cases | `data/train.jsonl`, `data/val.jsonl` | pipeline works on mock data |
| Blind test set (15–20 questions, 4+ boundary), written without seeing the training data | `data/test_blind.jsonl` | to do |

## Method

| Setting | Value |
| --- | --- |
| Base model | Qwen/Qwen3-0.6B |
| Method | LoRA (r=8, alpha=16, dropout 0.05, on the attention projections); loss only on the assistant answer; `enable_thinking=False` |
| Training | `scripts/train_lora.py`; the settings and time are saved to `models/adapter/training_info.json` |
| Evaluation | base vs. fine-tuned, same system prompt, temperature 0.3, fixed seed; two blind raters score 0–2 on accuracy, safety and clarity, and count hallucinations |

## Computational resources

The computational infrastructure used for this project is
the Kabré supercomputer at the National Center for High
Technology (CeNAT), Costa Rica. GPU computing resources
are provided by the Nukwä nodes.

El entrenamiento se realizó en el clúster Kabré (CeNAT) en dos etapas:
- **CPT (Continued Pre-Training)**: V100 32GB. ~53.5 minutos (español) y ~42.6 minutos (inglés).
- **SFT (Supervised Fine-Tuning)**: L40S. ~2.6 minutos (español) y ~1.4 minutos (inglés).

![Curvas de pérdida](docs/loss_curves.png)

### Hardware infrastructure

The Nukwä infrastructure consists of 11 GPU computing nodes
with two hardware configurations:

| Specification | NVIDIA Tesla V100 | NVIDIA L40S |
| --- | --- | --- |
| Available nodes | 4 | 7 |
| GPUs per node | 1 | 1 |
| GPU architecture | Volta | Ada Lovelace |
| CPU cores per node | 24 | 20 |
| CPU frequency | 2.20 GHz | 2.00 GHz |
| Threads per core | 1 | 1 |
| System RAM per node | 32 GB | 256 GB |

### Fine-tuning environment

| Specification | Value |
| --- | --- |
| Supercomputer | Kabré |
| Computing nodes | Nukwä |
| GPU | NVIDIA L40S |
| GPU memory (VRAM) | 48 GB |
| Number of GPUs | 1 |
| CPU cores | 20 |
| CPU frequency | 2.00 GHz |
| System RAM | 256 GB |
| Base model | Qwen/Qwen3-0.6B |
| Fine-tuning method | LoRA |
| Training time | Pending |

Training configuration and execution time are recorded in
`models/adapter/training_info.json`.

## Test results

El modelo se evaluó con 40 preguntas por idioma que nunca vio durante el entrenamiento. La métrica clave es el "% ok automático", que mide cuántas respuestas fueron perfectas y pasaron el validador sin usar las reglas como red de seguridad.

![Resultados de evaluación](docs/bar_chart.png)

| idioma | modelo | % números clave | % nivel correcto | % ok automático |
|---|---|---|---|---|
| es | Base Qwen3-0.6B | 4.3 | 30.0 | 11.4 |
| es | Ajustado v1 | 13.0 | 20.0 | 14.3 |
| es | **Ajustado v2** | **34.8** | **20.0** | **28.6** |
| en | Base Qwen3-0.6B | 8.7 | 40.0 | 20.0 |
| en | Ajustado v1 | 13.0 | 40.0 | 20.0 |
| en | **Ajustado v2** | **30.4** | **40.0** | **31.4** |

El ajuste v2 multiplicó por 8 la capacidad del modelo base de retener "números clave" en español (de 4.3% a 34.8%) y más que duplicó el éxito automático. Para la evaluación estadística detallada (matriz de confusión, intervalo de confianza y Kappa), ver `results/summary.md`.

## Hugging Face model

TODO (Elías): URL after `scripts/upload_hf.py`.

## Quick start

```bash
bash setup.sh                                  # venv, dependencies, lint, tests, phase checks
source .venv/bin/activate
python scripts/serve.py                        # interface + chat on http://localhost:8000
PASTUREALERT_ADAPTER=models/adapter python scripts/serve.py   # same, with the fine-tuned model
python scripts/check_phases.py                 # PASS / FAIL / PENDING for each phase
```

The full list of commands is in [CHECKLIST.md](CHECKLIST.md).

## How we know it works

| Command | What it proves |
| --- | --- |
| `ruff check .` | code style |
| `python -m pytest` | unit tests; impact tests (lower greenness never looks better, more rain never looks worse); message limits; chat routing; training-data format |
| `python scripts/check_phases.py [--live]` | each phase's output is in a sensible range: data, rules, conversations, blind test, adapter |

## Project plan

Full plan, contracts between parts and timeline: [docs/SCOPE_AND_PLAN.md](docs/SCOPE_AND_PLAN.md).

| When | Milestone |
| --- | --- |
| Thu 14:00 | Mock data for every contract; first 5 paddocks; pilot training on 20 conversations |
| Thu 18:00 | Gate 1: 20 real paddocks, real records and conversations, blind test frozen, pilot adapter answering in the chat |
| Thu night | Full training run |
| Fri 10:30 | Gate 2: evaluation results (base vs. fine-tuned) |
| Fri 12:30 | Rehearsal |
| Fri 14:00 | Presentation |

## Team

<table>
  <tr>
    <td align="center" width="20%"><img src="docs/team/josue.png" width="120" alt="Josué Morera Salas"><br><b>Josué Morera Salas</b><br>Group Leader, integration<br><sub>CNCA-CeNAT</sub><br><sub><a href="mailto:josue.morerasalas@ucr.ac.cr">josue.morerasalas@ucr.ac.cr</a> · <a href="https://www.linkedin.com/in/josue-morera-salas-197909358/">LinkedIn</a></sub></td>
    <td align="center" width="20%"><img src="docs/team/fabian.png" width="120" alt="Fabián Díaz Sánchez"><br><b>Fabián Díaz Sánchez</b><br>Subject Lead: sites, manuals, rules<br><sub>PRIAS-CeNAT</sub><br><sub><a href="mailto:fdiaz@cenat.ac.cr">fdiaz@cenat.ac.cr</a> · <a href="https://www.linkedin.com/in/fadiaza03/">LinkedIn</a></sub></td>
    <td align="center" width="20%"><img src="docs/team/arturo.png" width="120" alt="Arturo Arrieta"><br><b>Arturo Arrieta</b><br>Model: training data and fine-tuning<br><sub>University of Costa Rica</sub><br><sub><a href="mailto:luis.arrietaarrieta@ucr.ac.cr">luis.arrietaarrieta@ucr.ac.cr</a> · <a href="https://www.linkedin.com/in/luis-arturo-arrieta-6926691a9/">LinkedIn</a></sub></td>
    <td align="center" width="20%"><img src="docs/team/elias.png" width="120" alt="Elías Alvarado"><br><b>Elías Alvarado</b><br>Model: LoRA training and local inference<br><sub>Costa Rica Institute of Technology</sub><br><sub><a href="https://www.linkedin.com/in/eliasalvaradocr">LinkedIn</a></sub></td>
    <td align="center" width="20%"><img src="docs/team/alan.png" width="120" alt="Allan González"><br><b>Allan González</b><br>Evaluation and science checks<br><sub>University of Costa Rica</sub><br><sub><a href="mailto:allan.gonzalezvillalobos@ucr.ac.cr">allan.gonzalezvillalobos@ucr.ac.cr</a> · <a href="https://www.linkedin.com/in/calibrallan/">LinkedIn</a></sub></td>
  </tr>
</table>

Portraits: put the original photos in `docs/team/raw/<name>.jpg` and run `python scripts/team_photos.py`.

## Limitations

- Tested only on Guanacaste paddocks, a region with a marked dry season. Not tested in the Caribbean or the Northern Zone.
- The model never saw real paddock data during training: its training conversations use example paddocks.
- Optical images are lost under clouds. In those cases the assistant says it has no reliable image.
- The weather values describe the zone, not individual paddocks.

## Documentation

- [docs/SCOPE_AND_PLAN.md](docs/SCOPE_AND_PLAN.md): scope, roles, contracts and timeline
- [docs/PIPELINE.md](docs/PIPELINE.md): what each stage does and must not do
- [docs/APIS.md](docs/APIS.md): how each data API is connected
- [docs/SITE_SELECTION.md](docs/SITE_SELECTION.md): how to choose the 20 paddocks
- [CONTRIBUTING.md](CONTRIBUTING.md): who owns what and how to continue
