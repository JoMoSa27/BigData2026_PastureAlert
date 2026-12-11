# Pipeline: what each stage does and what it must not do

The user story behind every decision: a farm owner whose workers run the farm
wants to see, in one minute on the phone, which paddock needs attention and what
to tell the workers, without reading numbers that mean nothing to him.

```
paddock polygon ──► 1 Validate ──► 2 Fetch ──► 3 Summarize ──► 4 Decide ──► 5 Write ──► 6 Check ──► 7 Deliver
 (web / GeoJSON)     geo.py        sources/      sources/        rules.py     message.py   message.py   telegram.py
                                   service.py    sentinel2.py                 llm.py       validate()   web/
```

| # | Stage | Code | Input → output | Must NOT | Check |
|---|---|---|---|---|---|
| 1 | Validate the paddock | `geo.py` | polygon → list of problems | accept swapped lat/lon, polygons under 0.1 ha (fewer than ~10 Sentinel-2 pixels) or over 500 ha | phase 2, `tests/test_geo.py` |
| 2 | Fetch | `service.py`, `sources/` | paddock → raw source data, cached in SQLite | call an API again while the cached value is fresh; hide an API error (it is logged and the last good value is marked `stale`) | phases 3–4, `tests/test_pipeline.py` |
| 3 | Summarize | `sources/sentinel2.py`, `sources/open_meteo.py` | raw data → per-paddock numbers | average products coarser than the paddock as if they were paddock values; use cloudy pixels | phase 5 |
| 4 | Decide | `rules.py` | numbers → level (green / yellow / red / grey) and reasons | use a threshold without a source; describe the grass when the image is unreliable or older than 15 days | phase 6, `tests/test_impact.py` |
| 5 | Write | `message.py` (template), `llm.py` (Qwen3) | decision + numbers → plain message (es/en) | show raw indices (NDVI, THI) or decimals; invent numbers; give advice outside the cited rules | `tests/test_message_limits.py` |
| 6 | Check | `message.validate()` | message → list of broken limits | let a model message through if it breaks any limit; the template is sent instead | `tests/test_message_limits.py` |
| 7 | Deliver | `telegram.py`, `web/index.html` | message → farmer | send without the farmer having started the bot; store tokens in the code | manual demo |

## Limits of the data (why the rules are written this way)

- **Scale.** Only 10–30 m products are measured per paddock (Sentinel-2, Sentinel-1, HLS). Weather products of several kilometres describe the zone around the farm, so they never separate one paddock from another. Products coarser than 10 km are dropped.
- **Clouds.** If fewer than 60% of the paddock's pixels are clear, or fewer than 10 pixels, that image is not used (team decision, `sentinel2.latest`).
- **NDVI is relative, not absolute.** NDVI predicts dry biomass poorly in tropical pastures (R² = 0.25 for Brachiaria, [Bretas et al. 2021](https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/1133603/1/Prediction-aboveground-biomass.pdf)). The 0.40 alarm comes from the team pitch and should be replaced by each paddock's own monthly percentiles once enough history is stored.
- **Rules come from sources.**
  - 35–60 days of rest, at most 3 days of grazing and at most 3 AU/ha come from [INTA 2022](https://www.mag.go.cr/bibliotecavirtual/L01-9818.pdf).
  - Heat-stress levels (THI 72 and 80, applied to the mean hourly THI of the next 7 days) come from [Ruiz-Jaramillo et al. 2019](https://www.scielo.sa.cr/pdf/am/v30n3/2215-3608-am-30-03-00733.pdf).

## How to know a phase is done

Run `python scripts/check_phases.py` (offline) and `python scripts/check_phases.py --live` (real APIs). A phase is done when it prints PASS. PASS means the output values are in a sensible range, not only that the code ran without crashing.
