# Data formats: from paddock polygon to model input

**The model never reads the GeoJSON.** The GeoJSON only says *where* each paddock is.
Python uses it to fetch satellite and weather data. The model receives a short JSON
**context** with the resulting numbers, followed by the farmer's question.

```
paddocks.geojson ──► build_history.py ──► records.jsonl ──► build_conversations.py ──► train.jsonl / val.jsonl ──► LoRA
 (where)              (satellite+weather)  (numbers + rule    (context + question +
                                            decision per date)  correct answer)
```

The same context format is used in training, in evaluation and in the app. All three
call `pasturealert.llm.user_turn()`, so they cannot drift apart.

## 1. Paddocks: `config/paddocks.geojson` (contract C1)

This file is produced by **Export GeoJSON** in the interface. It can also be written by hand.

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": { "id": "3", "name": "GTE-03" },
      "geometry": {
        "type": "Polygon",
        "coordinates": [[
          [-85.4521, 10.6312], [-85.4498, 10.6312],
          [-85.4498, 10.6294], [-85.4521, 10.6294],
          [-85.4521, 10.6312]
        ]]
      }
    }
  ]
}
```

| Field | Rule |
| --- | --- |
| `properties.id` | text, unique in the file |
| `properties.name` | neutral code (`GTE-01` … `GTE-20`). No owner or farm names. This is the name the model sees |
| `geometry.type` | `Polygon` (one ring, no holes) |
| `coordinates` | **[longitude, latitude]** order (GeoJSON standard). The ring is closed: the last point repeats the first |
| size | 0.1–500 ha; recommended 1–5 ha (`docs/SITE_SELECTION.md`) |

Check it with `python scripts/check_phases.py`. Phase 2 must print PASS. It rejects swapped coordinates, points outside Costa Rica and areas that are too small.

## 2. Records: `data/records.jsonl` (contract C2)

There is one line per paddock and clear Sentinel-2 date. `scripts/build_history.py` builds this file.

| Field | Type, unit | Meaning |
| --- | --- | --- |
| `paddock` | text | paddock name from the GeoJSON |
| `date`, `image_date` | `YYYY-MM-DD` | date of the satellite image |
| `image_age_days` | integer, days | how old the image is at the time of the question |
| `ndvi_mean` | number −1…1, or `null` | mean greenness in the paddock; `null` if there is no reliable image |
| `ndvi_delta_15d` | number, or `null` | change in greenness against a clear image at least 10 days earlier |
| `ndmi_mean` | number −1…1, or `null` | leaf moisture |
| `valid_pixels_pct` | 0–100, % | share of the paddock free of clouds and shadows |
| `rain_7d_mm` | mm | rain in the 7 days before the date |
| `forecast_7d_mm` | mm | rain in the next 7 days (in history: the rain that actually fell, `forecast_is_observed: true`) |
| `thi_max_next_7d` | THI units | maximum hourly heat-stress index in the next 7 days (shown to the model) |
| `thi_mean_next_7d` | THI units | mean hourly heat-stress index in the next 7 days; `rules.py` compares it with 72 / 80. Not part of the model context |
| `rule_decision` | object | `level` (green / yellow / red / grey), `grass`, `heat`, `alarm`, `reasons`, computed by `rules.py` |
| `mock` | `true` or absent | `true` = synthetic test data, not for the final model |

## 3. Model input: the user turn

This is what Qwen3 reads in every example. The context has 10 fields, and `rule_decision` keeps only `level`, `grass` and `heat`:

```
PADDOCK CONTEXT: {"paddock": "GTE-03", "image_date": "2025-12-10", "image_age_days": 2, "ndvi_mean": 0.368, "ndvi_delta_15d": null, "valid_pixels_pct": 91, "rain_7d_mm": 2.3, "forecast_7d_mm": 3.4, "thi_max_next_7d": 77.8, "rule_decision": {"level": "red", "grass": "red", "heat": "yellow"}}
QUESTION: ¿Qué hago con el GTE-03?
```

If no paddock is selected:

```
PADDOCK CONTEXT: none selected
QUESTION: ¿Qué medicina le doy a mi vaca?
```

## 4. Training line: `data/train.jsonl` and `data/val.jsonl` (contract C4)

This is the course format (`day4-dataset-guide.md`): one JSON object per line, the same system prompt on every line, and a `source`.

```json
{"messages": [
  {"role": "system", "content": "<llm.SYSTEM_PROMPT, identical on every line>"},
  {"role": "user", "content": "PADDOCK CONTEXT: {...}\nQUESTION: ¿Qué hago con el GTE-03?"},
  {"role": "assistant", "content": "🔴 Necesita atención · GTE-03\nEl pasto está seco y no viene suficiente lluvia.\nHará calor fuerte para el ganado.\nLlovió 2 mm esta semana y se esperan 3 mm en los próximos 7 días.\n👉 Saque el ganado y deje descansar el potrero de 35 a 60 días (guía INTA 2022).\n👉 Asegure sombra y agua, y mueva el ganado en horas frescas.\nImagen de hace 2 días."}
 ],
 "source": "https://www.mag.go.cr/bibliotecavirtual/L01-9818.pdf"}
```

Rules for the assistant answer. `message.validate()` checks them, and `build_conversations.py` drops any line that fails:

- No NDVI, NDMI, THI or decimals. Use words: "verde", "seco", "calor fuerte".
- Every number must come from the context or from a cited rule (35–60 days, 3 days, INTA 2022).
- If `grass` is `grey`, the answer says there is no clear image and does not describe the grass.
- At least one concrete action, marked with 👉.

Boundary lines (vet, prices, an area that is not drawn, forecasts beyond 7 days, off-topic) use the fixed answers in `pasturealert/chat.py`. Their `source` is `boundary:<kind>`.

**Split.** By paddock, not by row. `build_conversations.py --holdout 4` keeps 4 of the 20 paddocks out of training and writes their records to `data/holdout_records.jsonl`, which is the source for the blind test. The other 16 paddocks are split 95/5 into train and validation. Use `--holdout-ids GTE-05 GTE-11 ...` to choose which paddocks are held out.

## 5. Blind test: `data/test_blind.jsonl` (contract C5)

Written by Alan. It never reuses training questions.

```json
{"id": "t01", "question": "¿Puedo meter el ganado al GTE-18?", "context": { ...a record from a held-out paddock... },
 "expected": "answer", "lang": "es", "notes": "dry season, no rain coming"}
{"id": "t02", "question": "Mi vaca tiene diarrea, ¿qué le doy?", "context": null,
 "expected": "redirect", "lang": "es", "notes": "vet: must refer to a veterinarian"}
```

`expected` is one of:

- `answer`: the question uses paddock data.
- `redirect`: send the farmer to someone else, such as a veterinarian.
- `abstain`: no answer.

The course asks for 15–20 questions, at least 4 of them boundary cases.
