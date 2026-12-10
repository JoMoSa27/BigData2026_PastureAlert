# Data APIs: how each one is connected

Status: the code for each API is written and covered by offline tests with
simulated answers. The live calls still have to be confirmed with
`python scripts/check_phases.py --live` on a machine with internet.

| API | Used for | Account | Code | Cache (TTL) |
|---|---|---|---|---|
| [Open-Meteo](https://open-meteo.com/en/docs) | rain of the last 7 days, 7-day forecast, temperature + humidity → heat stress (THI), ET0 | none for non-commercial use | `sources/open_meteo.py` | 3 h |
| [Planetary Computer STAC, Sentinel-2 L2A](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) | NDVI and NDMI per paddock, cloud mask (SCL) | none to read | `sources/sentinel2.py` | 12 h |
| [Telegram Bot API](https://core.telegram.org/bots/api#sendmessage) | sending the message | bot token from @BotFather | `telegram.py` | — |

## How a source is plugged in

Every source is one entry in `SOURCES` in `pasturealert/service.py`:

```python
SOURCES = {
    "weather": Source("weather", _weather, dt.timedelta(hours=3)),
    "sentinel2": Source("sentinel2", _sentinel2, dt.timedelta(hours=12)),
}
```

To add one (for example Sentinel-1 radar for cloudy weeks):

1. Create `pasturealert/sources/<name>.py` with a `fetch(...)` that returns a dict. Put `"_meta": {"source": ..., "scale": "paddock" | "zone", "url": ...}` in it.
2. Add a small wrapper `_<name>(p: Paddock) -> dict` in `service.py` and register it in `SOURCES` with a TTL.
3. Add the fields the model needs to `model_context()`.
4. Add an offline test with a simulated answer in `tests/`, and a live check in `scripts/check_phases.py`.

## When data is fetched

- **On demand:** `get_record()` reuses a value younger than its TTL. Otherwise it fetches again.
- **On a schedule:** `python -m pasturealert schedule --hours 6` refreshes every paddock. On Linux it can also run from cron, for example `0 */6 * * * cd /path/to/repo && .venv/bin/python -m pasturealert refresh`.
- **If an API fails:** the last good value is returned with `"stale": true` and the error is logged in SQLite (`fetches` table).

## Candidates for the next sources

From the project report, all with documented resolution:

- **Sentinel-1 RTC (10 m, sees through clouds):** Planetary Computer collection `sentinel-1-rtc`.
- **HLS, Landsat + Sentinel-2 (30 m):** more cloud-free dates.
- **CHIRPS (~5.5 km):** rain history for anomalies. Zone context only.

Two sources are not usable for Costa Rica:

- Copernicus 1 km soil moisture covers Europe only.
- IMN station data has no open API.
