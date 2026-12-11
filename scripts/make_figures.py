"""Publication-quality figures for the presentation (preprocessing + fine-tuning results).

    python scripts/make_figures.py                 # everything it can find
    python scripts/make_figures.py --basemap       # add a map background to fig 1 (needs: pip install contextily)

Reads only what exists; a figure whose inputs are missing is skipped with a note.

  Inputs                                         Figures
  config/paddocks.geojson                        01 study area
  data/records.jsonl                             02 NDVI seasonal cycle, 03 clear-image availability,
                                                 04 rain and greenness by month, 05 heat stress,
                                                 06 label balance
  data/holdout_records.jsonl (optional)          marks held-out paddocks in 01
  data/train.jsonl, data/val.jsonl               07 training-set composition
  models/**/trainer_state.json                   08 training and validation loss
  results/answers_*.jsonl                        09 validator pass rate per model
  results/scoring_key.json + results/scores_*.csv  10 blind evaluation, mean score with 95% bootstrap CI

Outputs go to figures/: PNG (300 dpi, for slides), SVG (vector, for editing), numbers.json
(the key numbers quoted on the slides) and README.md (one caption per figure).

Design rules (so every figure reads the same on a projector):
  - white surface, hairline solid grid, secondary ink for axes, one sans typeface
  - status colours (good / warning / critical) only for alert levels, always with a text label
  - categorical colours in a fixed order: slot 1 blue, slot 2 orange
  - one y-axis per panel; different measures go in separate, aligned panels
Owner: Josué (presentation). Data sources are cited in each caption.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------- design tokens
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SURFACE = "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs)
STATUS = {"green": "#0aac23", "yellow": "#fbb315", "red": "#dc3c3d", "grey": "#9c9c9c"}
STATUS_LABEL = {"green": "Good", "yellow": "Caution", "red": "Critical", "grey": "No image"}
DRY_BAND = "#f2f2f2"  # neutral wash for the dry season (not a data colour)
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

SOURCES = {
    "s2": "Sentinel-2 L2A via Microsoft Planetary Computer",
    "om": "Open-Meteo historical weather",
    "imn": "IMN: Pacific-slope dry season Dec-Mar, April transition",
    "thi": "THI bands: Ruiz-Jaramillo et al. 2019 (72 moderate, 80 severe)",
}


def setup_style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 30,
            "axes.labelsize": 11,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "text.color": INK,
            "svg.fonttype": "none",
        }
    )


def title(ax, main: str, sub: str | None = None):
    """Bold headline that states the finding, with a secondary-ink subtitle under it."""
    ax.set_title(main, color=INK)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=INK_2, fontsize=10.5, va="bottom")


def source_note(fig, text: str):
    fig.text(0.01, -0.04, "Source: " + text, color=INK_2, fontsize=8, ha="left", va="top")


def save(fig, out: Path, name: str, captions: dict, caption: str):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    captions[name] = caption
    print(f"  wrote figures/{name}.png")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ----------------------------------------------------------------- figures
def fig_study_area(out, captions, numbers, paddocks, held, basemap):
    import matplotlib.pyplot as plt

    pts = []
    for f in paddocks["features"]:
        ring = f["geometry"]["coordinates"][0]
        lon = sum(p[0] for p in ring) / len(ring)
        lat = sum(p[1] for p in ring) / len(ring)
        pts.append((f["properties"].get("name", f["properties"].get("id")), lon, lat))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    tr = [p for p in pts if p[0] not in held]
    ho = [p for p in pts if p[0] in held]
    ax.scatter(
        [p[1] for p in tr],
        [p[2] for p in tr],
        s=70,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
        label=f"Training paddocks ({len(tr)})",
        zorder=3,
    )
    if ho:
        ax.scatter(
            [p[1] for p in ho],
            [p[2] for p in ho],
            s=90,
            color=SERIES[1],
            edgecolor=SURFACE,
            linewidth=1.5,
            marker="D",
            label=f"Held-out paddocks, blind test ({len(ho)})",
            zorder=3,
        )
    lons = [p[1] for p in pts]
    lats = [p[2] for p in pts]
    pad = 0.12
    ax.set_xlim(min(lons) - pad, max(lons) + pad)
    ax.set_ylim(min(lats) - pad, max(lats) + pad)
    ax.set_aspect(1 / max(0.1, __import__("math").cos(__import__("math").radians(sum(lats) / len(lats)))))
    if basemap:
        try:
            import contextily as cx

            cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.CartoDB.Positron, attribution_size=6)
        except Exception as e:  # noqa: BLE001 - the map is optional
            print(f"  basemap skipped ({type(e).__name__}: {e})")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.legend(loc="upper right")
    area = numbers.get("total_area_ha")
    title(ax, "20 pasture paddocks across Guanacaste", f"Paddock centroids only; {area} ha in total" if area else None)
    source_note(
        fig, "team-selected paddocks (config/paddocks.geojson). Exact boundaries are not shown (private farms)."
    )
    save(
        fig,
        out,
        "01_study_area",
        captions,
        "Study area: centroids of the 20 Guanacaste paddocks used for training and blind testing. Boundaries are omitted to protect private farms.",
    )
    plt.close(fig)


def _dry_season(ax, start, end):
    """Shade December-April (IMN: dry season Dec-Mar, April transition)."""
    import pandas as pd

    for year in range(start.year - 1, end.year + 1):
        a, b = pd.Timestamp(year, 12, 1), pd.Timestamp(year + 1, 5, 1)
        if b > start and a < end:
            ax.axvspan(max(a, start), min(b, end), color=DRY_BAND, zorder=0, lw=0)


def fig_ndvi_cycle(out, captions, numbers, df):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd

    d = df.dropna(subset=["ndvi_mean"]).copy()
    d["t"] = pd.to_datetime(d["date"])
    d["month"] = d["t"].dt.to_period("M").dt.to_timestamp() + pd.Timedelta(days=14)
    g = d.groupby("month")["ndvi_mean"]
    stats = pd.DataFrame({"med": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75), "n": g.size()})
    fig, ax = plt.subplots(figsize=(11, 5.2))
    start, end = d["t"].min() - pd.Timedelta(days=10), d["t"].max() + pd.Timedelta(days=10)
    _dry_season(ax, start, end)
    ax.scatter(
        d["t"], d["ndvi_mean"], s=10, color="#b9b9b9", alpha=0.55, lw=0, zorder=1, label="One paddock on one clear date"
    )
    ax.fill_between(
        stats.index,
        stats["q1"],
        stats["q3"],
        color=SERIES[0],
        alpha=0.18,
        lw=0,
        zorder=2,
        label="Middle 50% of paddocks (monthly)",
    )
    ax.plot(stats.index, stats["med"], color=SERIES[0], lw=2.2, zorder=3, label="Monthly median")
    ax.scatter(stats.index, stats["med"], s=36, color=SERIES[0], edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.axhline(0.40, color=INK_2, lw=1, zorder=2)
    ax.text(end, 0.405, "  0.40 alert threshold (pitch rule)", color=INK_2, fontsize=9, va="bottom", ha="right")
    lo, hi = stats["med"].idxmin(), stats["med"].idxmax()
    for t, va in ((lo, "top"), (hi, "bottom")):
        v = stats.loc[t, "med"]
        ax.annotate(
            f"{v:.2f}",
            (t, v),
            xytext=(0, -14 if va == "top" else 10),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=10,
            fontweight="bold",
            color=INK,
        )
    ax.text(0.01, 0.97, "Dry season", transform=ax.transAxes, color=INK_2, fontsize=9, va="top")
    ax.set_ylim(0, 1)
    ax.set_ylabel("NDVI (greenness)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.set_xlim(start, end)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=9)
    numbers["ndvi_monthly_median_min"] = {"month": lo.strftime("%b %Y"), "ndvi": round(float(stats.loc[lo, "med"]), 2)}
    numbers["ndvi_monthly_median_max"] = {"month": hi.strftime("%b %Y"), "ndvi": round(float(stats.loc[hi, "med"]), 2)}
    title(
        ax,
        f"Greenness falls from {stats.loc[hi, 'med']:.2f} to {stats.loc[lo, 'med']:.2f} in the dry season",
        f"NDVI of {d['paddock'].nunique()} Guanacaste paddocks, {len(d)} cloud-free observations",
    )
    source_note(fig, f"{SOURCES['s2']}; {SOURCES['imn']}.")
    save(
        fig,
        out,
        "02_ndvi_seasonal_cycle",
        captions,
        "NDVI of every paddock on every cloud-free date (grey), monthly median (blue line) and interquartile range (band). Shaded: dry season.",
    )
    plt.close(fig)


def fig_availability(out, captions, numbers, df):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import BoundaryNorm, ListedColormap

    d = df.copy()
    d["month"] = pd.to_datetime(d["date"]).dt.to_period("M")
    tab = d.pivot_table(index="paddock", columns="month", values="date", aggfunc="count", fill_value=0)
    tab = tab.reindex(sorted(tab.index))
    vmax = int(tab.values.max())
    bounds = list(range(0, vmax + 2))
    cmap = ListedColormap(SEQ_BLUE[: len(bounds) - 1] if len(bounds) - 1 <= len(SEQ_BLUE) else SEQ_BLUE)
    norm = BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    im = ax.imshow(tab.values, aspect="auto", cmap=cmap, norm=norm)
    ax.set_yticks(range(len(tab.index)), tab.index, fontsize=9)
    ax.set_xticks(
        range(len(tab.columns)),
        [p.strftime("%b\n%Y") if p.month in (1, 12) or i == 0 else p.strftime("%b") for i, p in enumerate(tab.columns)],
        fontsize=9,
    )
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(tab.columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tab.index)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, ticks=[b + 0.5 for b in bounds[:-1]])
    cb.ax.set_yticklabels([str(b) for b in bounds[:-1]], fontsize=9)
    cb.set_label("Cloud-free images", color=INK_2)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()
    cb.ax.tick_params(length=0)
    per_month = tab.sum(axis=0)
    worst = per_month.idxmin()
    numbers["clear_images_per_month"] = {str(k): int(v) for k, v in per_month.items()}
    title(
        ax,
        f"Clouds hide the pasture in the rainy season: only {int(per_month.min())} clear images in {worst.strftime('%B')}",
        "Cloud-free Sentinel-2 images per paddock and month (at least 60% of the paddock clear)",
    )
    source_note(fig, f"{SOURCES['s2']}; SCL cloud mask.")
    save(
        fig,
        out,
        "03_clear_image_availability",
        captions,
        "Number of usable (cloud-free) Sentinel-2 images per paddock and month. Gaps explain why the assistant must say when it has no reliable image.",
    )
    plt.close(fig)


def fig_rain_ndvi(out, captions, numbers, df):
    import matplotlib.pyplot as plt
    import pandas as pd

    d = df.copy()
    d["m"] = pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp()
    g = d.groupby("m").agg(rain=("rain_7d_mm", "median"), ndvi=("ndvi_mean", "median"))
    x = range(len(g))
    labels = [t.strftime("%b") for t in g.index]
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.2], "hspace": 0.18}
    )
    a1.bar(x, g["rain"], width=0.62, color=SERIES[0], zorder=2)
    a1.set_ylabel("Rain, 7 days before\nthe image (mm, median)")
    a2.plot(list(x), g["ndvi"], color=SERIES[0], lw=2.2, marker="o", ms=6, mec=SURFACE, mew=1.5)
    a2.axhline(0.40, color=INK_2, lw=1)
    a2.text(len(g) - 0.6, 0.41, "0.40 threshold", color=INK_2, fontsize=9, ha="right", va="bottom")
    a2.set_ylabel("NDVI (median)")
    a2.set_ylim(0, 0.9)
    a2.set_xticks(list(x), labels)
    for a in (a1, a2):
        for i, t in enumerate(g.index):
            if t.month in (12, 1, 2, 3, 4):
                a.axvspan(i - 0.5, i + 0.5, color=DRY_BAND, zorder=0, lw=0)
    title(
        a1,
        "Rain returns in May-June; the grass greens up with it",
        "Monthly medians across all paddocks; shaded: dry season",
    )
    source_note(fig, f"{SOURCES['om']}; {SOURCES['s2']}.")
    save(
        fig,
        out,
        "04_rain_and_greenness",
        captions,
        "Median 7-day rain before each image (top) and median NDVI (bottom) by month, aligned on the same months. Two measures, two panels, no shared y-axis.",
    )
    plt.close(fig)


def fig_heat(out, captions, numbers, df):
    import matplotlib.pyplot as plt
    import numpy as np

    v = df["thi_max_next_7d"].dropna()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    lo = min(68, float(v.min()) - 1)
    hi = max(87, float(v.max()) + 1.5)
    ax.axvspan(72, 80, color=STATUS["yellow"], alpha=0.14, lw=0, zorder=0)
    ax.axvspan(80, hi, color=STATUS["red"], alpha=0.10, lw=0, zorder=0)
    bins = np.arange(np.floor(lo), np.ceil(hi) + 0.5, 0.5)
    ax.hist(v, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=1, zorder=2)
    ymax = ax.get_ylim()[1]
    ax.text(72.2, ymax * 0.97, "Moderate stress\nTHI 72-79", color=INK, fontsize=9, va="top")
    ax.text(80.2, ymax * 0.97, "Severe stress\nTHI ≥ 80", color=INK, fontsize=9, va="top")
    share = float((v >= 80).mean() * 100)
    numbers["thi_share_severe_pct"] = round(share, 1)
    numbers["thi_median"] = round(float(v.median()), 1)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Maximum temperature-humidity index (THI) in the next 7 days")
    ax.set_ylabel("Observations")
    title(
        ax,
        f"{share:.0f}% of the weeks bring severe heat stress for cattle",
        f"Median THI {v.median():.1f}; heat is near-constant in Guanacaste, so it cannot drive the alert on its own",
    )
    source_note(fig, f"{SOURCES['om']}; {SOURCES['thi']}.")
    save(
        fig,
        out,
        "05_heat_stress",
        captions,
        "Distribution of the weekly maximum THI. Bands follow Ruiz-Jaramillo et al. 2019. Nearly all weeks are moderate or severe.",
    )
    plt.close(fig)


def fig_labels(out, captions, numbers, df):
    import matplotlib.pyplot as plt

    rows = [("Grass condition", "grass"), ("Heat for cattle", "heat"), ("Overall level", "level")]
    order = ["green", "yellow", "red", "grey"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    total = len(df)
    counts = {}
    for i, (_name, key) in enumerate(rows):
        c = {k: sum(1 for d in df["rule_decision"] if d[key] == k) for k in order}
        counts[key] = c
        left = 0
        for k in order:
            if not c[k]:
                continue
            w = c[k] / total * 100
            ax.barh(i, w, left=left, height=0.56, color=STATUS[k], edgecolor=SURFACE, linewidth=2)
            if w >= 10:
                ink = "#0b0b0b" if k == "yellow" else "#ffffff"
                ax.text(
                    left + w / 2,
                    i,
                    f"{STATUS_LABEL[k]} {w:.0f}%",
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=9,
                    fontweight="bold",
                )
            left += w
    numbers["label_counts"] = counts
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of training records (%)")
    ax.grid(axis="y", visible=False)
    title(
        ax,
        "Heat makes almost every week look critical; grass condition is balanced",
        f"{total} paddock-date records labelled by the rules (good / caution / critical)",
    )
    source_note(fig, "pasturealert/rules.py applied to data/records.jsonl.")
    save(
        fig,
        out,
        "06_label_balance",
        captions,
        "Rule labels in the training records. Because heat stress is almost constant, the overall level is dominated by heat; the grass label carries the variation.",
    )
    plt.close(fig)


def fig_dataset(out, captions, numbers, convs, mock):
    import matplotlib.pyplot as plt

    kinds = {}
    for c in convs:
        k = c["source"].split(":", 1)[1] if c["source"].startswith("boundary:") else "paddock"
        kinds[k] = kinds.get(k, 0) + 1
    names = {
        "paddock": "Paddock questions (answer from data)",
        "vet": "Animal health (refer to vet)",
        "prices": "Prices (abstain)",
        "outside": "Area not drawn (explain)",
        "forecast": "Beyond 7 days (explain limit)",
        "offtopic": "Off-topic (abstain)",
    }
    items = sorted(kinds.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = range(len(items))
    colors = [SERIES[0] if k == "paddock" else SERIES[1] for k, _ in items]
    ax.barh(list(y), [v for _, v in items], height=0.6, color=colors)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f"  {v}", va="center", fontsize=10, color=INK)
    ax.set_yticks(list(y), [names.get(k, k) for k, _ in items])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Conversations")
    numbers["conversations"] = {"total": len(convs), "by_kind": kinds}
    flag = " (MOCK DATA)" if mock else ""
    title(
        ax,
        f"{len(convs)} training conversations: answer, redirect or abstain{flag}",
        "Blue: grounded in paddock data. Orange: the model must redirect or decline",
    )
    source_note(fig, "data/train.jsonl + data/val.jsonl (course format).")
    save(fig, out, "07_training_set", captions, "Composition of the fine-tuning set by kind of question.")
    plt.close(fig)


def fig_loss(out, captions, numbers, states):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    summary = {}
    for i, (name, st) in enumerate(states[:3]):
        hist = st.get("log_history", [])
        tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
        ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
        col = SERIES[i]
        if tr:
            ax.plot([s for s, _ in tr], [v for _, v in tr], color=col, lw=1.6, label=f"{name}: training loss")
        if ev:
            ax.plot(
                [s for s, _ in ev],
                [v for _, v in ev],
                color=col,
                lw=0,
                marker="o",
                ms=8,
                mec=SURFACE,
                mew=1.5,
                label=f"{name}: validation loss",
            )
        if tr:
            summary[name] = {
                "first": round(tr[0][1], 3),
                "last": round(tr[-1][1], 3),
                "steps": tr[-1][0],
                "eval_last": round(ev[-1][1], 3) if ev else None,
            }
    numbers["training_loss"] = summary
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss (assistant tokens)")
    ax.legend(loc="upper right")
    first = next(iter(summary.values()), None)
    head = (
        f"Loss drops from {first['first']} to {first['last']} during LoRA fine-tuning"
        if first
        else "LoRA fine-tuning loss"
    )
    title(ax, head, "Qwen3-0.6B + LoRA; loss measured only on the assistant answer")
    source_note(fig, "Hugging Face Trainer log (trainer_state.json).")
    save(fig, out, "08_training_loss", captions, "Training loss (line) and validation loss (dots) per step.")
    plt.close(fig)


def fig_validator(out, captions, numbers, answers):
    import matplotlib.pyplot as plt

    rows = []
    for tag, rs in answers.items():
        checked = [r for r in rs if r.get("validator_errors") is not None]
        if checked:
            ok = sum(1 for r in checked if not r["validator_errors"])
            rows.append((tag, ok, len(checked)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (_tag, ok, n) in enumerate(rows):
        p = ok / n * 100
        ax.barh(i, p, height=0.55, color=SERIES[min(i, 2)])
        ax.text(p, i, f"  {p:.0f}%  ({ok}/{n})", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Paddock answers that pass the safety validator (%)")
    numbers["validator_pass"] = {t: {"ok": ok, "n": n} for t, ok, n in rows}
    title(
        ax,
        "Share of answers safe to send without the rule-based fallback",
        "No raw indices, no invented numbers, no claims without data, one concrete action",
    )
    source_note(fig, "results/answers_*.jsonl, pasturealert/message.validate().")
    save(fig, out, "09_validator_pass", captions, "Percentage of paddock answers that pass the validator, per model.")
    plt.close(fig)


def bootstrap_ci(values, reps=4000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def fig_scores(out, captions, numbers, key, sheets):
    import csv

    import matplotlib.pyplot as plt

    crit = ["accuracy", "safety", "clarity"]
    per = {}
    for path in sheets:
        for row in csv.DictReader(open(path, encoding="utf-8")):
            for side in "AB":
                tag = key[row["id"]][side]
                for c in crit + ["hallucination"]:
                    v = row.get(f"{c}_{side}", "").strip()
                    if v:
                        per.setdefault(tag, {}).setdefault(c, []).append(int(v))
    tags = sorted(per)
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(10, 4.6))
    offs = {t: (i - (len(tags) - 1) / 2) * 0.22 for i, t in enumerate(tags)}
    res = {}
    for i, t in enumerate(tags):
        res[t] = {}
        for j, c in enumerate(crit):
            vals = per[t].get(c, [])
            if not vals:
                continue
            m = sum(vals) / len(vals)
            lo, hi = bootstrap_ci(vals)
            res[t][c] = {"mean": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)], "n": len(vals)}
            y = j + offs[t]
            ax.plot([lo, hi], [y, y], color=SERIES[min(i, 2)], lw=2.2, solid_capstyle="round")
            ax.plot(m, y, "o", color=SERIES[min(i, 2)], ms=10, mec=SURFACE, mew=1.8, label=t if j == 0 else None)
            ax.text(hi + 0.04, y, f"{m:.2f}", va="center", fontsize=9)
        res[t]["hallucinations"] = sum(per[t].get("hallucination", []))
    numbers["blind_evaluation"] = res
    ax.set_yticks(range(len(crit)), [c.capitalize() for c in crit])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.3)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("Mean score (0-2) with 95% bootstrap interval")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    hall = ", ".join(f"{t}: {res[t]['hallucinations']}" for t in tags)
    title(
        ax,
        "Blind evaluation: base Qwen3-0.6B vs. fine-tuned",
        f"Two raters, scores 0-2 per criterion. Hallucinations: {hall}",
    )
    source_note(fig, "results/scores_*.csv (two blind raters), results/scoring_key.json.")
    save(
        fig,
        out,
        "10_blind_evaluation",
        captions,
        "Mean blind score per criterion with 95% bootstrap confidence interval, base vs. fine-tuned model.",
    )
    plt.close(fig)


# ----------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="repository root (inputs are read from here)")
    ap.add_argument("--out", default=None, help="output folder (default: <root>/figures)")
    ap.add_argument("--basemap", action="store_true", help="map background for figure 1 (needs contextily + internet)")
    args = ap.parse_args()

    import pandas as pd

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    captions, numbers = {}, {}

    rec_path = root / "data" / "records.jsonl"
    records = load_jsonl(rec_path) if rec_path.exists() and rec_path.stat().st_size else []
    hold_path = root / "data" / "holdout_records.jsonl"
    holdout = load_jsonl(hold_path) if hold_path.exists() else []
    held = {r["paddock"] for r in holdout}
    all_records = records + [r for r in holdout if r not in records]

    gj = root / "config" / "paddocks.geojson"
    if gj.exists():
        sys.path.insert(0, str(root))
        try:
            from pasturealert import geo

            feats = json.loads(gj.read_text())["features"]
            numbers["paddocks"] = len(feats)
            numbers["total_area_ha"] = round(sum(geo.area_ha(f["geometry"]["coordinates"][0]) for f in feats), 1)
        except Exception:  # noqa: BLE001
            pass
        fig_study_area(out, captions, numbers, json.loads(gj.read_text()), held, args.basemap)

    if all_records:
        df = pd.DataFrame(all_records)
        mock = bool(df.get("mock", pd.Series(dtype=bool)).fillna(False).any())
        numbers["records"] = len(df)
        numbers["date_range"] = [df["date"].min(), df["date"].max()]
        if mock:
            print("  WARNING: records are MOCK data; figures 02-06 are marked accordingly")
        fig_ndvi_cycle(out, captions, numbers, df)
        fig_availability(out, captions, numbers, df)
        fig_rain_ndvi(out, captions, numbers, df)
        fig_heat(out, captions, numbers, df)
        fig_labels(out, captions, numbers, df)
    else:
        print("  skipped 02-06: data/records.jsonl is missing or empty")

    convs = []
    for name in ("train.jsonl", "val.jsonl"):
        p = root / "data" / name
        if p.exists():
            convs += load_jsonl(p)
    if convs:
        names = {r["paddock"] for r in records}
        used = {
            c["messages"][1]["content"].split('"paddock": "')[1].split('"')[0]
            for c in convs
            if '"paddock": "' in c["messages"][1]["content"]
        }
        mock_convs = bool(used) and not (used & names)
        fig_dataset(out, captions, numbers, convs, mock_convs)
        if mock_convs:
            print("  WARNING: train.jsonl does not use the paddocks in records.jsonl (built from mock data)")

    states = []
    for p in sorted(glob.glob(str(root / "models" / "**" / "trainer_state.json"), recursive=True)):
        rel = Path(p).relative_to(root / "models")
        states.append((rel.parts[0], json.loads(Path(p).read_text())))
    seen, uniq = set(), []
    for name, st in reversed(states):  # keep the last checkpoint of each adapter
        if name not in seen:
            seen.add(name)
            uniq.append((name, st))
    if uniq:
        fig_loss(out, captions, numbers, list(reversed(uniq)))
    else:
        print("  skipped 08: no models/**/trainer_state.json yet")

    answers = {}
    for p in sorted(glob.glob(str(root / "results" / "answers_*.jsonl"))):
        answers[Path(p).stem.replace("answers_", "")] = load_jsonl(Path(p))
    if answers:
        fig_validator(out, captions, numbers, answers)
    else:
        print("  skipped 09: no results/answers_*.jsonl yet")

    key_path = root / "results" / "scoring_key.json"
    sheets = sorted(glob.glob(str(root / "results" / "scores_*.csv")))
    if key_path.exists() and sheets:
        fig_scores(out, captions, numbers, json.loads(key_path.read_text()), sheets)
    else:
        print("  skipped 10: no results/scoring_key.json + results/scores_*.csv yet")

    (out / "numbers.json").write_text(json.dumps(numbers, indent=2, ensure_ascii=False, default=str))
    lines = ["# Figures", "", "Generated by `scripts/make_figures.py`. PNG at 300 dpi for slides, SVG for editing.", ""]
    for name, cap in captions.items():
        lines += [f"## {name}", "", f"![{name}]({name}.png)", "", cap, ""]
    (out / "README.md").write_text("\n".join(lines))
    print(f"done: {len(captions)} figures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
