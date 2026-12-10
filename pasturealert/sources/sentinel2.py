"""Sentinel-2 greenness per paddock (paddock scale, 10-20 m).

Data: Sentinel-2 L2A from Microsoft Planetary Computer (no account needed to read).
https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a

Steps for one paddock polygon:
1. Search scenes over the paddock for the last N days.
2. Load B04 (red), B08 (NIR), B11 (SWIR) and SCL (scene classification) at 10 m.
3. Mask clouds, shadows and snow with SCL, keep pixels inside the polygon.
4. Per date: mean NDVI, mean NDMI, valid-pixel % and valid-pixel count.

Heavy libraries are imported inside the functions so the rest of the
package works without them.
"""

from __future__ import annotations

import datetime as dt

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"

# SCL classes treated as invalid: 0 no data, 1 saturated, 3 cloud shadow,
# 8 cloud medium prob., 9 cloud high prob., 10 thin cirrus, 11 snow.
SCL_INVALID = {0, 1, 3, 8, 9, 10, 11}


def ndvi(nir, red):
    """NDVI = (NIR - Red) / (NIR + Red)."""
    return (nir - red) / (nir + red)


def ndmi(nir, swir):
    """NDMI = (NIR - SWIR) / (NIR + SWIR)."""
    return (nir - swir) / (nir + swir)


def valid_mask(scl, inside, red=None, nir=None):
    """Píxel usable: dentro del potrero, SCL válido, reflectancia > 0.

    `red` y `nir` son opcionales: si no se pasan, sólo se aplica la máscara
    de SCL e `inside`. Útil para tests con sólo SCL.
    """
    import numpy as np

    mask = inside & ~np.isin(scl, list(SCL_INVALID))
    if red is not None:
        mask = mask & (red > 0)
    if nir is not None:
        mask = mask & (nir > 0)
    return mask


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def search(polygon_lonlat: list[list[float]], days: int = 60, max_cloud: int = 80):
    import planetary_computer
    import pystac_client

    lons = [p[0] for p in polygon_lonlat]
    lats = [p[1] for p in polygon_lonlat]
    bbox = [min(lons), min(lats), max(lons), max(lats)]
    end = dt.date.today()
    start = end - dt.timedelta(days=days)
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).item_collection()
    return list(items), bbox


def paddock_series(polygon_lonlat: list[list[float]], days: int = 60) -> list[dict]:
    """One row per acquisition date with NDVI/NDMI stats inside the polygon."""
    import numpy as np
    import odc.stac
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from shapely.geometry import Polygon, mapping
    from shapely.ops import transform

    items, bbox = search(polygon_lonlat, days=days)
    if not items:
        return []

    lon0, lat0 = polygon_lonlat[0]
    epsg = utm_epsg(lon0, lat0)
    ds = odc.stac.load(
        items,
        bands=["B04", "B08", "B11", "SCL"],
        bbox=bbox,
        crs=f"EPSG:{epsg}",
        resolution=10,
        groupby="solar_day",
    )

    # Processing baseline 04.00 (from Jan 2022) adds a +1000 offset to reflectance.
    baseline = {it.datetime.date(): float(it.properties.get("s2:processing_baseline", "0") or 0) for it in items}

    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    poly_utm = transform(to_utm, Polygon(polygon_lonlat))
    inside = ~geometry_mask(
        [mapping(poly_utm)],
        out_shape=(ds.sizes["y"], ds.sizes["x"]),
        transform=ds.odc.geobox.affine,
    )
    n_inside = int(inside.sum())

    rows = []
    for i, t in enumerate(ds.time.values):
        date = dt.date.fromisoformat(str(t)[:10])
        off = 1000.0 if baseline.get(date, 0) >= 4.0 else 0.0
        red = ds.B04.isel(time=i).values.astype("float32") - off
        nir = ds.B08.isel(time=i).values.astype("float32") - off
        swir = ds.B11.isel(time=i).values.astype("float32") - off
        scl = ds.SCL.isel(time=i).values
        valid = valid_mask(scl, inside, red=red, nir=nir)
        n_valid = int(valid.sum())
        if n_valid == 0:
            rows.append(
                {
                    "date": str(date),
                    "ndvi_mean": None,
                    "ndmi_mean": None,
                    "valid_pixels": 0,
                    "valid_pixels_pct": 0.0,
                    "pixels_in_paddock": n_inside,
                }
            )
            continue
        ndvi_arr = ndvi(nir, red)
        ndmi_arr = ndmi(nir, swir)
        rows.append(
            {
                "date": str(date),
                "ndvi_mean": round(float(np.nanmean(ndvi_arr[valid])), 3),
                "ndmi_mean": round(float(np.nanmean(ndmi_arr[valid])), 3),
                "valid_pixels": n_valid,
                "valid_pixels_pct": round(100 * n_valid / max(n_inside, 1), 1),
                "pixels_in_paddock": n_inside,
            }
        )
    return rows


def latest(rows: list[dict], min_valid_pct: float = 60, min_pixels: int = 10) -> dict:
    """Latest reliable date, plus the change against a reliable date ~15 days earlier.

    min_valid_pct and min_pixels are team decisions (see the project report).
    """
    ok = [
        r
        for r in rows
        if r["ndvi_mean"] is not None and r["valid_pixels_pct"] >= min_valid_pct and r["valid_pixels"] >= min_pixels
    ]
    ok.sort(key=lambda r: r["date"])
    if not ok:
        last = max(rows, key=lambda r: r["date"]) if rows else None
        return {
            "ndvi_mean": None,
            "ndmi_mean": None,
            "ndvi_delta_15d": None,
            "image_date": last["date"] if last else None,
            "valid_pixels_pct": last["valid_pixels_pct"] if last else 0,
            "reliable": False,
        }
    cur = ok[-1]
    d_cur = dt.date.fromisoformat(cur["date"])
    earlier = [r for r in ok if (d_cur - dt.date.fromisoformat(r["date"])).days >= 10]
    delta = round(cur["ndvi_mean"] - earlier[-1]["ndvi_mean"], 3) if earlier else None
    return {
        "ndvi_mean": cur["ndvi_mean"],
        "ndmi_mean": cur["ndmi_mean"],
        "ndvi_delta_15d": delta,
        "image_date": cur["date"],
        "valid_pixels_pct": cur["valid_pixels_pct"],
        "reliable": True,
    }


def fetch(polygon_lonlat: list[list[float]], days: int = 60) -> dict:
    rows = paddock_series(polygon_lonlat, days=days)
    out = latest(rows)
    out["series"] = rows
    out["_meta"] = {"source": "sentinel-2-l2a (Planetary Computer)", "scale": "paddock", "url": STAC_URL}
    return out
