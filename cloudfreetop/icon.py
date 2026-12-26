"""MeteoSwiss ICON-CH1-EPS: fog-top forecast from the model's vertical cloud profile.

Open data (STAC collection ch.meteoschweiz.ogd-forecasting-icon-ch1), GRIB2, kept online for 24 h only,
so we collect one small summary row per evening run. 1 control + 10 perturbed members.

For every member we look at all lowland grid cells within radius_km of the peak's valley centre (model
ground below lowland_m; defaults 20 km / 550 m for Zurich, see config/peaks.json "icon"):
a cell is "foggy" if cloud cover >= 50 % starts in its lowest levels; its fog top is the top of that
cloud layer. The summit is "in cloud" if cloud cover at 871 m above the Uetliberg cell is >= 50 %.
"""
import json
import urllib.request

import numpy as np

STAC = "https://data.geo.admin.ch/api/stac/v1"
COLLECTION = "ch.meteoschweiz.ogd-forecasting-icon-ch1"
RADIUS_KM = 20
LOWLAND_M = 550
CLOUD = 50.0


def search(variable: str, ref: str, horizon_h: int, perturbed: bool) -> list[str]:
    body = {"collections": [COLLECTION], "forecast:variable": variable, "forecast:perturbed": perturbed,
            "forecast:horizon": f"P0DT{horizon_h}H", "forecast:reference_datetime": ref, "limit": 20}
    req = urllib.request.Request(f"{STAC}/search", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    return [a["href"] for f in d["features"] for a in f["assets"].values()]


def static_href(name: str) -> str:
    d = json.load(urllib.request.urlopen(f"{STAC}/collections/{COLLECTION}", timeout=60))
    return d["assets"][name]["href"]


def read_grib(path: str, short_names=None):
    """Yield (shortName, level, member, values) for each message."""
    import eccodes
    with open(path, "rb") as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            try:
                sn = eccodes.codes_get(h, "shortName")
                if short_names is None or sn in short_names:
                    try:
                        mem = eccodes.codes_get(h, "perturbationNumber")
                    except Exception:
                        mem = 0
                    yield sn, eccodes.codes_get(h, "level"), mem, eccodes.codes_get_values(h)
            finally:
                eccodes.codes_release(h)


def grid(horizontal_path: str, vertical_path: str, lat0: float, lon0: float, summit_lat: float, summit_lon: float,
         radius_km: float = RADIUS_KM, lowland_m: float = LOWLAND_M):
    """Cells of interest and their full-level heights (bottom -> top)."""
    hz = {sn: v for sn, _, _, v in read_grib(horizontal_path, {"tlat", "tlon"})}
    lat, lon = hz["tlat"], hz["tlon"]
    if np.nanmax(np.abs(lat)) < 2:  # radians
        lat, lon = np.degrees(lat), np.degrees(lon)
    dist = np.hypot((lat - lat0) * 111.2, (lon - lon0) * 111.2 * np.cos(np.radians(lat0)))
    near = np.where(dist < radius_km)[0]
    summit = int(np.argmin(np.hypot(lat - summit_lat, (lon - summit_lon) * np.cos(np.radians(summit_lat)))))
    keep = np.append(near, summit)
    half = np.array([v[keep] for _, lvl, _, v in sorted(read_grib(vertical_path), key=lambda r: r[1])])  # 81 x n, top->bottom
    full = 0.5 * (half[:-1] + half[1:])[::-1]  # 80 x n, bottom -> top
    ground = half[-1]
    lowland = np.where(ground[:-1] < lowland_m)[0]
    return keep, full, ground, lowland, len(keep) - 1


def member_columns(path: str, keep) -> dict[int, np.ndarray]:
    """{member: CLC array 80 x n (bottom -> top)}"""
    cols = {}
    for _, lvl, mem, v in read_grib(path):
        cols.setdefault(mem, {})[lvl] = v[keep]
    return {m: np.array([d[k] for k in sorted(d)])[::-1] for m, d in cols.items()}


def summarise(clc: np.ndarray, full: np.ndarray, lowland, summit_idx: int, summit_m: float) -> dict:
    tops = []
    for c in lowland:
        col, z = clc[:, c], full[:, c]
        if col[:3].max() < CLOUD:
            continue
        k = 0
        while k + 1 < len(col) and col[k + 1] >= CLOUD:
            k += 1
        tops.append(z[k])
    frac = len(tops) / max(1, len(lowland))
    z, col = full[:, summit_idx], clc[:, summit_idx]
    summit_clc = float(np.interp(summit_m, z, col))
    top = float(np.median(tops)) if tops else None
    above = frac >= 0.5 and top is not None and top < summit_m and summit_clc < CLOUD
    return {"fog_fraction": round(frac, 2), "fog_top_m": None if top is None else round(top),
            "summit_clc": round(summit_clc, 1), "above_fog": above}
