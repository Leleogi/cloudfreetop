"""Automatic ground truth from sunshine sensors.

MeteoSwiss runs a sunshine/radiation station on the Uetliberg summit (UEB, 854 m, data since 2010).
If the summit gets sun in the morning while the lowland stations (Kloten, Affoltern) do not,
the summit was above the fog. This gives us 15+ winters of labels for free; the webcam is used
to check the unclear days.
"""
from collections import defaultdict
from datetime import date, timedelta

from .sun import sunrise

ABOVE, IN_CLOUD, CLEAR, MIXED, UNKNOWN = "above_fog", "in_cloud", "clear_everywhere", "mixed", "unknown"

# Morning window: sun needs some elevation before the sensor reacts.
WINDOW_START_MIN = 30
WINDOW_END_MIN = 150
SUNNY, DULL = 0.5, 0.15


def sunshine_fraction(rows: list[dict], lat: float, lon: float, elev: float,
                      fixed_utc: tuple[int, int] | None = None) -> dict[date, float]:
    """Fraction of possible sunshine in the morning window, per day (10-min rows with sre000z0).

    Default window: 30-150 min after (flat-horizon) sunrise. In deep valleys the mountains shade the
    lowland sensors until late morning, so a peak can set a fixed UTC window instead (e.g. 10-12 UTC in Valais).
    """
    tot, n = defaultdict(float), defaultdict(int)
    sr_cache = {}
    for r in rows:
        v = r.get("sre000z0")
        if v is None:
            continue
        d = r["time"].date()
        if fixed_utc:
            ok = fixed_utc[0] <= r["time"].hour < fixed_utc[1]
        else:
            if d not in sr_cache:
                sr_cache[d] = sunrise(d, lat, lon, elev)
            start = sr_cache[d] + timedelta(minutes=WINDOW_START_MIN)
            end = sr_cache[d] + timedelta(minutes=WINDOW_END_MIN)
            ok = start <= r["time"] < end
        if ok:
            tot[d] += v
            n[d] += 1
    return {d: tot[d] / (n[d] * 10) for d in tot if n[d] >= 9}


def classify(summit: float | None, lowland: float | None) -> str:
    if summit is None or lowland is None:
        return UNKNOWN
    if summit >= SUNNY and lowland <= DULL:
        return ABOVE
    if summit >= SUNNY and lowland >= SUNNY:
        return CLEAR
    if summit <= DULL:
        return IN_CLOUD
    return MIXED


def label_days(summit_rows, lowland_rows_by_station, peak) -> list[dict]:
    lat, lon, elev = peak["lat"], peak["lon"], peak["summit_m"]
    win = tuple(peak["label_window_utc"]) if peak.get("label_window_utc") else None
    s = sunshine_fraction(summit_rows, lat, lon, elev, win)
    lows = [sunshine_fraction(rows, lat, lon, 450, win) for rows in lowland_rows_by_station.values()]
    out = []
    for d in sorted(s):
        vals = [l[d] for l in lows if d in l]
        low = max(vals) if vals else None  # any lowland sun means the fog is not solid
        out.append({"date": d.isoformat(), "summit_sun": round(s[d], 2),
                    "lowland_sun": None if low is None else round(low, 2), "label": classify(s[d], low)})
    return out
