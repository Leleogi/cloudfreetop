"""Version 1 predictor: transparent rules on the ICON forecast, to be replaced by a
model calibrated on the label history (step 4).

Idea: the summit is above the fog when
  (a) the valley below is in fog / low stratus, and
  (b) the summit itself is dry and free of low cloud, ideally with an inversion (warmer on top).
"""
import math
from datetime import datetime, timedelta


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _hours(fc: dict, start: datetime, end: datetime) -> list[int]:
    idx = []
    for i, t in enumerate(fc["hourly"]["time"]):
        ts = datetime.fromisoformat(t).replace(tzinfo=start.tzinfo)
        if start <= ts <= end:
            idx.append(i)
    return idx


def _mean(fc, key, idx):
    vals = [fc["hourly"][key][i] for i in idx if fc["hourly"][key][i] is not None]
    return sum(vals) / len(vals) if vals else None


def features(summit_fc: dict, valley_fc: dict, sunrise_utc: datetime, summit_m: float, valley_m: float) -> dict:
    idx = _hours(summit_fc, sunrise_utc - timedelta(hours=1), sunrise_utc + timedelta(hours=2))
    f = {}
    for name, fc in (("summit", summit_fc), ("valley", valley_fc)):
        for k in ("temperature_2m", "relative_humidity_2m", "cloud_cover_low", "cloud_cover"):
            f[f"{name}_{k}"] = _mean(fc, k, idx)
    # Inversion strength: summit temperature minus what a standard atmosphere would give.
    dz = summit_m - valley_m
    f["inversion_k"] = f["summit_temperature_2m"] - (f["valley_temperature_2m"] - 0.0065 * dz)
    return f


def probability(f: dict) -> dict:
    """Return P(valley fog), P(summit clear of cloud) and P(above the fog)."""
    p_valley_fog = _sig(0.08 * (f["valley_cloud_cover_low"] - 60) + 0.25 * (f["valley_relative_humidity_2m"] - 95))
    p_summit_clear = _sig(-0.07 * (f["summit_cloud_cover_low"] - 40) - 0.2 * (f["summit_relative_humidity_2m"] - 92)
                          + 0.3 * f["inversion_k"])
    p_above = p_valley_fog * p_summit_clear
    return {"p_valley_fog": round(p_valley_fog, 2), "p_summit_clear": round(p_summit_clear, 2),
            "p_above_fog": round(p_above, 2)}


def fog_top_m(prof: dict, when: datetime) -> float | None:
    """Estimate the fog/stratus top: the highest pressure level, going up from the ground,
    that is still saturated (RH >= 95 % or cloud >= 50 %) before the first dry level."""
    from .openmeteo import LEVELS
    h = prof.get("hourly", {})
    times = h.get("time", [])
    stamp = when.strftime("%Y-%m-%dT%H:00")
    if stamp not in times:
        return None
    i = times.index(stamp)
    top = None
    for p in LEVELS:
        rh, cc, z = (h.get(f"{k}_{p}hPa", [None])[i] for k in ("relative_humidity", "cloud_cover", "geopotential_height"))
        if z is None or rh is None:
            continue
        if rh >= 95 or (cc or 0) >= 50:
            top = z
        elif top is not None or z > 600:
            break
    return top


def combine_with_fog_top(probs: dict, top: float | None, summit_m: float) -> dict:
    """Blend in the fog-top estimate: the further the top is below the summit, the better."""
    if top is None:
        return {**probs, "fog_top_m": None}
    margin = summit_m - top  # positive: summit above the fog top
    p_top = _sig(margin / 60)
    # ICON-CH2 (MeteoSwiss, finer terrain) gets more weight than the coarse ICON-D2 levels.
    # Uncalibrated guess: step 4 replaces these weights with ones fitted on the label history.
    p = probs["p_valley_fog"] * (0.7 * probs["p_summit_clear"] + 0.3 * p_top)
    return {**probs, "fog_top_m": round(top), "p_above_fog": round(p, 2)}
