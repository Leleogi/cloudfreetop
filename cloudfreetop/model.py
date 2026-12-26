"""Tiny logistic regression (pure Python, no dependencies) on evening station observations.

Features are measured the evening before (16-18 UTC) at two MeteoSwiss stations per peak: one at
about summit height ("high", e.g. Lägern 845 m) and one in the lowland below ("low", e.g. Kloten 426 m).
"""
import math
from datetime import date, datetime, timedelta, timezone

BASE_FEATURES = ["high_rh", "low_rh", "inversion_k", "low_qff", "low_wind", "high_wind", "low_sun_min"]
CITY_FEATURES = ["city_inv_k", "heub_rh"]  # City of Zurich stations, early afternoon (Uetliberg only)
FEATURES = BASE_FEATURES + CITY_FEATURES


def features_for(peak: dict) -> list[str]:
    return BASE_FEATURES + (CITY_FEATURES if peak.get("city_zurich") else [])


def evening_features(high: dict, low: dict, day: date, city: dict | None = None) -> dict | None:
    """Features for the morning of `day`, from the evening before. high/low: {utc datetime: row}."""
    ev = day - timedelta(days=1)
    t0 = datetime(ev.year, ev.month, ev.day, 16, tzinfo=timezone.utc)
    ts = [t0 + timedelta(minutes=10 * i) for i in range(13)]

    def mean(src, key):
        v = [src[t][key] for t in ts if t in src and src[t].get(key) is not None]
        return sum(v) / len(v) if len(v) >= 6 else None

    f = {
        "high_rh": mean(high, "ure200s0"),
        "low_rh": mean(low, "ure200s0"),
        "inversion_k": None,
        "low_qff": mean(low, "pp0qffs0"),
        "low_wind": mean(low, "fkl010z0"),
        "high_wind": mean(high, "fkl010z0"),
        "low_sun_min": _day_sum(low, ev, "sre000z0"),
    }
    lt, kt = mean(high, "tre200s0"), mean(low, "tre200s0")
    if lt is not None and kt is not None:
        f["inversion_k"] = lt - kt
    if any(v is None for v in f.values()):
        return None
    # City of Zurich (optional): Heubeeribüel 610 m minus Stampfenbachstrasse 445 m, and Heubeeribüel humidity
    f["city_inv_k"] = f["heub_rh"] = None
    if city:
        hours = [datetime(ev.year, ev.month, ev.day, h, tzinfo=timezone.utc) for h in (12, 13)]

        def cm(st, par):
            v = [city[(st, par, t)] for t in hours if (st, par, t) in city]
            return sum(v) / len(v) if v else None
        ht, st = cm("Zch_Heubeeribüel", "T"), cm("Zch_Stampfenbachstrasse", "T")
        f["city_inv_k"] = None if ht is None or st is None else ht - st
        f["heub_rh"] = cm("Zch_Heubeeribüel", "Hr")
    return f


def _day_sum(src, d, key):
    t0 = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    v = [src[t0 + timedelta(minutes=10 * i)][key] for i in range(144)
         if t0 + timedelta(minutes=10 * i) in src and src[t0 + timedelta(minutes=10 * i)].get(key) is not None]
    return sum(v) if len(v) > 100 else None  # needs most of the day (run after ~18 UTC)


def _sig(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def fit(X: list[dict], y: list[int], l2: float = 1.0, steps: int = 800, lr: float = 0.3,
        features: list[str] | None = None) -> dict:
    feats = features or BASE_FEATURES
    n = len(X)
    mu = {k: sum(x[k] for x in X) / n for k in feats}
    sd = {k: (sum((x[k] - mu[k]) ** 2 for x in X) / n) ** 0.5 or 1.0 for k in feats}
    Z = [[(x[k] - mu[k]) / sd[k] for k in feats] for x in X]
    w, b = [0.0] * len(feats), 0.0
    for _ in range(steps):
        gw, gb = [l2 * wi / n for wi in w], 0.0
        for z, t in zip(Z, y):
            e = _sig(b + sum(wi * zi for wi, zi in zip(w, z))) - t
            gb += e / n
            for j, zj in enumerate(z):
                gw[j] += e * zj / n
        w = [wi - lr * g for wi, g in zip(w, gw)]
        b -= lr * gb
    return {"features": feats, "mu": mu, "sd": sd, "w": dict(zip(feats, w)), "b": b}


def predict(m: dict, x: dict) -> float:
    """Missing inputs (e.g. city data not published yet) count as average, i.e. they don't move the result."""
    return _sig(m["b"] + sum(m["w"][k] * ((x[k] if x.get(k) is not None else m["mu"][k]) - m["mu"][k]) / m["sd"][k]
                             for k in m["features"]))


def cross_validate(X: list[dict], y: list[int], k: int = 5, features: list[str] | None = None) -> dict:
    """k-fold CV: Brier score vs. climatology and ranking quality (AUC)."""
    idx = list(range(len(X)))
    P = [0.0] * len(X)
    for f in range(k):
        test = set(idx[f::k])
        m = fit([X[i] for i in idx if i not in test], [y[i] for i in idx if i not in test], features=features)
        for i in test:
            P[i] = predict(m, X[i])
    base = sum(y) / len(y)
    pos = [p for p, t in zip(P, y) if t]
    neg = [p for p, t in zip(P, y) if not t]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg))
    return {"brier": round(sum((p - t) ** 2 for p, t in zip(P, y)) / len(y), 3),
            "brier_climatology": round(sum((base - t) ** 2 for t in y) / len(y), 3),
            "auc": round(auc, 3), "base_rate": round(base, 3)}
