"""Command line entry point.

  python -m cloudfreetop.cli forecast            # tomorrow's probability -> site/data/<peak>.json
  python -m cloudfreetop.cli label               # labels for this year from sunshine sensors
  python -m cloudfreetop.cli label --history     # also 2010-2025 (one-off backfill)
  python -m cloudfreetop.cli train               # fit station models on trusted labels -> models/<peak>.json
"""
import argparse
import csv
import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import DATA, ROOT, SITE, labels, meteoswiss, model, openmeteo, predict
from .sun import sunrise

TZ = ZoneInfo("Europe/Zurich")


def load_peaks() -> dict:
    return json.loads((ROOT / "config" / "peaks.json").read_text())


def webcam_url(peak: dict, day: date, size: str = "quarter") -> str | None:
    cam = peak.get("webcam")
    if not cam:
        return None
    t = (sunrise(day, peak["lat"], peak["lon"], peak["summit_m"]) + timedelta(minutes=60)).astimezone(TZ)
    t = t.replace(minute=t.minute - t.minute % 10, second=0)
    return cam["image_template"].format(date=t.strftime("%Y-%m-%d"), time=t.strftime("%H-%M-%S"), size=size)


FORECAST_COLS = ["issued_utc", "date", "sunrise_local", "p_above_fog", "p_sun_top", "nwp_p_above_fog",
                 "nwp_p_valley_fog", "nwp_p_summit_clear", "fog_top_m"]


def nwp_probs(peak: dict, sr: datetime) -> dict:
    """Rule-based probabilities from the ICON model forecast (not calibrated yet, see step 4)."""
    v = peak["valley"]
    summit_fc, valley_fc = openmeteo.forecast([(peak["lat"], peak["lon"], peak["summit_m"]),
                                               (v["lat"], v["lon"], v["elev_m"])])
    f = predict.features(summit_fc, valley_fc, sr, peak["summit_m"], v["elev_m"])
    probs = predict.probability(f)
    try:
        prof = openmeteo.profile(v["lat"], v["lon"])
        probs = predict.combine_with_fog_top(probs, predict.fog_top_m(prof, sr.replace(minute=0)), peak["summit_m"])
    except Exception as e:  # the profile is a bonus; never fail the run because of it
        probs["fog_top_m"] = None
        print(f"profile unavailable: {e}")
    out = {f"nwp_{k}" if k.startswith("p_") else k: x for k, x in probs.items()}
    out["nwp_features"] = {k: None if x is None else round(x, 1) for k, x in f.items()}
    return out


def cmd_forecast(args):
    now = datetime.now(timezone.utc)
    local = now.astimezone(TZ)
    target = (local + timedelta(days=1)).date() if local.hour >= 12 else local.date()
    SITE.joinpath("data").mkdir(parents=True, exist_ok=True)
    for pid, peak in load_peaks().items():
        sr = sunrise(target, peak["lat"], peak["lon"], peak["summit_m"])
        try:
            nwp = nwp_probs(peak, sr)
        except Exception as e:
            print(f"model forecast unavailable: {e}")
            nwp = {}
        out = {"peak": pid, "name": peak["name"], "summit_m": peak["summit_m"], "date": target.isoformat(),
               "sunrise_local": sr.astimezone(TZ).strftime("%H:%M"), "issued_utc": now.strftime("%Y-%m-%dT%H:%MZ"),
               **station_probs(pid, peak, target), **nwp, "webcam": peak.get("webcam", {}).get("page")}
        SITE.joinpath("data", f"{pid}.json").write_text(json.dumps(out, indent=2))
        append_csv(DATA / f"forecasts_{pid}.csv", {k: out.get(k) for k in FORECAST_COLS})
        print(json.dumps(out, indent=2))


def _index(rows):
    return {r["time"]: r for r in rows}


def station_probs(pid: str, peak: dict, target: date) -> dict:
    """Calibrated probabilities from this evening's station data (see `train`)."""
    path = ROOT / "models" / f"{pid}.json"
    out = {"p_above_fog": None, "p_sun_top": None, "station_model": None}
    if not path.exists():
        return out
    m = json.loads(path.read_text())
    st = peak["inversion_pair"]
    try:
        hi = _index(meteoswiss.fetch(st["high"], "t", "now"))
        lo = _index(meteoswiss.fetch(st["low"], "t", "now"))
    except Exception as e:
        print(f"station data unavailable: {e}")
        return out
    x = model.evening_features(hi, lo, target)
    if x is None:
        print("station features incomplete (run after 18 UTC)")
        return out
    return {"p_above_fog": round(model.predict(m["above_fog"], x), 2),
            "p_sun_top": round(model.predict(m["sun_top"], x), 2),
            "station_model": {"trained": m["trained"], "n": m["n"], "cv": m["cv"],
                              "features": {k: round(v, 1) for k, v in x.items()}}}


TRUSTED_FROM = "2024-12-01"  # Leo reviewed every winter morning from here on (webcam archive start)


def cmd_train(args):
    for pid, peak in load_peaks().items():
        st = peak["inversion_pair"]
        series = {}
        for s in (st["high"], st["low"]):
            rows = []
            for p in ("historical_2020-2029", "recent"):
                rows += meteoswiss.fetch(s, "t", p)
            series[s] = _index(rows)
        with (DATA / f"labels_{pid}.csv").open() as fh:
            lab = list(csv.DictReader(fh))
        X, y_fog, y_sun = [], [], []
        for r in lab:
            d = r["date"]
            if d < TRUSTED_FROM or int(d[5:7]) not in (10, 11, 12, 1, 2, 3):
                continue
            label = r["manual_label"] or r["label"]
            if label in ("unclear", "mixed", "unknown"):
                continue
            x = model.evening_features(series[st["high"]], series[st["low"]], date.fromisoformat(d))
            if x is None:
                continue
            X.append(x)
            y_fog.append(int(label == "above_fog"))
            y_sun.append(int(float(r["summit_sun"]) >= labels.SUNNY))
        res = {"trained": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "n": len(X), "cv": {}}
        for name, y in (("above_fog", y_fog), ("sun_top", y_sun)):
            res["cv"][name] = model.cross_validate(X, y)
            res[name] = model.fit(X, y)
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "models" / f"{pid}.json").write_text(json.dumps(res, indent=1))
        print(pid, res["n"], "days", res["cv"])


def append_csv(path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_label(args):
    periods = ["recent"] + (["historical_2010-2019", "historical_2020-2029"] if args.history else [])
    for pid, peak in load_peaks().items():
        def fetch(abbr):
            rows = []
            for p in periods:
                rows += meteoswiss.fetch(abbr, "t", p)
            return rows
        summit = fetch(peak["summit_station"])
        lows = {s: fetch(s) for s in peak["lowland_stations"]}
        new = {r["date"]: r for r in labels.label_days(summit, lows, peak)}
        path = DATA / f"labels_{pid}.csv"
        old = {}
        if path.exists():
            with path.open() as fh:
                old = {r["date"]: r for r in csv.DictReader(fh)}
        merged = {**old, **new}
        manual = {}
        mpath = DATA / f"manual_labels_{pid}.csv"
        if mpath.exists():
            with mpath.open() as fh:
                manual = {r["date"]: r["manual_label"] for r in csv.DictReader(fh) if r.get("date")}
        for d, r in merged.items():
            r.setdefault("webcam", webcam_url(peak, date.fromisoformat(d)))
            r["manual_label"] = manual.get(d, old.get(d, {}).get("manual_label", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, lineterminator="\n", fieldnames=["date", "summit_sun", "lowland_sun", "label", "manual_label", "webcam"])
            w.writeheader()
            for d in sorted(merged):
                w.writerow({k: merged[d].get(k) for k in w.fieldnames})
        counts = {}
        for r in merged.values():
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        print(pid, len(merged), "days", counts)


def main():
    ap = argparse.ArgumentParser(prog="cloudfreetop")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("forecast"); p.set_defaults(func=cmd_forecast)
    p = sub.add_parser("label"); p.add_argument("--history", action="store_true"); p.set_defaults(func=cmd_label)
    p = sub.add_parser("train"); p.set_defaults(func=cmd_train)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
