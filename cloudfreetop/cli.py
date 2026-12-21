"""Command line entry point.

  python -m cloudfreetop.cli forecast            # tomorrow's probability -> site/data/<peak>.json
  python -m cloudfreetop.cli label               # labels for this year from sunshine sensors
  python -m cloudfreetop.cli label --history     # also 2010-2025 (one-off backfill)
"""
import argparse
import csv
import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import DATA, ROOT, SITE, labels, meteoswiss, openmeteo, predict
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


def cmd_forecast(args):
    now = datetime.now(timezone.utc)
    target = (now.astimezone(TZ) + timedelta(days=1)).date() if now.astimezone(TZ).hour >= 12 else now.astimezone(TZ).date()
    SITE.joinpath("data").mkdir(parents=True, exist_ok=True)
    for pid, peak in load_peaks().items():
        v = peak["valley"]
        summit_fc, valley_fc = openmeteo.forecast([(peak["lat"], peak["lon"], peak["summit_m"]),
                                                   (v["lat"], v["lon"], v["elev_m"])])
        sr = sunrise(target, peak["lat"], peak["lon"], peak["summit_m"])
        f = predict.features(summit_fc, valley_fc, sr, peak["summit_m"], v["elev_m"])
        probs = predict.probability(f)
        try:
            prof = openmeteo.profile(v["lat"], v["lon"])
            probs = predict.combine_with_fog_top(probs, predict.fog_top_m(prof, sr.replace(minute=0)), peak["summit_m"])
        except Exception as e:  # profile is a bonus; never fail the run because of it
            probs["fog_top_m"] = None
            print(f"profile unavailable: {e}")
        out = {"peak": pid, "name": peak["name"], "summit_m": peak["summit_m"], "date": target.isoformat(),
               "sunrise_local": sr.astimezone(TZ).strftime("%H:%M"),
               "issued_utc": now.strftime("%Y-%m-%dT%H:%MZ"), **probs,
               "features": {k: None if x is None else round(x, 1) for k, x in f.items()},
               "webcam": peak.get("webcam", {}).get("page")}
        SITE.joinpath("data", f"{pid}.json").write_text(json.dumps(out, indent=2))
        append_csv(DATA / f"forecasts_{pid}.csv", {k: x for k, x in out.items() if k != "features"} | out["features"])
        print(json.dumps(out, indent=2))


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
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
