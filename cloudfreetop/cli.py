"""Command line entry point.

  python -m cloudfreetop.cli forecast            # tomorrow's probability -> site/data/<peak>.json
  python -m cloudfreetop.cli label               # labels for this year from sunshine sensors
  python -m cloudfreetop.cli label --history     # also 2010-2025 (one-off backfill)
  python -m cloudfreetop.cli train               # fit station models on trusted labels -> models/<peak>.json
  python -m cloudfreetop.cli webcam-train        # fit the webcam image classifier on manual labels
  python -m cloudfreetop.cli webcam-check        # classify recent mornings' webcam images
  python -m cloudfreetop.cli icon-collect        # ICON-CH1-EPS fog-top summary for tomorrow (needs eccodes)
"""
import argparse
import csv
import json
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import DATA, ROOT, SITE, labels, meteoswiss, model, openmeteo, predict, zurich
from .sun import sunrise

TZ = ZoneInfo("Europe/Zurich")


def load_peaks() -> dict:
    return json.loads((ROOT / "config" / "peaks.json").read_text())


def webcam_url(peak: dict, day: date, size: str = "quarter") -> str | None:
    cam = peak.get("webcam") or {}
    if not cam.get("image_template"):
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
        icon_csv = DATA / f"icon_{pid}.csv"
        if icon_csv.exists():  # keep tonight's ensemble summary when the forecast is re-run
            with icon_csv.open() as fh:
                rows = [r for r in csv.DictReader(fh) if r["date"] == out["date"]]
            if rows:
                out["icon"] = {k: (None if v == "" else float(v) if k.startswith(("p_", "fog_")) else v)
                               for k, v in rows[-1].items() if k != "per_member"}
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
    city = None
    if peak.get("city_zurich"):
        try:
            city = zurich.fetch_year(target.year if target.month > 1 or target.day > 1 else target.year - 1)
        except Exception as e:
            print(f"city data unavailable: {e}")
    x = model.evening_features(hi, lo, target, city)
    if x is None:
        print("station features incomplete (run after 18 UTC)")
        return out
    return {"p_above_fog": round(model.predict(m["above_fog"], x), 2),
            "p_sun_top": round(model.predict(m["sun_top"], x), 2),
            "station_model": {"trained": m["trained"], "n": m["n"], "cv": m["cv"],
                              "features": {k: None if v is None else round(v, 1) for k, v in x.items()}}}


# Per peak in config/peaks.json:
#   trusted_from:   labels from this date on are used for training
#   reviewed_until: up to here every label was checked by a person (or, for sensor-only peaks, "9999":
#                   the sunshine-sensor label is taken as truth). Later days need a manual or confident webcam label.


def trusted_label(r: dict, peak: dict) -> str | None:
    d = r["date"]
    if d < peak["trusted_from"] or int(d[5:7]) not in (10, 11, 12, 1, 2, 3):
        return None
    if d <= peak["reviewed_until"]:
        return r["manual_label"] or r["label"]
    if r.get("manual_label"):
        return r["manual_label"]
    conf = r.get("webcam_conf")
    return r["webcam_label"] if r.get("webcam_label") and conf and float(conf) >= 0.8 else None


def history_periods(since: str) -> list[str]:
    """MeteoSwiss station files needed to cover `since` until today."""
    periods = ["recent"]
    if since[:4] < "2026":
        periods.insert(0, "historical_2020-2029")
    if since[:4] < "2020":
        periods.insert(0, "historical_2010-2019")
    return periods


def cmd_train(args):
    for pid, peak in load_peaks().items():
        st = peak["inversion_pair"]
        series = {}
        for s in (st["high"], st["low"]):
            rows = []
            for p in history_periods(peak["trusted_from"]):
                rows += meteoswiss.fetch(s, "t", p)
            series[s] = _index(rows)
        city = {}
        if peak.get("city_zurich"):
            for year in range(int(peak["trusted_from"][:4]), datetime.now(timezone.utc).year + 1):
                city.update(zurich.fetch_year(year))
        feats = model.features_for(peak)
        with (DATA / f"labels_{pid}.csv").open() as fh:
            lab = list(csv.DictReader(fh))
        X, y_fog, y_sun = [], [], []
        for r in lab:
            d = r["date"]
            label = trusted_label(r, peak)
            if label in (None, "unclear", "mixed", "unknown"):
                continue
            x = model.evening_features(series[st["high"]], series[st["low"]], date.fromisoformat(d), city)
            if x is None or any(x.get(k) is None for k in feats):
                continue
            X.append(x)
            y_fog.append(int(label == "above_fog"))
            y_sun.append(int(float(r["summit_sun"]) >= labels.SUNNY))
        res = {"trained": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "n": len(X), "cv": {}}
        for name, y in (("above_fog", y_fog), ("sun_top", y_sun)):
            res["cv"][name] = model.cross_validate(X, y, features=feats)
            res[name] = model.fit(X, y, features=feats)
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "models" / f"{pid}.json").write_text(json.dumps(res, indent=1))
        print(pid, res["n"], "days", res["cv"])


LABEL_FIELDS = ["date", "summit_sun", "lowland_sun", "label", "manual_label", "webcam_label", "webcam_conf",
                "webcam_p_above", "webcam"]


def read_labels(pid: str) -> list[dict]:
    path = DATA / f"labels_{pid}.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def write_labels(pid: str, rows: list[dict]):
    path = DATA / f"labels_{pid}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, lineterminator="\n", fieldnames=LABEL_FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["date"]):
            w.writerow({k: r.get(k, "") for k in LABEL_FIELDS})


def best_label(r: dict) -> str:
    """Manual label first, then a confident webcam label, then the sunshine-sensor label."""
    if r.get("manual_label"):
        return r["manual_label"]
    if r.get("webcam_label") and r.get("webcam_conf") not in (None, "") and float(r["webcam_conf"]) >= 0.8:
        return r["webcam_label"]
    return r["label"]


def cmd_webcam_train(args):
    from . import webcam
    import numpy as np
    for pid, peak in load_peaks().items():
        if not peak.get("webcam", {}).get("image_template"):
            continue
        X, y = [], []
        for r in read_labels(pid):
            if r["date"] > peak["reviewed_until"] and not r["manual_label"]:
                continue  # the webcam model learns only from human-checked images
            lab = trusted_label(r, peak)
            if lab not in webcam.CLASSES or not r["webcam"].startswith("https://"):
                continue
            jpg = webcam.fetch(r["date"], r["webcam"])
            if jpg:
                X.append(webcam.features(jpg))
                y.append(webcam.CLASSES.index(lab))
        X, y = np.array(X), np.array(y)
        cv = webcam.cross_validate(X, y)
        m = webcam.fit(X, y)
        m["cv"] = cv
        m["trained"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        webcam.save(m, ROOT / "models" / f"webcam_{pid}.json")
        print(pid, cv)


def cmd_webcam_check(args):
    from . import webcam
    for pid, peak in load_peaks().items():
        mpath = ROOT / "models" / f"webcam_{pid}.json"
        if not mpath.exists():
            print("no webcam model yet: run webcam-train")
            continue
        m = json.loads(mpath.read_text())
        rows = read_labels(pid)
        today = datetime.now(TZ).date().isoformat()
        for r in rows[-args.days:]:
            if r.get("webcam_label") or not (r.get("webcam") or "").startswith("https://") or r["date"] > today:
                continue
            jpg = webcam.fetch(r["date"], r["webcam"])
            if not jpg:
                continue
            p = webcam.predict(m, webcam.features(jpg))[0]
            r["webcam_label"] = webcam.CLASSES[int(p.argmax())]
            r["webcam_p_above"] = round(float(p[webcam.CLASSES.index("above_fog")]), 2)
            r["webcam_conf"] = round(float(p.max()), 2)
            print(pid, r["date"], r["webcam_label"], r["webcam_p_above"])
        write_labels(pid, rows)


def cmd_icon_collect(args):
    """Download tonight's ICON-CH1-EPS run (cloud cover, all 11 members) once and store a one-row summary per peak."""
    import tempfile
    import numpy as np
    from . import icon
    now = datetime.now(timezone.utc)
    target = (now.astimezone(TZ) + timedelta(days=1)).date() if now.astimezone(TZ).hour >= 12 else now.astimezone(TZ).date()
    peaks = load_peaks()
    # one valid time for all peaks: sunrise in Zurich + 30 min, rounded down to the hour (~07 UTC in winter)
    first = next(iter(peaks.values()))
    valid = (sunrise(target, first["lat"], first["lon"], first["summit_m"]) + timedelta(minutes=30)) \
        .replace(minute=0, second=0, microsecond=0)
    # newest run that is already published (runs every 3 h, online ~2 h after start)
    ref = (now - timedelta(hours=2)).replace(minute=0, second=0, microsecond=0)
    ref -= timedelta(hours=ref.hour % 3)
    for _ in range(4):
        horizon = int((valid - ref).total_seconds() // 3600)
        ref_s = ref.strftime("%Y-%m-%dT%H:%M:%SZ")
        ctrl = icon.search("CLC", ref_s, horizon, False)
        pert = icon.search("CLC", ref_s, horizon, True)
        if ctrl and pert and horizon <= 33:
            break
        ref -= timedelta(hours=3)
    else:
        print("no ICON-CH1 run found")
        return
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, href in (("horizontal", icon.static_href("horizontal_constants_icon-ch1-eps.grib2")),
                           ("vertical", icon.static_href("vertical_constants_icon-ch1-eps.grib2")),
                           ("ctrl", ctrl[0]), ("pert", pert[0])):
            paths[name] = f"{tmp}/{name}.grib2"
            urllib.request.urlretrieve(href, paths[name])
        for pid, peak in peaks.items():
            ic = peak.get("icon", {})
            v = peak["valley"]
            keep, full, ground, low, s = icon.grid(paths["horizontal"], paths["vertical"],
                                                   ic.get("lat", v["lat"]), ic.get("lon", v["lon"]),
                                                   peak["lat"], peak["lon"],
                                                   ic.get("radius_km", icon.RADIUS_KM), ic.get("lowland_m", icon.LOWLAND_M))
            members = {**icon.member_columns(paths["ctrl"], keep), **icon.member_columns(paths["pert"], keep)}
            res = {m: icon.summarise(c, full, low, s, peak["summit_m"]) for m, c in sorted(members.items())}
            tops = [r["fog_top_m"] for r in res.values() if r["fog_top_m"] is not None and r["fog_fraction"] >= 0.5]
            row = {"date": target.isoformat(), "run_utc": ref_s, "valid_utc": valid.strftime("%Y-%m-%dT%H:%MZ"),
                   "members": len(res), "p_above_fog": round(sum(r["above_fog"] for r in res.values()) / len(res), 2),
                   "p_valley_fog": round(sum(r["fog_fraction"] >= 0.5 for r in res.values()) / len(res), 2),
                   "p_summit_cloud": round(sum(r["summit_clc"] >= icon.CLOUD for r in res.values()) / len(res), 2),
                   "fog_top_median_m": None if not tops else round(float(np.median(tops))),
                   "fog_top_min_m": None if not tops else round(min(tops)),
                   "fog_top_max_m": None if not tops else round(max(tops)),
                   "per_member": json.dumps({m: r["fog_top_m"] if r["fog_fraction"] >= 0.5 else None
                                             for m, r in res.items()})}
            append_csv(DATA / f"icon_{pid}.csv", row)
            print(pid, json.dumps(row))


def append_csv(path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_label(args):
    periods = ["recent", "now"] + (["historical_2010-2019", "historical_2020-2029"] if args.history else [])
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
        merged = {d: {**old.get(d, {}), **new.get(d, {})} for d in set(old) | set(new)}
        manual = {}
        mpath = DATA / f"manual_labels_{pid}.csv"
        if mpath.exists():
            with mpath.open() as fh:
                manual = {r["date"]: r["manual_label"] for r in csv.DictReader(fh) if r.get("date")}
        for d, r in merged.items():
            if not r.get("webcam"):
                r["webcam"] = webcam_url(peak, date.fromisoformat(d))
            r["manual_label"] = manual.get(d, r.get("manual_label", ""))
        write_labels(pid, list(merged.values()))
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
    p = sub.add_parser("webcam-train"); p.set_defaults(func=cmd_webcam_train)
    p = sub.add_parser("icon-collect"); p.set_defaults(func=cmd_icon_collect)
    p = sub.add_parser("webcam-check"); p.add_argument("--days", type=int, default=7); p.set_defaults(func=cmd_webcam_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
