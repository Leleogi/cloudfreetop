from datetime import date, datetime, timedelta, timezone

from cloudfreetop import labels, predict
from cloudfreetop.sun import sunrise


def test_sunrise_zurich_winter():
    sr = sunrise(date(2026, 12, 21), 47.35, 8.49)
    # Zurich winter solstice sunrise is about 08:12 local = 07:12 UTC
    assert abs((sr - datetime(2026, 12, 21, 7, 12, tzinfo=timezone.utc)).total_seconds()) < 5 * 60


def test_classify():
    assert labels.classify(0.9, 0.0) == labels.ABOVE
    assert labels.classify(0.9, 0.9) == labels.CLEAR
    assert labels.classify(0.0, 0.0) == labels.IN_CLOUD
    assert labels.classify(0.3, 0.0) == labels.MIXED
    assert labels.classify(None, 0.0) == labels.UNKNOWN


def _rows(day, sun_per_10min):
    sr = sunrise(day, 47.35, 8.49, 870)
    return [{"time": sr + timedelta(minutes=m), "sre000z0": sun_per_10min} for m in range(0, 200, 10)]


def test_label_days_above_fog():
    d = date(2026, 12, 16)
    out = labels.label_days(_rows(d, 10), {"KLO": _rows(d, 0)}, {"lat": 47.35, "lon": 8.49, "summit_m": 870})
    assert out == [{"date": "2026-12-16", "summit_sun": 1.0, "lowland_sun": 0.0, "label": labels.ABOVE}]


def _fc(start, **vals):
    times = [(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(6)]
    return {"hourly": {"time": times, **{k: [v] * 6 for k, v in vals.items()}}}


def test_predictor_classic_fog_sea():
    sr = datetime(2026, 12, 22, 7, 12, tzinfo=timezone.utc)
    start = sr - timedelta(hours=2)
    summit = _fc(start, temperature_2m=4.0, relative_humidity_2m=60, cloud_cover_low=5, cloud_cover=10)
    valley = _fc(start, temperature_2m=0.0, relative_humidity_2m=100, cloud_cover_low=100, cloud_cover=100)
    p = predict.probability(predict.features(summit, valley, sr, 870, 408))
    assert p["p_above_fog"] > 0.8
    summit_in = _fc(start, temperature_2m=-1.0, relative_humidity_2m=100, cloud_cover_low=100, cloud_cover=100)
    p2 = predict.probability(predict.features(summit_in, valley, sr, 870, 408))
    assert p2["p_above_fog"] < 0.2


def test_fog_top():
    t = "2026-12-22T07:00"
    prof = {"hourly": {"time": [t],
                       "relative_humidity_975hPa": [100], "cloud_cover_975hPa": [100], "geopotential_height_975hPa": [330],
                       "relative_humidity_950hPa": [99], "cloud_cover_950hPa": [90], "geopotential_height_950hPa": [550],
                       "relative_humidity_925hPa": [70], "cloud_cover_925hPa": [0], "geopotential_height_925hPa": [770],
                       "relative_humidity_900hPa": [40], "cloud_cover_900hPa": [0], "geopotential_height_900hPa": [990]}}
    assert predict.fog_top_m(prof, datetime(2026, 12, 22, 7, tzinfo=timezone.utc)) == 550


def test_combine_models_disagree():
    probs = {"p_valley_fog": 0.98, "p_summit_clear": 0.01, "p_above_fog": 0.01}
    out = predict.combine_with_fog_top(probs, 461, 870)
    assert out["p_above_fog"] < 0.35 and out["fog_top_m"] == 461


def test_model_learns_simple_rule():
    from cloudfreetop import model
    X, y = [], []
    for i in range(200):
        x = {k: (i * 37 % 11) - 5.0 for k in model.FEATURES}
        x["klo_rh"] = 60 + (i % 40)
        X.append(x)
        y.append(int(x["klo_rh"] > 85))
    m = model.fit(X, y)
    assert model.predict(m, {**X[0], "klo_rh": 99}) > 0.8
    assert model.predict(m, {**X[0], "klo_rh": 61}) < 0.2
    assert model.cross_validate(X, y)["auc"] > 0.9


def test_webcam_classifier_separates_bright_and_grey():
    import io
    import numpy as np
    from PIL import Image
    from cloudfreetop import webcam

    def jpg(top, bottom):
        a = np.zeros((150, 635, 3), np.uint8)
        a[:75], a[75:] = top, bottom
        b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG"); return b.getvalue()

    rng = np.random.default_rng(1)
    X, y = [], []
    for i in range(40):
        n = int(rng.integers(0, 20))
        X.append(webcam.features(jpg((90 + n, 150 + n, 230), (240, 240, 240)))); y.append(0)   # blue sky over white sea
        X.append(webcam.features(jpg((200 + n, 200 + n, 200 + n), (200, 200, 200)))); y.append(2)  # grey everywhere
    m = webcam.fit(np.array(X), np.array(y))
    p = webcam.predict(m, webcam.features(jpg((100, 160, 230), (240, 240, 240))))[0]
    assert webcam.CLASSES[int(p.argmax())] == "above_fog"


def test_icon_summarise_fog_sea():
    import numpy as np
    from cloudfreetop import icon
    z = np.repeat(np.linspace(420, 2000, 40)[:, None], 4, axis=1)   # 3 lowland cells + summit cell
    clc = np.zeros_like(z)
    clc[z < 700] = 100                                                # stratus up to ~700 m
    r = icon.summarise(clc, z, [0, 1, 2], 3, 871)
    assert r["fog_fraction"] == 1 and 600 < r["fog_top_m"] < 720 and r["above_fog"]
    clc[z < 1000] = 100                                               # top above the summit
    assert not icon.summarise(clc, z, [0, 1, 2], 3, 871)["above_fog"]
