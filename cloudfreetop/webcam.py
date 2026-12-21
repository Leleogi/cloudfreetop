"""Webcam classifier: recognises above-fog / in-cloud / overcast-high / clear mornings on the
Uto Kulm panorama, trained on Leo's labels.

Simple and transparent: the thumbnail (635x150) is split into a 4x4 grid and each cell is described
by brightness, contrast, blueness, colour saturation and texture. A multinomial logistic regression
on those 80 numbers reached ~93 % accuracy in 5-fold cross-validation (Dec 2024 - Dec 2026).

Images are cached locally (data/webcam_cache, not committed) and never published.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import DATA
from .http import get

CACHE = DATA / "webcam_cache"
CLASSES = ["above_fog", "clear_everywhere", "in_cloud", "overcast_high"]


def thumb_url(url: str) -> str:
    return url.replace("_quarter.jpg", "_thumbnail.jpg")


def fetch(day: str, url: str, pause: float = 0.7) -> bytes | None:
    """Thumbnail for one morning, from the local cache or (politely) from the webcam archive."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{day}.jpg"
    if path.exists():
        return path.read_bytes()
    try:
        data = get(thumb_url(url), timeout=30)
    except Exception as e:
        print(f"webcam {day}: {e}")
        return None
    path.write_bytes(data)
    time.sleep(pause)
    return data


def features(jpg: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(jpg))
    rgb = np.asarray(img.convert("RGB").resize((160, 40)), dtype=np.float32) / 255
    hsv = np.asarray(img.convert("HSV").resize((160, 40)), dtype=np.float32) / 255
    f = []
    for r in range(4):
        for c in range(4):
            a = rgb[r * 10:(r + 1) * 10, c * 40:(c + 1) * 40]
            h = hsv[r * 10:(r + 1) * 10, c * 40:(c + 1) * 40]
            f += [a.mean(), a.std(), (a[..., 2] - a[..., 0]).mean(), h[..., 1].mean(),
                  np.abs(np.diff(a.mean(-1), axis=1)).mean()]
    return np.array(f, dtype=np.float64)


def _softmax(s):
    s = s - s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 1500, lr: float = 0.5) -> dict:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    K = len(CLASSES)
    W, b, Y1 = np.zeros((Z.shape[1], K)), np.zeros(K), np.eye(K)[y]
    for _ in range(iters):
        P = _softmax(Z @ W + b)
        W -= lr * (Z.T @ (P - Y1) / len(Z) + l2 * W / len(Z))
        b -= lr * (P - Y1).mean(0)
    return {"classes": CLASSES, "mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "b": b.tolist()}


def predict(m: dict, X: np.ndarray) -> np.ndarray:
    Z = (np.atleast_2d(X) - np.array(m["mu"])) / np.array(m["sd"])
    return _softmax(Z @ np.array(m["W"]) + np.array(m["b"]))


def cross_validate(X, y, k=5) -> dict:
    idx = np.random.default_rng(0).permutation(len(X))
    P = np.zeros((len(X), len(CLASSES)))
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        P[te] = predict(fit(X[tr], y[tr]), X[te])
    ci = CLASSES.index("above_fog")
    pred_above, is_above = P.argmax(1) == ci, y == ci
    tp = int((pred_above & is_above).sum())
    return {"accuracy": round(float((P.argmax(1) == y).mean()), 3),
            "above_fog_precision": round(tp / max(1, int(pred_above.sum())), 2),
            "above_fog_recall": round(tp / max(1, int(is_above.sum())), 2), "n": int(len(X))}


def save(m: dict, path: Path):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(m))
