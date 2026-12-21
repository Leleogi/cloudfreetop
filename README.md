# CloudFreeTop ☀️🌫️

Will the **Uetliberg** (871 m, Zurich) be above the high fog (Hochnebel) tomorrow morning?
Every evening this project estimates the chance, shows the sunrise time, and every noon it checks
what really happened. Later: any Swiss peak, a map, and a model that learns from its own history.

**Webpage:** https://leleogi.github.io/cloudfreetop/ (GitHub Pages, updated by a daily GitHub Action)

## How it works

| Piece | What it does | Source |
|---|---|---|
| `cloudfreetop/labels.py` | **Ground truth.** Sunshine minutes on the Uetliberg summit vs. Kloten/Affoltern in the 2 h after sunrise → `above_fog`, `in_cloud`, `clear_everywhere`, `mixed`. Backfilled to 2012 (~20 above-fog mornings per winter). | MeteoSwiss SwissMetNet (UEB, KLO, REH) |
| `cloudfreetop/model.py` | **Main forecast.** Logistic regression on the evening's station data (Lägern vs. Kloten: humidity, inversion, wind, sunshine; City of Zurich Heubeeribüel vs. Stampfenbach), trained on Leo's webcam labels since Dec 2024. Cross-validated AUC ≈ 0.83. Retrained weekly. | MeteoSwiss SwissMetNet (LAE, KLO) |
| `cloudfreetop/predict.py` | **Model-forecast rules (comparison).** Simple rules: is the valley in fog, is the summit dry and above an inversion, where is the fog top? Not calibrated yet. | MeteoSwiss ICON-CH2 + DWD ICON-D2 levels via Open-Meteo |
| `cloudfreetop/sun.py` | Sunrise (NOAA formula, no dependencies). | – |
| `site/index.html` | The page: probability, sunrise, last 14 mornings. | – |
| `site/label.html` | Click through webcam images to correct unclear days. | Uto Kulm Roundshot webcam (linked, not copied) |
| `.github/workflows/daily.yml` | 19:15 + 21:30 forecast, 12:00 labels, commit data, deploy page. | – |

Details on all data sources: [docs/sources.md](docs/sources.md).

## Run locally

Python 3.11+, no dependencies (tests need `pytest`).

```bash
python -m cloudfreetop.cli label            # this year's labels
python -m cloudfreetop.cli label --history  # backfill from 2012 (~1 min)
python -m cloudfreetop.cli train            # fit station models -> models/uetliberg.json
python -m cloudfreetop.cli forecast         # tomorrow -> site/data/uetliberg.json
python -m pytest -q
python -m http.server -d site 8000          # copy data/labels_*.csv to site/data first
```

## Roadmap

1. ✅ Sources, repo, automatic labels since 2012, v1 forecast, webpage
2. Collect forecasts daily; correct unclear days with the webcam labeling page
3. Calibrate: compare v1 against labels, use archived forecasts (Open-Meteo historical forecast API) to train a model
4. More peaks (config/peaks.json), map view, notifications

Weather data: © MeteoSwiss (Open Government Data), Open-Meteo (CC BY 4.0), DWD.
