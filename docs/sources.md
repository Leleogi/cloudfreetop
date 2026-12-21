# Data sources and existing services (researched 2026-12-21)

## Does this exist already?

Not as a peak-specific, validated probability. What exists:
- **MeteoSwiss** explains and mentions the fog top ("Nebelobergrenze") in text forecasts and blog posts
  ([how they forecast it](https://www.meteoschweiz.admin.ch/ueber-uns/meteoschweiz-blog/de/2024/10/nebelobergrenze-vorhersagen.html),
  [A–Z entry](https://www.meteoschweiz.admin.ch/wetter/wetter-und-klima-von-a-bis-z/nebelobergrenze.html)), but publishes no
  "chance that peak X is above the fog" product.
- **SRF Meteo** writes about the fog top in news ([example](https://www.srf.ch/meteo/meteo-news/die-obergrenze-des-hochnebels)).
- General weather apps show cloud cover per location, which mixes "in the fog" and "above the fog".

So the gap: a per-peak probability, checked every day against measurements.

## Inputs we use now (all free)

| Source | What | Access | Used for |
|---|---|---|---|
| MeteoSwiss SwissMetNet **UEB Uetliberg** (854 m) | 10-min sunshine + global radiation since 2012. *No temperature/humidity at this station.* | `data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ueb/…` CSV | **Ground truth** (sun on top?) |
| **KLO Kloten** (426 m), **REH Affoltern** (444 m) | Sunshine, temperature, humidity | same | Ground truth (fog below?) |
| **LAE Lägern** (845 m) vs KLO | Temperature high vs low | same | Inversion strength (next step) |
| MeteoSwiss **ICON-CH1/CH2** | Forecast at summit and valley points | Open-Meteo `api.open-meteo.com` (`models=meteoswiss_icon_ch2`) | Predictor v1 |
| DWD **ICON-D2** pressure levels (1000–850 hPa) | Humidity/cloud/temperature profile | Open-Meteo | Fog-top estimate |
| **Uto Kulm webcam** (Roundshot) | Panorama every 10 min; archive reachable back to at least Dec 2024 (2020 not) | `storage2.roundshot.com/53aacd05e65407.10715840/<date>/<time>/…_quarter.jpg` | Visual check, manual labels |

Webcam note: the images belong to the operator. We only **link** to them (labeling page), we don't copy them into
this public repo. Before any automated downloading or image analysis it's worth asking Uto Kulm / Roundshot.

## Candidate inputs for later

- **MeteoSwiss ICON-CH1-EPS GRIB** (open data, STAC `ch.meteoschweiz.ogd-forecasting-icon-ch1`): full 3D fields and
  ensemble members → real fog-top distribution instead of our level approximation. Needs `eccodes`/`earthkit`.
- **Open-Meteo historical forecast API**: archived model runs → train/calibrate the predictor on past winters.
- **Payerne radiosonde** (MeteoSwiss open data): measured inversion height twice daily.
- **Pressure gradient Geneva–Kloten (bise)**: classic forecaster rule for fog top height on the Plateau.
- **EUMETSAT / MeteoSwiss satellite fog product**: observed fog extent in the evening.
- **More slope stations**: Hörnli (1133 m), Napf (1404 m), Bantiger (942 m), Chasseral (1594 m) for other peaks
  and to locate the fog top from many stations at once.
- **Other webcams** (Felsenegg, Albis, Hörnli…) for more peaks.

## Tested 2026-12-21 (5-fold CV on 356 labeled mornings, above-fog AUC; baseline 0.81)

| Input | Result | Kept? |
|---|---|---|
| City of Zurich Heubeeribüel (610 m) minus Stampfenbach (445 m) temperature + Heubeeribüel humidity, 12-13 UTC | AUC 0.83, Brier 0.095 → 0.092 | ✅ |
| Zurich airport METAR (Ogimet): cloud base, ceiling, visibility, fog codes 16-18 UTC | no gain (0.80-0.81) | ❌ (the Kloten station already sees the fog) |
| Bise (pressure Kloten minus Geneva), pressure trend, Lägern wind direction, yesterday's outcome | no gain or worse | ❌ |
| Lake stations (Tecdottir API) | download works, not tested yet | – |

With only ~50 above-fog mornings, differences below ~0.02 AUC are noise. Re-test once more winters are labeled.
