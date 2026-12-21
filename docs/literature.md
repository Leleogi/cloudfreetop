# Literature and forecasting ideas (2026-12-21)

## What the literature says

- **MeteoSwiss Technical Report 266**: Rosskopf & Scherrer (2017), *On the relationship between fog and low stratus and weather types over the Swiss Plateau*
  ([PDF](https://www.meteoschweiz.admin.ch/dam/jcr:a06df83d-2809-409b-be10-69729b670594/meteoSchweiz_fachbericht-266.pdf)).
  The large-scale weather type (sea-level-pressure classification GWT26) explains a lot of fog/stratus days. The fog-prone
  classes are high pressure near Switzerland with an **easterly flow component** (bise). It works best in Dec/Jan (r = 0.81).
  The report covers *whether* there is fog/stratus, not its top height.
- **Climatology**: *Fog and low stratus over the Swiss Plateau: a climatological study*, Int. J. Climatol. 34
  ([MeteoSwiss entry](https://www.meteoswiss.admin.ch/services-and-publications/publications/scientific-publications/peer-reviewed/fog-and-low-stratus-over-the-swiss-plateau-a-climatological-study-international-journal-of-climatology-34-10-1002-joc-3714.html)).
- **Rules of thumb for the fog top** (SRF Meteo, [article](https://www.srf.ch/meteo/meteo-news/die-obergrenze-des-hochnebels);
  MeteoSwiss [A-Z](https://www.meteoswiss.admin.ch/weather/weather-and-climate-from-a-to-z/fog-top-height.html)):
  - High pressure over the Alps: top around **800-900 m**, which is right at the Uetliberg (871 m). That's why it's a hard peak.
  - **Stronger bise means a higher top** (often >1000 m, sometimes >1500 m). **Southwest wind means a lower top** (<1000 m).
  - Falling pressure in the north drains fog from the valleys; rising pressure pushes it back.
- **Models**: fog/stratus in complex terrain needs high resolution. Coarse grids misplace the top
  ([AGU 2019 abstract](https://ui.adsabs.harvard.edu/abs/2019AGUFM.A21R2694W/abstract)). This is one reason to prefer ICON-CH1 (1 km).
- **Satellite**: Meteosat-based fog/low-stratus detection and top height (Cermak & Bendix and follow-ups,
  e.g. [AMT 2012](https://amt.copernicus.org/articles/5/2469/2012/amt-5-2469-2012.pdf),
  [ground fog from space](https://research-collection.ethz.ch/handle/20.500.11850/684359?show=full)).

## Ideas for new inputs (ranked by expected value / effort)

1. **Bise strength**: pressure difference Geneva (GVE) minus Kloten (KLO), MeteoSwiss open data we already use. Free, easy.
2. **Persistence**: was it above/in the fog this morning? Fog layers often last for days. Free, trivial.
3. **Pressure tendency** over the last 12-24 h at Kloten (rising means the top sinks). Easy.
4. **Wind direction at summit height** (Lägern wind direction: NE = bise, SW = lower top). Easy.
5. **Airport cloud base** (LSZH METAR): measured stratus base and layers. Needs a METAR archive.
6. **City of Zurich stations** (Heubeeribüel ~610 m, Stampfenbachstrasse) give a finer vertical profile in the city.
7. **Weather type** (GWT26 classes, MeteoSwiss) from the report above.
8. **ICON-CH1-EPS ensemble** profiles: a real fog-top forecast with uncertainty (MeteoSwiss open data, GRIB). Bigger job.
9. **Payerne radiosonde**: measured inversion height twice a day. Good for verification and as a feature.
10. **Snow cover** in the lowlands: changes how fog forms and dissolves.
