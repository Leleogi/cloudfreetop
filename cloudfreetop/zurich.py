"""City of Zurich hourly weather data (Umwelt- und Gesundheitsschutz, open data since 1992).

https://data.stadt-zuerich.ch/dataset/ugz_meteodaten_stundenmittelwerte
Useful here: Heubeeribüel (Zürichberg, ~610 m) vs. Stampfenbachstrasse (city centre, ~445 m)
gives the temperature inversion inside the city. Values arrive with a delay of a few hours,
so we use the early afternoon (12-13 UTC), which is available for the evening forecast.
"""
import csv
import io
from datetime import datetime, timezone

from .http import get

URL = "https://data.stadt-zuerich.ch/dataset/ugz_meteodaten_stundenmittelwerte/download/ugz_ogd_meteo_h1_{year}.csv"
STATIONS = {"Zch_Heubeeribüel", "Zch_Stampfenbachstrasse"}


def fetch_year(year: int) -> dict:
    """{(station, parameter, utc datetime): value} for the two stations we use."""
    raw = get(URL.format(year=year), timeout=180).decode("utf-8-sig")
    out = {}
    for r in csv.DictReader(io.StringIO(raw)):
        if r["Standort"] not in STATIONS or r["Wert"] in ("", "NA", "NaN"):
            continue
        t = datetime.strptime(r["Datum"], "%Y-%m-%dT%H:%M%z").astimezone(timezone.utc)
        out[(r["Standort"], r["Parameter"], t)] = float(r["Wert"])
    return out
