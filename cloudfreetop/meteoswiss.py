"""MeteoSwiss Open Government Data: SwissMetNet station measurements.

Docs: https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations
Files: https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/<abbr>/ogd-smn_<abbr>_<res>_<period>.csv
  res: t (10 min), h (hourly), d (daily); period: now (today), recent (this year), historical_YYYY-YYYY
Timestamps are UTC. Useful parameters:
  sre000z0 sunshine minutes per 10 min   gre000z0 global radiation W/m2
  tre200s0 air temperature 2 m           ure200s0 relative humidity 2 m
"""
import csv
import io
from datetime import datetime, timezone

from .http import get

BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"


def station_url(abbr: str, res: str = "t", period: str = "recent") -> str:
    a = abbr.lower()
    return f"{BASE}/{a}/ogd-smn_{a}_{res}_{period}.csv"


def parse(raw: bytes) -> list[dict]:
    """Parse a MeteoSwiss CSV into rows with a UTC `time` and float values (None if missing)."""
    rows = []
    for r in csv.DictReader(io.StringIO(raw.decode("latin1")), delimiter=";"):
        out = {"station": r.pop("station_abbr"),
               "time": datetime.strptime(r.pop("reference_timestamp"), "%d.%m.%Y %H:%M").replace(tzinfo=timezone.utc)}
        for k, v in r.items():
            v = (v or "").strip()
            out[k] = float(v) if v else None
        rows.append(out)
    return rows


def fetch(abbr: str, res: str = "t", period: str = "recent") -> list[dict]:
    return parse(get(station_url(abbr, res, period)))
