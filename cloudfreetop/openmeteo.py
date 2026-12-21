"""MeteoSwiss ICON forecasts through the free Open-Meteo API (https://open-meteo.com/en/docs/meteoswiss-api).

ICON-CH1: ~1 km, 33 h, updated every 3 h.  ICON-CH2: ~2 km, 120 h, every 6 h.
We ask for two points: the summit (at its true altitude) and the valley below,
so we can see whether the model puts low cloud below the summit and warm air above it.
"""
from urllib.parse import urlencode

from .http import get_json

URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "cloud_cover_low",
          "cloud_cover", "visibility", "wind_speed_10m", "sunshine_duration"]


def forecast(points: list[tuple[float, float, float]], model: str = "meteoswiss_icon_ch2", days: int = 2) -> list[dict]:
    """points: [(lat, lon, elevation_m)]. Returns one dict of hourly lists per point (times in UTC)."""
    q = {
        "latitude": ",".join(str(p[0]) for p in points),
        "longitude": ",".join(str(p[1]) for p in points),
        "elevation": ",".join(str(p[2]) for p in points),
        "hourly": ",".join(HOURLY),
        "models": model,
        "timezone": "UTC",
        "forecast_days": days,
    }
    d = get_json(f"{URL}?{urlencode(q)}")
    return d if isinstance(d, list) else [d]


LEVELS = [1000, 975, 950, 925, 900, 850]


def profile(lat: float, lon: float, model: str = "icon_d2", days: int = 2) -> dict:
    """Vertical profile (temperature, humidity, cloud, height) on pressure levels.

    Open-Meteo does not serve pressure levels for the MeteoSwiss models yet, so we use DWD ICON-D2
    (2 km, covers Switzerland). 925 hPa is roughly 750-800 m, 900 hPa roughly 1000 m:
    exactly the band where the Swiss Plateau fog top usually sits.
    """
    vars_ = [f"{v}_{p}hPa" for p in LEVELS for v in
             ("temperature", "relative_humidity", "cloud_cover", "geopotential_height")]
    q = {"latitude": lat, "longitude": lon, "hourly": ",".join(vars_),
         "models": model, "timezone": "UTC", "forecast_days": days}
    return get_json(f"{URL}?{urlencode(q)}")
