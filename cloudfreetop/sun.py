"""Sunrise/sunset from the NOAA solar position algorithm (no dependencies).

Accurate to about a minute, which is plenty for "when should I be up there".
"""
import math
from datetime import date, datetime, timedelta, timezone


def _sun_time(day: date, lat: float, lon: float, rising: bool, elev_m: float = 0.0) -> datetime:
    n = day.toordinal() - date(day.year, 1, 1).toordinal() + 1
    gamma = 2 * math.pi / 365 * (n - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                       - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
            - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
            - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
    # refraction + solar radius, plus horizon dip for an elevated observer
    zenith = math.radians(90.833 + 0.0347 * math.sqrt(max(elev_m, 0)))
    phi = math.radians(lat)
    cos_ha = math.cos(zenith) / (math.cos(phi) * math.cos(decl)) - math.tan(phi) * math.tan(decl)
    ha = math.degrees(math.acos(max(-1.0, min(1.0, cos_ha))))
    if not rising:
        ha = -ha
    minutes = 720 - 4 * (lon + ha) - eqtime
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def sunrise(day: date, lat: float, lon: float, elev_m: float = 0.0) -> datetime:
    """Sunrise in UTC for a flat horizon (mountains in the way make it later)."""
    return _sun_time(day, lat, lon, True, elev_m)


def sunset(day: date, lat: float, lon: float, elev_m: float = 0.0) -> datetime:
    return _sun_time(day, lat, lon, False, elev_m)
