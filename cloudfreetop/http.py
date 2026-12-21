import json
import urllib.request

UA = {"User-Agent": "cloudfreetop/0.1 (open-source fog forecast)"}


def get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_json(url: str):
    return json.loads(get(url))
