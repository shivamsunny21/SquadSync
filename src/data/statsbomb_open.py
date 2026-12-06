"""
Thin, cached client for StatsBomb Open Data raw JSON files.

statsbombpy (used by the existing modules) flattens every event into a very
wide DataFrame, which is slow for thousands of matches and drops nothing we
can't get from the raw JSON. For the deep-learning pipeline we read the raw
JSON directly, cache it on disk under data/raw/statsbomb/, and extract
compact tables (see event_tables.py).

Data licence: StatsBomb Open Data is free for non-commercial research and
requires attribution ("Data provided by StatsBomb").
"""

import json
import time
from pathlib import Path

import requests

from src.config import RAW_DIR, STATSBOMB_BASE_URL

_SESSION = requests.Session()


def _get_json(url, retries=4, backoff=2.0, timeout=60):
    last_error = None
    for attempt in range(retries):
        try:
            response = _SESSION.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            last_error = error
            time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def _cached(kind, key, url, use_cache=True):
    path = RAW_DIR / kind / f"{key}.json"
    if use_cache and path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    data = _get_json(url)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def get_competitions():
    return _get_json(f"{STATSBOMB_BASE_URL}/competitions.json")


def get_matches(competition_id, season_id, use_cache=True):
    return _cached(
        "matches", f"{competition_id}_{season_id}",
        f"{STATSBOMB_BASE_URL}/matches/{competition_id}/{season_id}.json",
        use_cache,
    )


def get_events(match_id, use_cache=True):
    return _cached(
        "events", str(match_id),
        f"{STATSBOMB_BASE_URL}/events/{match_id}.json",
        use_cache,
    )


def get_lineups(match_id, use_cache=True):
    return _cached(
        "lineups", str(match_id),
        f"{STATSBOMB_BASE_URL}/lineups/{match_id}.json",
        use_cache,
    )


def raw_cache_exists(match_id) -> bool:
    return Path(RAW_DIR / "events" / f"{match_id}.json").exists()
