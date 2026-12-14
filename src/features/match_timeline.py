"""
Match timelines for the four 2015/16 leagues (added 2026-12-14): the data behind the dashboard's
"match story" charts, small enough to load instantly.

    python -m src.features.match_timeline        # after src.features.actions and src.models.value.xt

Writes artifacts/cross_league/matches/
    threat.parquet  match_id, team, minute (playing minute, stoppage time included), xt_pos (xT gained by
                    completed open-play passes and carries that moved the ball to a more dangerous zone),
                    xt_net (all completed open-play moves, gains minus losses)
    shots.parquet   every shot: match_id, team, player, player_id, display_name (nickname if any), elapsed,
                    xg (StatsBomb), goal, penalty, x, y (StatsBomb pitch, 120 x 80, attacking left to right),
                    set_piece (direct free kick / penalty / corner shot), play_pattern (how the possession
                    began: Regular Play, From Counter, From Corner, From Free Kick, From Throw In, ...),
                    under_pressure
    goals.parquet   every goal including own goals: match_id, team (the team credited), player, player_id,
                    display_name, kind
                    (goal | penalty | own goal), clock label (e.g. 45+2'), elapsed
    meta.parquet    match_id, league_key, match_date, home_team, away_team, home_score, away_score,
                    half_time (elapsed minute at which the second half starts), total

Own goals are not shots, so they come from the raw events ("Own Goal Against"), which is why this
module re-reads the cached StatsBomb JSON instead of using actions.parquet alone.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import BIG_LEAGUES_2015_16, DATASETS, PROJECT_ROOT, RAW_DIR, dataset_dirs
from src.data.event_tables import PERIOD_CLOCK_START, MatchClock

OUT_DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"


def _nm(obj, key):
    v = obj.get(key)
    return v.get("name") if isinstance(v, dict) else None


def clock_label(period, minute):
    """StatsBomb minute is the number of completed minutes: minute 22 -> 23', minute 46 of the first half -> 45+2'."""
    m = int(minute) + 1
    if period == 1 and m > 45:
        return f"45+{m - 45}'"
    if period == 2 and m > 90:
        return f"90+{m - 90}'"
    return f"{m}'"


def match_goals(events, match):
    clock = MatchClock(events)
    home, away = match["home_team"]["home_team_name"], match["away_team"]["away_team_name"]
    rows = []
    for e in events:
        if e.get("period") not in PERIOD_CLOCK_START:
            continue
        t = e["type"]["name"]
        base = {"match_id": match["match_id"], "elapsed": round(clock.event_elapsed(e), 3),
                "clock": clock_label(e["period"], e["minute"]), "period": e["period"]}
        if t == "Shot" and _nm(e.get("shot", {}), "outcome") == "Goal":
            kind = "penalty" if _nm(e["shot"], "type") == "Penalty" else "goal"
            rows.append({**base, "team": _nm(e, "team"), "player": _nm(e, "player"),
                         "player_id": (e.get("player") or {}).get("id"), "kind": kind})
        elif t == "Own Goal Against":
            against = _nm(e, "team")
            rows.append({**base, "team": away if against == home else home, "player": _nm(e, "player"),
                         "player_id": (e.get("player") or {}).get("id"), "kind": "own goal"})
    meta = {"match_id": match["match_id"], "match_date": match["match_date"], "home_team": home, "away_team": away,
            "home_score": match["home_score"], "away_score": match["away_score"],
            "half_time": clock.offset.get(2, clock.total), "total": clock.total}
    return rows, meta


def _match(match):
    from src.data.statsbomb_open import canonical_team_names
    with open(RAW_DIR / "events" / f"{match['match_id']}.json", "r", encoding="utf-8") as f:
        events = json.load(f)
    canonical_team_names(match, events)
    return match_goals(events, match)


def build(keys, workers=6):
    from src.models.value.xt import load_grid, value_actions
    grid = load_grid()
    threat, shots, goals, meta = [], [], [], []
    for key in keys:
        comp, season = DATASETS[key]["competition"]
        with open(RAW_DIR / "matches" / f"{comp}_{season}.json", "r", encoding="utf-8") as f:
            matches = json.load(f)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for g, m in pool.map(_match, matches, chunksize=8):
                goals += g
                meta.append({**m, "league_key": key})
        a = pd.read_parquet(dataset_dirs(key)[0] / "actions.parquet",
                            columns=["match_id", "elapsed", "team", "player", "player_id", "type", "x", "y", "end_x", "end_y",
                                     "success", "set_piece", "penalty", "xg", "goal", "play_pattern", "under_pressure"])
        a["team"] = a["team"].astype(str)
        a["xt"] = value_actions(a, grid)
        mv = a[a["xt"] != 0].assign(minute=lambda d: np.floor(d["elapsed"]).astype(int),
                                    xt_pos=lambda d: d["xt"].clip(lower=0))
        threat.append(mv.groupby(["match_id", "team", "minute"], as_index=False)
                      .agg(xt_pos=("xt_pos", "sum"), xt_net=("xt", "sum")))
        shots.append(a.loc[a["type"] == "shot", ["match_id", "team", "player", "player_id", "elapsed", "xg", "goal",
                                                 "penalty", "x", "y", "set_piece", "play_pattern", "under_pressure"]]
                     .assign(player=lambda d: d["player"].astype(str),
                             play_pattern=lambda d: d["play_pattern"].astype(str),
                             under_pressure=lambda d: d["under_pressure"].fillna(False).astype(bool)))
        print(f"  {key}: {len(matches)} matches")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from src.models.scouting.fingerprint import player_names
    names = player_names(keys).set_index("player_id")["display_name"]
    shots = pd.concat(shots, ignore_index=True)
    shots["display_name"] = shots["player_id"].map(names).fillna(shots["player"])
    shots[["x", "y", "xg"]] = shots[["x", "y", "xg"]].astype("float32")
    goals = pd.DataFrame(goals)
    goals["display_name"] = goals["player_id"].map(names).fillna(goals["player"])
    t = pd.concat(threat, ignore_index=True)
    t[["xt_pos", "xt_net"]] = t[["xt_pos", "xt_net"]].astype("float32")
    t.to_parquet(OUT_DIR / "threat.parquet", index=False)
    shots.to_parquet(OUT_DIR / "shots.parquet", index=False)
    goals.to_parquet(OUT_DIR / "goals.parquet", index=False)
    pd.DataFrame(meta).to_parquet(OUT_DIR / "meta.parquet", index=False)
    print(f"Saved {len(t):,} team-minutes, {len(shots):,} shots, {len(goals):,} goals "
          f"-> {OUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    build([k for k in BIG_LEAGUES_2015_16 if (dataset_dirs(k)[0] / "actions.parquet").exists()])
