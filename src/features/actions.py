"""
On-ball action table (passes, carries, shots) for the value and scouting modules (added 2026-12-14).

    python -m src.features.actions                     # the four 2015/16 leagues
    python -m src.features.actions --datasets epl_2015_16

Reads the cached raw StatsBomb JSON (data/raw/statsbomb/) of each dataset's competition and writes
data/processed/datasets/<key>/actions.parquet with one row per pass, carry and shot:

    match_id, index, period, elapsed (playing minutes), possession, team, player_id, player,
    type ("pass" | "carry" | "shot"), x, y, end_x, end_y, success, set_piece, play_pattern,
    under_pressure, xg (shots: StatsBomb xG), goal, penalty, xa (passes: StatsBomb xG of the
    shot the pass set up, 0 otherwise), shot_ends_possession, possession_xg, possession_goal

StatsBomb coordinates are already oriented so that the acting team attacks towards x = 120.
A pass is successful when it has no outcome; carries are successful by definition (losing the
ball is a separate event). `possession_xg` / `possession_goal` = total StatsBomb xG and goals
of the acting team's shots in the same possession, used to validate the threat model.
Penalty shoot-outs (period 5) are excluded.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.config import BIG_LEAGUES_2015_16, DATASETS, RAW_DIR, dataset_dirs
from src.data.event_tables import PERIOD_CLOCK_START, MatchClock

SET_PIECE_PASSES = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}


def _nm(obj, key):
    v = obj.get(key)
    return v.get("name") if isinstance(v, dict) else None


def extract_actions(events, match_id):
    clock = MatchClock(events)
    shot_xg = {e["id"]: (e.get("shot", {}).get("statsbomb_xg") or 0.0) for e in events if e["type"]["name"] == "Shot"}
    poss = {}
    for e in events:
        if e["type"]["name"] == "Shot" and e.get("period") in PERIOD_CLOCK_START and _nm(e, "team") == _nm(e, "possession_team"):
            s = e.get("shot", {})
            k = (e.get("possession"), _nm(e, "team"))
            xg, goal = poss.get(k, (0.0, 0))
            poss[k] = (xg + (s.get("statsbomb_xg") or 0.0), goal + int(_nm(s, "outcome") == "Goal"))

    rows = []
    for e in events:
        t = e["type"]["name"]
        if t not in ("Pass", "Carry", "Shot") or e.get("period") not in PERIOD_CLOCK_START or not e.get("location"):
            continue
        team = _nm(e, "team")
        x, y = e["location"][:2]
        row = {
            "match_id": match_id, "index": e["index"], "period": e["period"],
            "elapsed": round(clock.event_elapsed(e), 3), "possession": e.get("possession"), "team": team,
            "player_id": (e.get("player") or {}).get("id"), "player": _nm(e, "player"),
            "x": float(x), "y": float(y), "play_pattern": _nm(e, "play_pattern"),
            "under_pressure": bool(e.get("under_pressure", False)),
            "xg": 0.0, "goal": 0, "penalty": False, "xa": 0.0,
        }
        if t == "Pass":
            p = e.get("pass", {})
            end = p.get("end_location") or [x, y]
            row.update(type="pass", end_x=float(end[0]), end_y=float(end[1]), success=p.get("outcome") is None,
                       set_piece=_nm(p, "type") in SET_PIECE_PASSES,
                       xa=float(shot_xg.get(p.get("assisted_shot_id"), 0.0)))
        elif t == "Carry":
            end = e.get("carry", {}).get("end_location") or [x, y]
            row.update(type="carry", end_x=float(end[0]), end_y=float(end[1]), success=True, set_piece=False)
        else:
            s = e.get("shot", {})
            row.update(type="shot", end_x=None, end_y=None, success=_nm(s, "outcome") == "Goal",
                       set_piece=_nm(s, "type") not in ("Open Play", None), xg=float(s.get("statsbomb_xg") or 0.0),
                       goal=int(_nm(s, "outcome") == "Goal"), penalty=_nm(s, "type") == "Penalty")
        pxg, pgoal = poss.get((row["possession"], team), (0.0, 0)) if team == _nm(e, "possession_team") else (0.0, 0)
        row.update(possession_xg=round(pxg, 5), possession_goal=pgoal)
        rows.append(row)
    return rows


def _match_rows(match):
    from src.data.statsbomb_open import canonical_team_names
    with open(RAW_DIR / "events" / f"{match['match_id']}.json", "r", encoding="utf-8") as f:
        events = json.load(f)
    canonical_team_names(match, events)
    return extract_actions(events, match["match_id"])


def build(name, workers=6):
    comp, season = DATASETS[name]["competition"]
    with open(RAW_DIR / "matches" / f"{comp}_{season}.json", "r", encoding="utf-8") as f:
        matches = json.load(f)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_match_rows, matches, chunksize=8):
            rows += r
    df = pd.DataFrame(rows)
    for c in ("team", "player", "type", "play_pattern"):
        df[c] = df[c].astype("category")
    for c in ("x", "y", "end_x", "end_y", "elapsed", "xg", "xa", "possession_xg"):
        df[c] = df[c].astype("float32")
    df = df.sort_values(["match_id", "index"]).reset_index(drop=True)
    out = dataset_dirs(name)[0] / "actions.parquet"
    df.to_parquet(out, index=False)
    counts = df["type"].value_counts().to_dict()
    print(f"{name}: {len(matches)} matches, {len(df):,} actions {counts} -> {out.name}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=BIG_LEAGUES_2015_16, choices=list(DATASETS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for ds in args.datasets:
        build(ds, args.workers)
