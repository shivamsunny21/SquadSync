"""
Threat created together: expected threat (xT) of completed open-play passes between each passer and
receiver, for all 80 teams of the four 2015/16 leagues (added 2026-12-14).

    python -m src.features.pair_threat        # after src.models.value.xt

Writes artifacts/cross_league/value/
    pair_threat.parquet   league_key, team, passer_id, receiver_id, passes, xt (sum of xT added),
                          xt_pos (sum of positive xT added)
    player_spots.parquet  league_key, team, player_id, player, display_name (nickname if any), x, y (mean location of the player's passes
                          and receptions, attacking left -> right), actions, xt (xT added by his passes
                          and carries), minutes

Descriptive: season totals, not adjusted for minutes played together. A pair's total grows with the
time two players share the pitch, so it is shown next to its number of passes.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import BIG_LEAGUES_2015_16, DATASETS, PROJECT_ROOT, RAW_DIR, dataset_dirs
from src.data.event_tables import PERIOD_CLOCK_START
from src.features.actions import SET_PIECE_PASSES, _nm

OUT_DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "value"


def match_passes(events):
    """Completed open-play passes with a recipient: team, passer, receiver, start and end locations."""
    rows = []
    for e in events:
        if e["type"]["name"] != "Pass" or e.get("period") not in PERIOD_CLOCK_START or not e.get("location"):
            continue
        p = e.get("pass", {})
        if p.get("outcome") is not None or _nm(p, "type") in SET_PIECE_PASSES or not p.get("recipient"):
            continue
        end = p.get("end_location") or e["location"]
        rows.append((_nm(e, "team"), e["player"]["id"], e["player"]["name"], p["recipient"]["id"],
                     p["recipient"]["name"], e["location"][0], e["location"][1], end[0], end[1]))
    return rows


def _match(match):
    from src.data.statsbomb_open import canonical_team_names
    with open(RAW_DIR / "events" / f"{match['match_id']}.json", "r", encoding="utf-8") as f:
        events = json.load(f)
    canonical_team_names(match, events)
    return match_passes(events)


def build(keys, workers=6):
    from src.models.value.xt import cell, load_grid, value_actions
    grid = load_grid()
    pairs, spots = [], []
    for key in keys:
        comp, season = DATASETS[key]["competition"]
        with open(RAW_DIR / "matches" / f"{comp}_{season}.json", "r", encoding="utf-8") as f:
            matches = json.load(f)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_match, matches, chunksize=8):
                rows += r
        p = pd.DataFrame(rows, columns=["team", "passer_id", "passer", "receiver_id", "receiver", "x", "y",
                                        "end_x", "end_y"])
        p["xt"] = grid[cell(p["end_x"], p["end_y"])] - grid[cell(p["x"], p["y"])]
        p["xt_pos"] = p["xt"].clip(lower=0)
        pairs.append(p.groupby(["team", "passer_id", "receiver_id"], as_index=False)
                     .agg(passes=("xt", "size"), xt=("xt", "sum"), xt_pos=("xt_pos", "sum"))
                     .assign(league_key=key))
        # average spot of each player: where he passed from and where he received
        loc = pd.concat([
            p[["team", "passer_id", "passer", "x", "y"]].set_axis(["team", "player_id", "player", "x", "y"], axis=1),
            p[["team", "receiver_id", "receiver", "end_x", "end_y"]].set_axis(["team", "player_id", "player", "x", "y"],
                                                                             axis=1)])
        sp = loc.groupby(["team", "player_id"], as_index=False).agg(player=("player", "first"), x=("x", "mean"),
                                                                    y=("y", "mean"), actions=("x", "size"))
        a = pd.read_parquet(dataset_dirs(key)[0] / "actions.parquet",
                            columns=["team", "player_id", "type", "x", "y", "end_x", "end_y", "success", "set_piece"])
        a = a[a["player_id"].notna()]
        a["team"] = a["team"].astype(str)
        a["xt"] = value_actions(a, grid)
        own = a.groupby(["team", "player_id"], as_index=False)["xt"].sum()
        own["player_id"] = own["player_id"].astype(int)
        apps = pd.read_csv(dataset_dirs(key)[0] / "appearances.csv")
        mins = apps.groupby(["team", "player_id"], as_index=False)["minutes"].sum()
        sp = sp.merge(own, on=["team", "player_id"], how="left").merge(mins, on=["team", "player_id"], how="left")
        spots.append(sp.assign(league_key=key))
        print(f"  {key}: {len(p):,} completed open-play passes with a receiver")
    pt = pd.concat(pairs, ignore_index=True)
    pt[["xt", "xt_pos"]] = pt[["xt", "xt_pos"]].astype("float32")
    pt.to_parquet(OUT_DIR / "pair_threat.parquet", index=False)
    sp = pd.concat(spots, ignore_index=True)
    from src.models.scouting.fingerprint import player_names
    names = player_names(keys).set_index("player_id")["display_name"]
    sp["display_name"] = sp["player_id"].map(names).fillna(sp["player"])
    sp.to_parquet(OUT_DIR / "player_spots.parquet", index=False)
    print(f"Saved {len(pt):,} passer-receiver pairs and {len(sp):,} player spots -> {OUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    build([k for k in BIG_LEAGUES_2015_16 if (dataset_dirs(k)[0] / "actions.parquet").exists()])
