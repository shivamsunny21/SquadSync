"""
Event-derived player-role profiles and player-interaction tables for the
role-aware compatibility extension.

IMPORTANT - what event data can and cannot tell us
---------------------------------------------------
StatsBomb event data records on-ball actions (passes, carries, receptions,
shots, defensive actions). It does NOT contain off-ball movement
trajectories, so we never claim to measure "runs". Instead we use clearly
labelled EVENT-DERIVED PROXIES:
  * "runner proxy"   = receptions of through balls, receptions in the
                       penalty box and receptions of progressive passes
                       (where the ball arrived, not how the player moved)
  * "pressing proxy" = defensive actions inside opponent possessions that
                       end in an open-play regain by the team

Outputs (data/processed/):
  player_match_roles.csv       one row per player-match with role counts
  pair_match_directed.csv      u -> v interaction counts per match
  pair_match_joint.csv         undirected joint-involvement outcomes per match
"""

import math
from collections import defaultdict

from src.config import GOAL_CENTER
from src.data.event_tables import PERIOD_CLOCK_START

ON_BALL = {"Pass", "Ball Receipt*", "Carry", "Dribble", "Shot", "Ball Recovery"}
DEFENSIVE = {"Pressure", "Duel", "Interception", "Block", "Ball Recovery", "Clearance"}
SET_PIECE_PASSES = {"Corner", "Throw-in", "Goal Kick", "Kick Off"}
OPEN_PLAY_PATTERNS = {"Regular Play", "From Counter"}


def _name(obj, key):
    v = obj.get(key) if obj else None
    return v.get("name") if isinstance(v, dict) else None


def _dist_to_goal(x, y):
    return math.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)


def in_box(x, y):
    return x >= 102 and 18 <= y <= 62


def is_progressive(x0, y0, x1, y1):
    """
    Progressive action (documented, FBref-style approximation):
    starts beyond the defending 40 yards and moves the ball >= 25 % closer to
    the goal centre, or enters the penalty box from outside it.
    """
    if x0 is None or x1 is None or x0 < 40:
        return False
    d0, d1 = _dist_to_goal(x0, y0), _dist_to_goal(x1, y1)
    entered_box = in_box(x1, y1) and not in_box(x0, y0)
    return entered_box or (d1 <= 0.75 * d0 and (d0 - d1) >= 5)


def extract_interactions(events, match_id):
    """Returns (player_rows, directed_rows, joint_rows) for one match."""
    events = [e for e in events if e.get("period") in PERIOD_CLOCK_START]
    shot_xg = {e["id"]: (e.get("shot") or {}).get("statsbomb_xg") or 0.0
               for e in events if e["type"]["name"] == "Shot"}
    assisted = {}
    for e in events:
        if e["type"]["name"] == "Shot":
            kp = (e.get("shot") or {}).get("key_pass_id")
            if kp:
                assisted[kp] = shot_xg[e["id"]]

    prof = defaultdict(lambda: defaultdict(float))
    meta = {}
    directed = defaultdict(lambda: defaultdict(float))

    # ---------------------------------------------------------- on-ball stats
    for e in events:
        if not e.get("player"):
            continue
        t = e["type"]["name"]
        team = _name(e, "team")
        pid = e["player"]["id"]
        meta[pid] = (e["player"]["name"], team)
        st = prof[pid]
        loc = e.get("location") or [None, None]

        if t == "Pass":
            p = e.get("pass", {})
            st["passes"] += 1
            completed = _name(p, "outcome") is None
            end = p.get("end_location") or [None, None]
            ptype = _name(p, "type")
            through = bool(p.get("through_ball")) or _name(p, "technique") == "Through Ball"
            prog = completed and ptype not in SET_PIECE_PASSES and is_progressive(loc[0], loc[1], end[0], end[1])
            key = e["id"] in assisted
            if completed:
                st["completed_passes"] += 1
            if prog:
                st["progressive_passes"] += 1
            if through:
                st["through_balls"] += 1
            if key:
                st["key_passes"] += 1
                st["xa"] += assisted[e["id"]]
            if completed and end[0] is not None and end[0] >= 80:
                st["final_third_passes"] += 1

            rec = (p.get("recipient") or {}).get("id")
            if rec and completed:
                d = directed[(pid, rec)]
                d["passes"] += 1
                d["progressive_passes"] += prog
                d["through_balls"] += through
                d["key_passes"] += key
                d["xa"] += assisted.get(e["id"], 0.0)
                d["final_third_receptions"] += end[0] is not None and end[0] >= 80
                d["box_receptions"] += end[0] is not None and in_box(end[0], end[1])
                r = prof[rec]
                r["progressive_receptions"] += prog
                r["through_ball_receptions"] += through
        elif t == "Ball Receipt*":
            if _name(e.get("ball_receipt", {}), "outcome") is None and loc[0] is not None:
                st["receptions"] += 1
                st["final_third_receptions"] += loc[0] >= 80
                st["box_receptions"] += in_box(loc[0], loc[1])
        elif t == "Carry":
            c = e.get("carry", {})
            end = c.get("end_location") or [None, None]
            st["carries"] += 1
            if is_progressive(loc[0], loc[1], end[0], end[1]):
                st["progressive_carries"] += 1
        elif t == "Dribble":
            if _name(e.get("dribble", {}), "outcome") == "Complete":
                st["successful_dribbles"] += 1
        elif t == "Shot":
            s = e.get("shot", {})
            st["shots"] += 1
            if _name(s, "type") != "Penalty":
                st["np_xg"] += shot_xg[e["id"]]
            st["goals"] += _name(s, "outcome") == "Goal"

        # defensive work
        if t in DEFENSIVE:
            if t == "Pressure":
                st["pressures"] += 1
            elif t == "Duel" and _name(e.get("duel", {}), "type") == "Tackle":
                st["tackles"] += 1
            elif t == "Interception":
                st["interceptions"] += 1
            elif t == "Block":
                st["blocks"] += 1
            elif t == "Ball Recovery":
                st["recoveries"] += 1
            elif t == "Clearance":
                st["clearances"] += 1
            if loc[0] is not None:
                st["def_actions"] += 1
                st["def_x_sum"] += loc[0]
                st["def_y_sum"] += loc[1]
        if loc[0] is not None and t in ON_BALL:
            st["touch_x_sum"] += loc[0]
            st["touch_y_sum"] += loc[1]
            st["touches"] += 1

    # ------------------------------------------- possession-level joint outcomes
    by_poss = defaultdict(list)
    for e in events:
        by_poss[e.get("possession")].append(e)
    poss_ids = sorted(k for k in by_poss if k is not None)
    poss_team = {k: _name(by_poss[k][0], "possession_team") for k in poss_ids}
    poss_pattern = {k: _name(by_poss[k][0], "play_pattern") for k in poss_ids}

    joint = defaultdict(lambda: defaultdict(float))
    for i, k in enumerate(poss_ids):
        team = poss_team[k]
        evs = by_poss[k]
        # attacking: possession ending in (at least one) shot by the possession team
        xg = sum(shot_xg.get(e["id"], 0.0) for e in evs
                 if e["type"]["name"] == "Shot" and _name(e, "team") == team)
        has_shot = any(e["type"]["name"] == "Shot" and _name(e, "team") == team for e in evs)
        if has_shot:
            involved = sorted({e["player"]["id"] for e in evs if e.get("player")
                               and _name(e, "team") == team and e["type"]["name"] in ON_BALL})
            for pid in involved:
                prof[pid]["shot_possessions"] += 1
                prof[pid]["xg_chain"] += xg
            for a in range(len(involved)):
                for b in range(a + 1, len(involved)):
                    j = joint[(involved[a], involved[b])]
                    j["shot_possessions_together"] += 1
                    j["xg_chain_together"] += xg

        # defensive: opponent possession followed by an open-play regain
        nxt = poss_ids[i + 1] if i + 1 < len(poss_ids) else None
        if nxt is not None and poss_team[nxt] != team and poss_pattern[nxt] in OPEN_PLAY_PATTERNS:
            regainer = poss_team[nxt]
            defenders = sorted({e["player"]["id"] for e in evs if e.get("player")
                                and _name(e, "team") == regainer and e["type"]["name"] in DEFENSIVE})
            for pid in defenders:
                prof[pid]["regain_involvements"] += 1
            for a in range(len(defenders)):
                for b in range(a + 1, len(defenders)):
                    joint[(defenders[a], defenders[b])]["regains_together"] += 1

    # ---------------------------------------------------------------- rows
    player_rows = []
    for pid, st in prof.items():
        if pid not in meta:
            continue
        row = {"match_id": match_id, "player_id": pid, "player": meta[pid][0], "team": meta[pid][1]}
        row.update({k: round(v, 4) for k, v in st.items()})
        player_rows.append(row)

    directed_rows = []
    for (u, v), d in directed.items():
        if u in meta and v in meta and meta[u][1] == meta[v][1]:
            directed_rows.append({"match_id": match_id, "team": meta[u][1], "from_id": u, "to_id": v,
                                  **{k: round(float(x), 4) for k, x in d.items()}})

    joint_rows = []
    for (u, v), d in joint.items():
        if u in meta and v in meta and meta[u][1] == meta[v][1]:
            joint_rows.append({"match_id": match_id, "team": meta[u][1], "u_id": u, "v_id": v,
                               **{k: round(float(x), 4) for k, x in d.items()}})
    return player_rows, directed_rows, joint_rows


def build_from_cache():
    """Recompute interaction tables from the cached primary-competition raw JSON."""
    import json

    import pandas as pd

    from src.config import PRIMARY_COMPETITION, PROCESSED_DIR
    from src.data import statsbomb_open as sbo

    matches = sbo.get_matches(*PRIMARY_COMPETITION)
    players, directed, joint = [], [], []
    for m in matches:
        events, _ = sbo.canonical_team_names(m, sbo.get_events(m["match_id"]))
        p, d, j = extract_interactions(events, m["match_id"])
        players += p
        directed += d
        joint += j
    tables = {
        "player_match_roles.csv": pd.DataFrame(players).fillna(0),
        "pair_match_directed.csv": pd.DataFrame(directed).fillna(0),
        "pair_match_joint.csv": pd.DataFrame(joint).fillna(0),
    }
    # one spelling per player, the same as the event tables (appearances.csv)
    from src.data.event_tables import apply_player_names, canonical_player_names
    apps = PROCESSED_DIR / "appearances.csv"
    names = canonical_player_names([pd.read_csv(apps)] if apps.exists() else []) or         canonical_player_names([tables["player_match_roles.csv"]])
    apply_player_names(tables["player_match_roles.csv"], names)
    for name, df in tables.items():
        df.to_csv(PROCESSED_DIR / name, index=False)
        print(f"Saved {name:<26} {len(df):>7} rows")
    return tables


if __name__ == "__main__":
    build_from_cache()
