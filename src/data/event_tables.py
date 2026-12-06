"""
Parse raw StatsBomb event / lineup JSON into compact analysis tables.

Tables produced per match:
  * passes        - one row per pass (both teams)
  * shots         - one row per shot with pre-shot features (shot_features.py)
  * freeze_frames - player positions at the moment of each shot (viz only)
  * appearances   - one row per player-position stint with elapsed-time bounds
  * formations    - formation intervals per team (Starting XI + Tactical Shift)
  * team_stats    - team-level style indicators per match

Time handling: StatsBomb clocks restart at 45:00 for the second half, so
first-half stoppage time overlaps the second-half clock. We convert every
timestamp to *elapsed playing minutes* using the Half Start / Half End events.
Penalty shoot-outs (period 5) are excluded everywhere.
"""

import math
from collections import defaultdict

from src.features.shot_features import (
    freeze_frame_features,
    shot_angle,
    shot_distance,
)

PERIOD_CLOCK_START = {1: 0.0, 2: 45.0, 3: 90.0, 4: 105.0}

# ---------------------------------------------------------------------------
# StatsBomb position catalogue
# ---------------------------------------------------------------------------
# Nominal coordinates for a team attacking towards x = 120 (StatsBomb frame,
# where low y is the team's LEFT touchline when attacking left-to-right;
# verified against average pass locations of left/right backs in this data).
POSITION_INFO = {
    "Goalkeeper":                 ("GK", 5, 40),
    "Right Back":                 ("FB", 35, 70),
    "Right Center Back":          ("CB", 25, 52),
    "Center Back":                ("CB", 25, 40),
    "Left Center Back":           ("CB", 25, 28),
    "Left Back":                  ("FB", 35, 10),
    "Right Wing Back":            ("WB", 50, 72),
    "Left Wing Back":             ("WB", 50, 8),
    "Right Defensive Midfield":   ("DM", 45, 50),
    "Center Defensive Midfield":  ("DM", 45, 40),
    "Left Defensive Midfield":    ("DM", 45, 30),
    "Right Midfield":             ("WM", 65, 70),
    "Right Center Midfield":      ("CM", 58, 52),
    "Center Midfield":            ("CM", 58, 40),
    "Left Center Midfield":       ("CM", 58, 28),
    "Left Midfield":              ("WM", 65, 10),
    "Right Wing":                 ("W", 85, 70),
    "Right Attacking Midfield":   ("AM", 75, 55),
    "Center Attacking Midfield":  ("AM", 75, 40),
    "Left Attacking Midfield":    ("AM", 75, 25),
    "Left Wing":                  ("W", 85, 10),
    "Right Center Forward":       ("ST", 95, 48),
    "Center Forward":             ("ST", 98, 40),
    "Striker":                    ("ST", 98, 40),
    "Left Center Forward":        ("ST", 95, 32),
    "Secondary Striker":          ("ST", 88, 40),
}

# Coarse groups used as GNN node features.
COARSE_GROUP = {
    "GK": "GK", "CB": "DEF", "FB": "DEF", "WB": "DEF",
    "DM": "MID", "CM": "MID", "WM": "MID",
    "AM": "ATT", "W": "ATT", "ST": "ATT",
}


def position_group(position_name):
    info = POSITION_INFO.get(position_name)
    return info[0] if info else "UNK"


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def parse_clock(value):
    """'68:47' -> 68.7833 minutes."""
    if value is None:
        return None
    minutes, seconds = value.split(":")
    return int(minutes) + int(seconds) / 60.0


class MatchClock:
    """Converts (period, clock-minute) to elapsed playing minutes."""

    def __init__(self, events):
        starts, ends = {}, {}
        for e in events:
            period = e.get("period")
            if period not in PERIOD_CLOCK_START:
                continue
            t = e["minute"] + e["second"] / 60.0
            name = e["type"]["name"]
            if name == "Half Start":
                starts[period] = min(starts.get(period, t), t)
            elif name == "Half End":
                ends[period] = max(ends.get(period, t), t)
            else:
                # Fallback if Half End is missing.
                ends[period] = max(ends.get(period, t), t)

        self.periods = sorted(p for p in ends if p in PERIOD_CLOCK_START)
        self.start = {p: starts.get(p, PERIOD_CLOCK_START[p]) for p in self.periods}
        self.end = ends
        self.offset = {}
        acc = 0.0
        for p in self.periods:
            self.offset[p] = acc
            acc += max(0.0, self.end[p] - self.start[p])
        self.total = acc
        self.last_period = self.periods[-1] if self.periods else 2

    def elapsed(self, period, clock_minutes):
        if period not in self.offset:
            return self.total
        value = self.offset[period] + (clock_minutes - self.start[period])
        return min(max(value, self.offset[period]), self.offset[period] + (self.end[period] - self.start[period]))

    def event_elapsed(self, event):
        return self.elapsed(event["period"], event["minute"] + event["second"] / 60.0)


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

def _name(obj, key):
    value = obj.get(key)
    return value.get("name") if isinstance(value, dict) else None


def _id(obj, key):
    value = obj.get(key)
    return value.get("id") if isinstance(value, dict) else None


def extract_passes(events, match_id, clock):
    rows = []
    for e in events:
        if e["type"]["name"] != "Pass" or e.get("period") not in PERIOD_CLOCK_START:
            continue
        p = e.get("pass", {})
        loc = e.get("location") or [None, None]
        end = p.get("end_location") or [None, None]
        rows.append({
            "match_id": match_id,
            "event_id": e["id"],
            "period": e["period"],
            "minute": e["minute"],
            "second": e["second"],
            "elapsed": round(clock.event_elapsed(e), 3),
            "team": _name(e, "team"),
            "player_id": _id(e, "player"),
            "player": _name(e, "player"),
            "position": _name(e, "position"),
            "recipient_id": _id(p, "recipient"),
            "pass_recipient": _name(p, "recipient"),
            "x": loc[0], "y": loc[1],
            "end_x": end[0], "end_y": end[1],
            "pass_length": p.get("length"),
            "pass_height": _name(p, "height"),
            "pass_type": _name(p, "type"),
            "pass_outcome": _name(p, "outcome"),  # None == completed
            "cross": bool(p.get("cross", False)),
            "switch": bool(p.get("switch", False)),
            "through_ball": bool(p.get("through_ball", False)) or _name(p, "technique") == "Through Ball",
            "cut_back": bool(p.get("cut_back", False)),
            "under_pressure": bool(e.get("under_pressure", False)),
            "play_pattern": _name(e, "play_pattern"),
        })
    return rows


def extract_shots(events, match_meta, clock, keep_freeze_frames=False):
    passes_by_id = {e["id"]: e for e in events if e["type"]["name"] == "Pass"}
    shot_rows, ff_rows = [], []

    for e in events:
        if e["type"]["name"] != "Shot" or e.get("period") not in PERIOD_CLOCK_START:
            continue
        s = e.get("shot", {})
        loc = e.get("location")
        if not loc:
            continue
        x, y = float(loc[0]), float(loc[1])
        end = s.get("end_location") or [None, None, None]

        key_pass = passes_by_id.get(s.get("key_pass_id"))
        kp = key_pass.get("pass", {}) if key_pass else {}

        row = {
            "match_id": match_meta["match_id"],
            "competition": match_meta["competition"],
            "season": match_meta["season"],
            "match_date": match_meta["match_date"],
            "shot_id": e["id"],
            "period": e["period"],
            "minute": e["minute"],
            "second": e["second"],
            "elapsed": round(clock.event_elapsed(e), 3),
            "team": _name(e, "team"),
            "player_id": _id(e, "player"),
            "player": _name(e, "player"),
            "position": _name(e, "position"),
            "x": x,
            "y": y,
            "distance": shot_distance(x, y),
            "angle": shot_angle(x, y),
            "body_part": _name(s, "body_part"),
            "technique": _name(s, "technique"),
            "shot_type": _name(s, "type"),
            "play_pattern": _name(e, "play_pattern"),
            "first_time": int(bool(s.get("first_time", False))),
            "one_on_one": int(bool(s.get("one_on_one", False))),
            "open_goal": int(bool(s.get("open_goal", False))),
            "aerial_won": int(bool(s.get("aerial_won", False))),
            "follows_dribble": int(bool(s.get("follows_dribble", False))),
            "under_pressure": int(bool(e.get("under_pressure", False))),
            "assisted": int(key_pass is not None),
            "assist_cross": int(bool(kp.get("cross", False))),
            "assist_through_ball": int(bool(kp.get("through_ball", False)) or _name(kp, "technique") == "Through Ball"),
            "assist_cut_back": int(bool(kp.get("cut_back", False))),
            "assist_high": int(_name(kp, "height") == "High Pass"),
            "assist_set_piece": int(_name(kp, "type") in {"Corner", "Free Kick", "Throw-in"}),
        }
        row.update(freeze_frame_features(x, y, s.get("freeze_frame")))

        # ---- post-shot / reference columns (never used as model inputs) ----
        row["post_end_x"] = end[0] if len(end) > 0 else None
        row["post_end_y"] = end[1] if len(end) > 1 else None
        row["post_outcome"] = _name(s, "outcome")
        row["statsbomb_xg"] = s.get("statsbomb_xg")
        row["goal"] = int(_name(s, "outcome") == "Goal")
        shot_rows.append(row)

        if keep_freeze_frames:
            for p in s.get("freeze_frame") or []:
                ploc = p.get("location") or [None, None]
                ff_rows.append({
                    "shot_id": e["id"],
                    "x": ploc[0], "y": ploc[1],
                    "teammate": int(bool(p.get("teammate"))),
                    "keeper": int(_name(p, "position") == "Goalkeeper"),
                    "player": _name(p, "player"),
                })
    return shot_rows, ff_rows


def extract_appearances(lineups, match_id, clock):
    """One row per player-position stint, in elapsed minutes."""
    rows = []
    for team in lineups:
        for player in team["lineup"]:
            for stint in player.get("positions", []):
                from_period = stint.get("from_period") or 1
                to_period = stint.get("to_period") or clock.last_period
                start = clock.elapsed(from_period, parse_clock(stint.get("from")) or PERIOD_CLOCK_START.get(from_period, 0))
                if stint.get("to") is None:
                    end = clock.total
                else:
                    end = clock.elapsed(to_period, parse_clock(stint["to"]))
                if from_period not in PERIOD_CLOCK_START:
                    continue  # shoot-out cameo
                rows.append({
                    "match_id": match_id,
                    "team": team["team_name"],
                    "player_id": player["player_id"],
                    "player": player["player_name"],
                    "position": stint["position"],
                    "position_group": position_group(stint["position"]),
                    "start": round(start, 3),
                    "end": round(max(end, start), 3),
                    "minutes": round(max(0.0, end - start), 3),
                    "start_reason": stint.get("start_reason"),
                    "end_reason": stint.get("end_reason"),
                    "match_minutes": round(clock.total, 3),
                })
    return clean_appearances(rows)


FINAL_EXIT_REASONS = ("Substitution - Off", "Sending Off", "Red Card", "Second Yellow")


def clean_appearances(rows):
    """
    Repair StatsBomb lineup quirks:
      * a player substituted off / sent off cannot return, so every stint is
        clipped at the player's final exit time;
      * overlapping stints of the same player are trimmed so minutes are
        never double counted.
    """
    by_player = defaultdict(list)
    for r in rows:
        by_player[(r["team"], r["player_id"])].append(r)

    cleaned = []
    for stints in by_player.values():
        exits = [r["end"] for r in stints
                 if r["end_reason"] and r["end_reason"].startswith(FINAL_EXIT_REASONS)]
        cap = min(exits) if exits else None
        stints.sort(key=lambda r: r["start"])
        covered_until = -1.0
        for r in stints:
            start, end = r["start"], r["end"]
            if cap is not None:
                end = min(end, cap)
            start = max(start, covered_until)
            if end - start <= 1e-6:
                continue
            covered_until = end
            cleaned.append({**r, "start": round(start, 3), "end": round(end, 3),
                            "minutes": round(end - start, 3)})
    return cleaned


def extract_formations(events, match_id, clock):
    by_team = defaultdict(list)
    for e in events:
        name = e["type"]["name"]
        if name in ("Starting XI", "Tactical Shift") and e.get("tactics"):
            t = 0.0 if name == "Starting XI" else clock.event_elapsed(e)
            by_team[_name(e, "team")].append((t, str(e["tactics"].get("formation"))))

    rows = []
    for team, changes in by_team.items():
        changes.sort()
        for i, (t, formation) in enumerate(changes):
            t_end = changes[i + 1][0] if i + 1 < len(changes) else clock.total
            rows.append({
                "match_id": match_id,
                "team": team,
                "formation": formation,
                "start": round(t, 3),
                "end": round(t_end, 3),
                "minutes": round(max(0.0, t_end - t), 3),
                "is_starting": int(i == 0),
            })
    return rows


DEFENSIVE_ACTIONS = {"Pressure", "Duel", "Interception", "Ball Recovery",
                     "Block", "Clearance", "Foul Committed"}
PPDA_ACTIONS = {"Duel", "Interception", "Foul Committed"}


def extract_team_stats(events, match_meta, clock):
    """
    Team style indicators per match (both teams). All locations are in the
    acting team's own frame (StatsBomb orients every event so the acting
    team attacks towards x = 120).
    """
    teams = sorted({_name(e, "team") for e in events if e.get("team")})
    stats = {t: defaultdict(float) for t in teams}
    def_x = {t: [] for t in teams}

    for e in events:
        if e.get("period") not in PERIOD_CLOCK_START or not e.get("team"):
            continue
        team = _name(e, "team")
        st = stats[team]
        name = e["type"]["name"]
        loc = e.get("location")

        if name == "Pass":
            p = e.get("pass", {})
            ptype = _name(p, "type")
            st["passes"] += 1
            if _name(p, "outcome") is None:
                st["completed_passes"] += 1
            if (p.get("length") or 0) >= 30:
                st["long_passes"] += 1
            if p.get("cross"):
                st["crosses"] += 1
            if p.get("through_ball") or _name(p, "technique") == "Through Ball":
                st["through_balls"] += 1
            if loc and loc[0] <= 72 and ptype not in {"Kick Off", "Goal Kick"}:
                st["passes_own_60pct"] += 1  # used for opponent PPDA
            end = p.get("end_location")
            if end and end[0] >= 80:
                st["final_third_passes"] += 1
                if end[1] < 18 or end[1] > 62:
                    st["final_third_wide_passes"] += 1
        elif name == "Shot":
            s = e.get("shot", {})
            xg = s.get("statsbomb_xg") or 0.0
            st["shots"] += 1
            st["xg"] += xg
            if _name(s, "type") == "Penalty":
                st["penalties"] += 1
            else:
                st["np_xg"] += xg
            pattern = _name(e, "play_pattern")
            if pattern == "From Counter":
                st["counter_shots"] += 1
            if pattern in {"From Corner", "From Free Kick", "From Throw In"} or _name(s, "type") in {"Free Kick", "Corner", "Penalty"}:
                st["set_piece_xg"] += xg
            if loc and loc[0] >= 102 and 18 <= loc[1] <= 62:
                st["box_shots"] += 1

        if name in DEFENSIVE_ACTIONS and loc:
            def_x[team].append(loc[0])
            if name == "Pressure":
                st["pressures"] += 1
                if loc[0] >= 60:
                    st["pressures_opp_half"] += 1
            if name in PPDA_ACTIONS and loc[0] >= 48:
                st["ppda_actions"] += 1

    rows = []
    for team in teams:
        st = stats[team]
        opp = [t for t in teams if t != team]
        opp_st = stats[opp[0]] if opp else defaultdict(float)
        total_passes = st["passes"] + opp_st["passes"]
        is_home = team == match_meta["home_team"]
        goals_for = match_meta["home_score"] if is_home else match_meta["away_score"]
        goals_against = match_meta["away_score"] if is_home else match_meta["home_score"]
        rows.append({
            "match_id": match_meta["match_id"],
            "match_date": match_meta["match_date"],
            "team": team,
            "opponent": opp[0] if opp else None,
            "venue": "home" if is_home else "away",
            "goals_for": goals_for,
            "goals_against": goals_against,
            "points": 3 if goals_for > goals_against else (1 if goals_for == goals_against else 0),
            "shots": int(st["shots"]),
            "box_shots": int(st["box_shots"]),
            "xg": round(st["xg"], 4),
            "np_xg": round(st["np_xg"], 4),
            "xg_against": round(opp_st["xg"], 4),
            "set_piece_xg": round(st["set_piece_xg"], 4),
            "counter_shots": int(st["counter_shots"]),
            "passes": int(st["passes"]),
            "pass_accuracy": round(100 * st["completed_passes"] / st["passes"], 2) if st["passes"] else 0.0,
            "pass_share": round(100 * st["passes"] / total_passes, 2) if total_passes else 50.0,
            "long_pass_share": round(100 * st["long_passes"] / st["passes"], 2) if st["passes"] else 0.0,
            "crosses": int(st["crosses"]),
            "through_balls": int(st["through_balls"]),
            "final_third_passes": int(st["final_third_passes"]),
            "wide_final_third_share": round(100 * st["final_third_wide_passes"] / st["final_third_passes"], 2) if st["final_third_passes"] else 0.0,
            "pressures": int(st["pressures"]),
            "high_press_share": round(100 * st["pressures_opp_half"] / st["pressures"], 2) if st["pressures"] else 0.0,
            "defensive_line_height": round(sum(def_x[team]) / len(def_x[team]), 2) if def_x[team] else None,
            "ppda": round(opp_st["passes_own_60pct"] / st["ppda_actions"], 2) if st["ppda_actions"] else None,
        })
    return rows


def match_meta_from_json(m):
    return {
        "match_id": m["match_id"],
        "match_date": m.get("match_date"),
        "competition": m["competition"]["competition_name"],
        "season": m["season"]["season_name"],
        "competition_id": m["competition"]["competition_id"],
        "season_id": m["season"]["season_id"],
        "home_team": m["home_team"]["home_team_name"],
        "away_team": m["away_team"]["away_team_name"],
        "home_score": m.get("home_score"),
        "away_score": m.get("away_score"),
        "match_week": m.get("match_week"),
        "stage": (m.get("competition_stage") or {}).get("name"),
    }


def legacy_event_frame(events):
    """
    Minimal statsbombpy-style flat frame so existing functions such as
    src.analytics.match_analysis.get_team_summary can be reused unchanged.
    """
    import pandas as pd

    rows = []
    for e in events:
        if e.get("period") not in PERIOD_CLOCK_START:
            continue
        rows.append({
            "team": _name(e, "team"),
            "type": e["type"]["name"],
            "pass_outcome": _name(e.get("pass", {}), "outcome") if e["type"]["name"] == "Pass" else None,
            "shot_outcome": _name(e.get("shot", {}), "outcome") if e["type"]["name"] == "Shot" else None,
            "shot_statsbomb_xg": (e.get("shot") or {}).get("statsbomb_xg") if e["type"]["name"] == "Shot" else math.nan,
        })
    return pd.DataFrame(rows)


# Event types counted per player, with the column names of the original
# player_multi_match.csv (src/data/build_player_dataset.py).
_PLAYER_COUNT_TYPES = {"Carry": "carries", "Pressure": "pressures", "Duel": "duels",
                       "Interception": "interceptions", "Ball Recovery": "ball_recoveries"}


def extract_player_match_stats(events, match_id, appearances):
    """
    Per player-match counts with the same columns and definitions as the
    original player_multi_match.csv (build_player_dataset.extract_player_stats),
    computed from raw JSON so any StatsBomb competition can be processed
    without statsbombpy.

    Differences from the original script (documented in docs/DATA.md):
      * minutes come from the repaired appearance stints (elapsed playing time,
        red cards and stoppage time handled) instead of whole-minute
        Starting XI / substitution arithmetic;
      * penalty shoot-out events (period 5) are excluded.
    `appearances` is the output of extract_appearances for the same match.
    """
    stats = {}

    def row(pid, name, team):
        if pid not in stats:
            stats[pid] = {"match_id": match_id, "player_id": int(pid), "player": name, "team": team,
                          "minutes": 0.0, "passes": 0, "completed_passes": 0, "shots": 0, "goals": 0,
                          "xg": 0.0, **{c: 0 for c in _PLAYER_COUNT_TYPES.values()}}
        return stats[pid]

    for a in appearances:
        row(a["player_id"], a["player"], a["team"])["minutes"] += float(a["minutes"])

    for e in events:
        if e.get("period") not in PERIOD_CLOCK_START or "player" not in e:
            continue
        r = row(_id(e, "player"), _name(e, "player"), _name(e, "team"))
        etype = e["type"]["name"]
        if etype == "Pass":
            r["passes"] += 1
            if _name(e.get("pass", {}), "outcome") is None:
                r["completed_passes"] += 1
        elif etype == "Shot":
            shot = e.get("shot", {})
            r["shots"] += 1
            r["goals"] += int(_name(shot, "outcome") == "Goal")
            r["xg"] += float(shot.get("statsbomb_xg") or 0.0)
        elif etype in _PLAYER_COUNT_TYPES:
            r[_PLAYER_COUNT_TYPES[etype]] += 1

    out = []
    for r in stats.values():
        r["minutes"] = round(r["minutes"], 3)
        r["xg"] = round(r["xg"], 4)
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# One spelling per player
# ---------------------------------------------------------------------------

def _clean_name(name):
    # some StatsBomb files carry an SQL-style doubled apostrophe ("N''Golo Kanté")
    return name.replace("''", "'") if isinstance(name, str) else name


def canonical_player_names(frames):
    """
    player_id -> a single display name. The raw JSON spells a few players
    differently across matches (Premier League 2015/16: "N''Golo Kanté" /
    "N'Golo Kanté", "Fernando Luiz Rosa" / "Roza"), which would split one
    player into two rows wherever tables are grouped by (player_id, player).
    Doubled apostrophes are collapsed, then the most frequent spelling wins
    (ties: alphabetical). Only names change; ids and statistics do not.
    """
    from collections import Counter

    counts = Counter()
    for df in frames:
        if "player_id" in df and "player" in df:
            counts.update(zip(df["player_id"], map(_clean_name, df["player"])))
    best = {}
    for (pid, name), n in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0][1]))):
        best.setdefault(pid, name)
    return best


def apply_player_names(df, names):
    """Rewrite player / pass_recipient names in place from canonical_player_names."""
    if "player_id" in df and "player" in df:
        df["player"] = df["player_id"].map(names).fillna(df["player"].map(_clean_name))
    if "recipient_id" in df and "pass_recipient" in df:
        df["pass_recipient"] = df["recipient_id"].map(names).fillna(df["pass_recipient"].map(_clean_name))
    return df
