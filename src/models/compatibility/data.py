"""
Data access for the role-aware compatibility extension.

Everything is computed from a *reference set of matches* so that the same
code serves two purposes:
  * evaluation  - reference = matches strictly BEFORE the target match
                  (rolling history, no information from the target match)
  * description - reference = the whole season (dashboard)

Terminology used throughout (and in the dashboard):
  OBSERVED interaction  - measured from matches in which both players were on
                          the pitch together (per 90 shared minutes)
  HYPOTHETICAL estimate - pair has < MIN_OBSERVED_SHARED shared minutes in the
                          reference matches; only profile-based components
                          are available
"""

import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data.event_tables import POSITION_INFO
from src.data.validation import load_table

MIN_PROFILE_MINUTES = 90.0
POOL_MINUTES = 270.0
MIN_OBSERVED_SHARED = 90.0

PER90_STATS = [
    "passes", "progressive_passes", "through_balls", "key_passes", "xa",
    "carries", "progressive_carries", "successful_dribbles", "shots", "np_xg",
    "box_receptions", "final_third_receptions", "progressive_receptions",
    "through_ball_receptions", "pressures", "tackles", "interceptions", "blocks",
    "recoveries", "regain_involvements", "xg_chain",
]

# Role axes: each is the mean percentile (within the reference pool) of its stats.
ROLE_AXES = {
    "creation":     ["xa_p90", "key_passes_p90", "through_balls_p90"],
    "progression":  ["progressive_passes_p90", "progressive_carries_p90"],
    "threat":       ["np_xg_p90", "shots_p90", "box_receptions_p90"],
    # EVENT-DERIVED PROXY - where the player received the ball, not tracking data
    "runner_proxy": ["through_ball_receptions_p90", "progressive_receptions_p90", "box_receptions_p90"],
    "retention":    ["passes_p90", "pass_completion"],
    "defending":    ["def_actions_p90", "pressures_p90", "recoveries_p90", "regain_involvements_p90"],
}
AXIS_NAMES = list(ROLE_AXES)

# Directed relation types for the relational GNN (u -> v per 90 shared min).
DIRECTED_RELATIONS = ["passes", "progressive_passes", "chance_creating", "final_third_receptions", "box_receptions"]
# Undirected joint relations (historical joint involvement per 90 shared min).
JOINT_RELATIONS = ["xg_chain_together", "regains_together"]


def _overlap(a, b):
    return sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


class InteractionData:
    def __init__(self):
        self.appearances = load_table("appearances.csv")
        self.matches = load_table("matches.csv").sort_values(["match_date", "match_id"])
        self.roles = pd.read_csv(_processed("player_match_roles.csv"))
        directed = pd.read_csv(_processed("pair_match_directed.csv"))
        joint = pd.read_csv(_processed("pair_match_joint.csv"))

        self.order = {m: i for i, m in enumerate(self.matches["match_id"])}
        self.match_date = dict(zip(self.matches["match_id"], self.matches["match_date"]))

        app = self.appearances
        self.minutes = app.groupby(["match_id", "player_id"])["minutes"].sum().to_dict()
        self.names = dict(zip(app["player_id"], app["player"]))
        self.team_matches = (app.groupby("team")["match_id"].unique()
                             .apply(lambda ids: sorted(ids, key=self.order.get)).to_dict())

        # main position per player-match and intervals
        self.main_pos = (app.groupby(["match_id", "player_id", "position"])["minutes"].sum()
                         .reset_index().sort_values("minutes").drop_duplicates(["match_id", "player_id"], keep="last")
                         .set_index(["match_id", "player_id"])["position"].to_dict())
        self.started = set(map(tuple, app[app["start_reason"] == "Starting XI"][["match_id", "player_id"]].to_numpy()))
        self.match_minutes = app.groupby("match_id")["match_minutes"].first().to_dict()

        self.shared = {}
        for (m, team), g in app.groupby(["match_id", "team"]):
            iv = {pid: list(zip(r["start"], r["end"])) for pid, r in g.groupby("player_id")}
            for u, v in itertools.combinations(sorted(iv), 2):
                sh = _overlap(iv[u], iv[v])
                if sh > 0:
                    self.shared[(m, u, v)] = sh
        self.match_players = app.groupby(["match_id", "team"])["player_id"].unique().apply(set).to_dict()

        directed["chance_creating"] = directed["key_passes"] + directed["through_balls"]
        self.directed = {(r.match_id, r.from_id, r.to_id): {k: getattr(r, k) for k in DIRECTED_RELATIONS + ["xa", "through_balls", "key_passes"]}
                         for r in directed.itertuples()}
        self.joint = {}
        for r in joint.itertuples():
            u, v = min(r.u_id, r.v_id), max(r.u_id, r.v_id)
            self.joint[(r.match_id, u, v)] = {"xg_chain_together": r.xg_chain_together,
                                              "regains_together": r.regains_together,
                                              "shot_possessions_together": r.shot_possessions_together}

    # ------------------------------------------------------------------ history
    def history(self, team, target_match):
        ms = self.team_matches.get(team, [])
        return [m for m in ms if self.order[m] < self.order[target_match]]

    def all_reference(self, team):
        return list(self.team_matches.get(team, []))

    # ------------------------------------------------------------------ profiles
    def profiles(self, match_ids):
        """Per-90 role profiles + role-axis percentiles over a set of matches (all teams)."""
        r = self.roles[self.roles["match_id"].isin(match_ids)].copy()
        r["minutes"] = [self.minutes.get((m, p), 0.0) for m, p in zip(r["match_id"], r["player_id"])]
        r["def_actions_cnt"] = r[["tackles", "interceptions", "blocks"]].sum(axis=1)
        agg_cols = [c for c in r.columns if c not in ("match_id", "player_id", "player", "team")]
        prof = r.groupby("player_id")[agg_cols].sum()
        prof = prof[prof["minutes"] > 0]
        for s in PER90_STATS:
            prof[f"{s}_p90"] = prof[s] / prof["minutes"] * 90 if s in prof else 0.0
        prof["def_actions_p90"] = prof["def_actions_cnt"] / prof["minutes"] * 90
        prof["pass_completion"] = np.where(prof["passes"] > 0, 100 * prof["completed_passes"] / prof["passes"].clip(lower=1), np.nan)
        prof["avg_x"] = prof["touch_x_sum"] / prof["touches"].clip(lower=1)
        prof["avg_y"] = prof["touch_y_sum"] / prof["touches"].clip(lower=1)
        prof["def_height"] = np.where(prof["def_actions"] > 0, prof["def_x_sum"] / prof["def_actions"].clip(lower=1), np.nan)

        pool = prof[prof["minutes"] >= POOL_MINUTES]
        if len(pool) < 20:
            pool = prof[prof["minutes"] >= MIN_PROFILE_MINUTES]
        stat_cols = sorted({c for cols in ROLE_AXES.values() for c in cols})
        for c in stat_cols:
            ref = np.sort(pool[c].dropna().to_numpy())
            vals = prof[c].to_numpy()
            pct = np.searchsorted(ref, vals, side="right") / max(1, len(ref))
            prof[f"pct_{c}"] = np.where(np.isnan(vals), 0.5, pct)
        for axis, cols in ROLE_AXES.items():
            prof[axis] = prof[[f"pct_{c}" for c in cols]].mean(axis=1)
        prof["profile_reliable"] = prof["minutes"] >= MIN_PROFILE_MINUTES
        prof["player"] = [self.names.get(p, str(p)) for p in prof.index]
        return prof

    # ------------------------------------------------------------------ pairs
    def pair_observed(self, match_ids, u, v):
        """Observed interaction aggregates for a pair over reference matches."""
        u, v = min(u, v), max(u, v)
        shared = 0.0
        out = defaultdict(float)
        matches_together = 0
        for m in match_ids:
            sh = self.shared.get((m, u, v), 0.0)
            if sh <= 0:
                continue
            shared += sh
            matches_together += 1
            for a, b, direction in ((u, v, "uv"), (v, u, "vu")):
                d = self.directed.get((m, a, b))
                if d:
                    for k, val in d.items():
                        out[f"{k}_{direction}"] += val
            j = self.joint.get((m, u, v))
            if j:
                for k, val in j.items():
                    out[k] += val
        out = dict(out)
        out["shared_minutes"] = shared
        out["matches_together"] = matches_together
        return out

    def target_pairs(self, team, match_id, min_shared=30.0):
        """Candidate pairs in a target match with their OBSERVED outcomes in that match."""
        players = sorted(self.match_players.get((match_id, team), []))
        rows = []
        for u, v in itertools.combinations(players, 2):
            sh = self.shared.get((match_id, u, v), 0.0)
            if sh < min_shared:
                continue
            j = self.joint.get((match_id, u, v), {})
            rows.append({
                "match_id": match_id, "team": team, "u": u, "v": v, "shared": sh,
                "attack_rate": 90 * j.get("xg_chain_together", 0.0) / sh,
                "defence_rate": 90 * j.get("regains_together", 0.0) / sh,
            })
        return pd.DataFrame(rows)

    def nominal_xy(self, match_id, player_id):
        pos = self.main_pos.get((match_id, player_id))
        info = POSITION_INFO.get(pos, ("MID", 60, 40))
        return info[1], info[2], pos


def _processed(name):
    from src.config import PROCESSED_DIR
    path = PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m src.features.interaction_features`.")
    return path
