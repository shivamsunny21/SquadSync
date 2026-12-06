"""
Graph construction for the GNN player-compatibility experiment.

One graph per (match, team):
  nodes  - players who featured for >= MIN_NODE_MINUTES
  edges  - undirected completed-pass counts between two teammates
           (A->B plus B->A), used as weighted edges for message passing
  pairs  - every pair of teammates who shared >= MIN_SHARED_MINUTES on the
           pitch. Each pair has an OBSERVED label:
               strong link = 1  if completed passes between them >= threshold
                             0  otherwise
           so no negative sampling is required.

Node features (no information about held-out pairs leaks into them):
  * per-90 profile (existing FEATURES list from src/models/player_similarity.py)
    computed ONLY from training-period matches; for a training graph the
    match itself is excluded (leave-one-match-out). The per-90 profile is
    computed with the existing aggregate_players / add_per90_features
    functions from src/features/build_player_features.py.
  * profile_missing flag (player has < MIN_PROFILE_MINUTES of reference data;
    profile then imputed with the training median of their position group)
  * nominal pitch coordinates of the player's main position in that match
  * coarse position group one-hot (GK / DEF / MID / ATT)
  * share of the match played, started flag
"""

import contextlib
import io
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.event_tables import COARSE_GROUP, POSITION_INFO
from src.data.validation import load_table
from src.features.build_player_features import add_per90_features, aggregate_players
from src.models.player_similarity import FEATURES as PROFILE_FEATURES

MIN_NODE_MINUTES = 10.0
MIN_SHARED_MINUTES = 10.0
MIN_PROFILE_MINUTES = 90.0
COARSE_GROUPS = ["GK", "DEF", "MID", "ATT"]

NODE_FEATURES = (
    PROFILE_FEATURES
    + ["profile_missing", "pos_x", "pos_y"]
    + [f"grp_{g}" for g in COARSE_GROUPS]
    + ["minutes_share", "started"]
)
PAIR_FEATURES = ["shared_share"]


@dataclass
class TeamGraph:
    match_id: int
    team: str
    match_date: str
    opponent: str
    node_ids: list
    node_names: list
    node_positions: list
    x_raw: np.ndarray                 # [N, F] unscaled node features
    pairs: np.ndarray                 # [P, 2] node indices (i < j)
    pair_weight: np.ndarray           # [P]   completed passes between the pair
    pair_feat: np.ndarray             # [P, 1] shared minutes / match minutes
    match_minutes: float
    meta: dict = field(default_factory=dict)

    def labels(self, threshold):
        return (self.pair_weight >= threshold).astype(np.float32)

    @property
    def n_nodes(self):
        return len(self.node_ids)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_inputs():
    appearances = load_table("appearances.csv")
    passes = load_table("passes.csv")
    matches = load_table("matches.csv")
    player_match = load_table("player_multi_match.csv")
    return appearances, passes, matches, player_match


def _intervals(app_rows):
    return list(zip(app_rows["start"].to_numpy(), app_rows["end"].to_numpy()))


def _overlap(a, b):
    return sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def _main_position(app_rows):
    by_pos = app_rows.groupby("position")["minutes"].sum()
    return by_pos.idxmax()


def pair_pass_counts(passes, match_id, team):
    completed = passes[
        (passes["match_id"] == match_id)
        & (passes["team"] == team)
        & passes["pass_outcome"].isna()
        & passes["recipient_id"].notna()
    ]
    counts = {}
    for (u, v), n in completed.groupby(["player_id", "recipient_id"]).size().items():
        key = (min(int(u), int(v)), max(int(u), int(v)))
        counts[key] = counts.get(key, 0) + int(n)
    return counts


# ---------------------------------------------------------------------------
# Leakage-safe player profiles
# ---------------------------------------------------------------------------

def compute_profiles(player_match, match_ids):
    """Per-90 profiles from a subset of matches using the existing feature code."""
    subset = player_match[player_match["match_id"].isin(match_ids)]
    if subset.empty:
        return pd.DataFrame(columns=["player_id", "minutes"] + PROFILE_FEATURES).set_index("player_id")
    with contextlib.redirect_stdout(io.StringIO()):
        profiles = aggregate_players(subset)
        profiles = profiles[profiles["minutes"] > 0].copy()
        profiles = add_per90_features(profiles)
    profiles["pass_accuracy"] = profiles["pass_accuracy"].astype(float)
    return profiles.set_index("player_id")[["minutes"] + PROFILE_FEATURES]


class ProfileProvider:
    """
    Returns node profiles that never use the target match or any
    validation/test match.
    """

    def __init__(self, player_match, train_match_ids):
        self.player_match = player_match
        self.train_ids = list(train_match_ids)
        self.full_train = compute_profiles(player_match, self.train_ids)
        self._lomo_cache = {}

    def for_match(self, match_id):
        if match_id in self.train_ids:
            if match_id not in self._lomo_cache:
                ids = [m for m in self.train_ids if m != match_id]
                self._lomo_cache[match_id] = compute_profiles(self.player_match, ids)
            return self._lomo_cache[match_id]
        return self.full_train


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def _node_feature_row(profile_row, main_position, minutes, match_minutes, started):
    group, px, py = POSITION_INFO.get(main_position, ("MID", 60, 40))
    coarse = COARSE_GROUP.get(group, "MID")
    missing = profile_row is None
    values = {f: (np.nan if missing else float(profile_row[f])) for f in PROFILE_FEATURES}
    values.update({
        "profile_missing": float(missing),
        "pos_x": px / 120.0,
        "pos_y": py / 80.0,
        "minutes_share": min(1.0, minutes / max(match_minutes, 1.0)),
        "started": float(started),
    })
    for g in COARSE_GROUPS:
        values[f"grp_{g}"] = float(coarse == g)
    values["_coarse"] = coarse
    return values


def build_team_match_graphs(profile_provider, appearances, passes, matches):
    match_info = matches.set_index("match_id")
    graphs = []
    for (match_id, team), apps in appearances.groupby(["match_id", "team"]):
        match_minutes = float(apps["match_minutes"].iloc[0])
        profiles = profile_provider.for_match(match_id)
        counts = pair_pass_counts(passes, match_id, team)

        players = []
        for pid, rows in apps.groupby("player_id"):
            minutes = rows["minutes"].sum()
            if minutes < MIN_NODE_MINUTES:
                continue
            prof = profiles.loc[pid] if pid in profiles.index and profiles.loc[pid, "minutes"] >= MIN_PROFILE_MINUTES else None
            started = (rows["start_reason"] == "Starting XI").any()
            pos = _main_position(rows)
            feats = _node_feature_row(prof, pos, minutes, match_minutes, started)
            players.append((int(pid), rows["player"].iloc[0], pos, _intervals(rows), feats))

        players.sort(key=lambda p: p[0])
        pairs, weights, shared = [], [], []
        for i, j in itertools.combinations(range(len(players)), 2):
            sh = _overlap(players[i][3], players[j][3])
            if sh < MIN_SHARED_MINUTES:
                continue
            key = (players[i][0], players[j][0])
            pairs.append((i, j))
            weights.append(counts.get(key, 0))
            shared.append(min(1.0, sh / match_minutes))

        if len(pairs) < 10:
            continue
        info = match_info.loc[match_id]
        opponent = info["away_team"] if info["home_team"] == team else info["home_team"]
        graphs.append(TeamGraph(
            match_id=int(match_id), team=team, match_date=str(info["match_date"]),
            opponent=opponent,
            node_ids=[p[0] for p in players],
            node_names=[p[1] for p in players],
            node_positions=[p[2] for p in players],
            x_raw=np.array([[p[4][f] for f in NODE_FEATURES] for p in players], dtype=np.float64),
            pairs=np.array(pairs, dtype=np.int64),
            pair_weight=np.array(weights, dtype=np.float32),
            pair_feat=np.array(shared, dtype=np.float32).reshape(-1, 1),
            match_minutes=match_minutes,
            meta={"coarse": [p[4]["_coarse"] for p in players]},
        ))
    graphs.sort(key=lambda g: (g.match_date, g.match_id, g.team))
    return graphs


def build_season_graph(team, appearances, passes, player_match, min_minutes=90.0):
    """
    'Average match' graph of a team for inference / dashboard:
      edge weight = completed passes between the pair per match played together
      node profile = full-season profile (descriptive use, not evaluation)
    Pair feature shared_share is set to 1.0 (hypothetical full match together).
    """
    apps = appearances[appearances["team"] == team]
    profiles = compute_profiles(player_match, apps["match_id"].unique())

    season_minutes = apps.groupby("player_id")["minutes"].sum()
    keep = season_minutes[season_minutes >= min_minutes].index
    apps = apps[apps["player_id"].isin(keep)]

    totals, together = {}, {}
    for match_id, g in apps.groupby("match_id"):
        counts = pair_pass_counts(passes, match_id, team)
        iv = {pid: _intervals(r) for pid, r in g.groupby("player_id")}
        for u, v in itertools.combinations(sorted(iv), 2):
            if _overlap(iv[u], iv[v]) >= MIN_SHARED_MINUTES:
                key = (int(u), int(v))
                together[key] = together.get(key, 0) + 1
                totals[key] = totals.get(key, 0) + counts.get(key, 0)

    players = []
    for pid, rows in apps.groupby("player_id"):
        prof = profiles.loc[pid] if pid in profiles.index and profiles.loc[pid, "minutes"] >= MIN_PROFILE_MINUTES else None
        pos = _main_position(rows)
        feats = _node_feature_row(prof, pos, 90.0, 90.0, True)
        players.append((int(pid), rows["player"].iloc[0], pos, feats, float(rows["minutes"].sum()),
                        int(rows["match_id"].nunique())))
    players.sort(key=lambda p: p[0])

    pairs, weights, n_together = [], [], []
    for i, j in itertools.combinations(range(len(players)), 2):
        key = (players[i][0], players[j][0])
        pairs.append((i, j))
        n = together.get(key, 0)
        n_together.append(n)
        weights.append(totals.get(key, 0) / n if n else 0.0)

    return TeamGraph(
        match_id=-1, team=team, match_date="season", opponent="",
        node_ids=[p[0] for p in players],
        node_names=[p[1] for p in players],
        node_positions=[p[2] for p in players],
        x_raw=np.array([[p[3][f] for f in NODE_FEATURES] for p in players], dtype=np.float64),
        pairs=np.array(pairs, dtype=np.int64),
        pair_weight=np.array(weights, dtype=np.float32),
        pair_feat=np.ones((len(pairs), 1), dtype=np.float32),
        match_minutes=90.0,
        meta={
            "coarse": [p[3]["_coarse"] for p in players],
            "season_minutes": [p[4] for p in players],
            "matches": [p[5] for p in players],
            "matches_together": n_together,
            "total_passes_together": [totals.get((players[i][0], players[j][0]), 0) for i, j in pairs],
        },
    )


# ---------------------------------------------------------------------------
# Scaling / imputation (fit on training graphs only)
# ---------------------------------------------------------------------------

class NodeFeatureScaler:
    def fit(self, graphs):
        x = np.concatenate([g.x_raw for g in graphs])
        coarse = sum((g.meta["coarse"] for g in graphs), [])
        df = pd.DataFrame(x, columns=NODE_FEATURES)
        df["_coarse"] = coarse
        n_prof = len(PROFILE_FEATURES)
        self.group_medians = (
            df[df["profile_missing"] == 0].groupby("_coarse")[PROFILE_FEATURES].median()
        )
        self.global_median = df[df["profile_missing"] == 0][PROFILE_FEATURES].median()
        imputed = self._impute(x, coarse)
        self.mean = imputed.mean(axis=0)
        self.std = imputed.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        self.n_prof = n_prof
        return self

    def _impute(self, x, coarse):
        x = x.copy()
        for row, grp in enumerate(coarse):
            for k, f in enumerate(PROFILE_FEATURES):
                if np.isnan(x[row, k]):
                    if grp in self.group_medians.index and not np.isnan(self.group_medians.loc[grp, f]):
                        x[row, k] = self.group_medians.loc[grp, f]
                    else:
                        x[row, k] = self.global_median[f]
        return x

    def transform(self, graph):
        x = self._impute(graph.x_raw, graph.meta["coarse"])
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "group_medians": self.group_medians.to_dict(orient="index"),
            "global_median": self.global_median.to_dict(),
            "features": NODE_FEATURES,
        }

    @classmethod
    def from_dict(cls, d):
        s = cls()
        s.mean = np.array(d["mean"])
        s.std = np.array(d["std"])
        s.group_medians = pd.DataFrame.from_dict(d["group_medians"], orient="index")
        s.global_median = pd.Series(d["global_median"])
        s.n_prof = len(PROFILE_FEATURES)
        return s


def chronological_split(graphs, n_train=22, n_val=6):
    """Split by MATCH in date order (no future matches in training)."""
    dates = sorted({(g.match_date, g.match_id) for g in graphs})
    ids = [m for _, m in dates]
    train_ids, val_ids, test_ids = ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]
    return train_ids, val_ids, test_ids
