"""
Expected Threat (xT) and player value ratings across the four 2015/16 leagues (added 2026-12-14).

    python -m src.models.value.xt

Method (Singh 2018, "Introducing Expected Threat"): split the pitch into a 16 x 12 grid. For every
cell z, from open-play actions,
    s(z) = P(shoot | ball in z),  m(z) = P(move | ball in z) = 1 - s(z)
    g(z) = mean StatsBomb xG of open-play shots from z     (xG instead of goals: less noisy)
    T(z -> z') = P(a move from z is completed and ends in z')
and solve xT = s * g + m * T xT by iteration. A completed open-play pass or carry from z to z'
is worth xT(z') - xT(z) ("xT added"); failed moves, set pieces, penalties are worth 0 here.
xT is a function of ball location only: it says how dangerous a place is, not who is nearby
(event data has no off-ball positions).

Validation (reported, never assumed):
  * leave-one-league-out: fit the grid on three leagues, score one random action per possession
    of the fourth, and test how well xT(start) ranks "this possession produces a shot / a goal",
    against the distance to goal (a hand-made location score). AUCs with 95 % CIs from a
    bootstrap over matches; the difference is paired.
  * league invariance: correlation between grids fitted on each league separately.
  * player-level reliability: split-half (alternate appearances) Spearman of xT/90 and of simpler
    per-90 volumes, for players with >= 450 minutes in each half, bootstrap CIs over players.

Outputs: artifacts/cross_league/value/
    xt_grids.json, validation.json, player_ratings.csv, team_profiles.csv, team_zones.parquet,
    top_actions.parquet
"""

import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import BIG_LEAGUES_2015_16, PROJECT_ROOT, SEED, dataset_dirs
from src.data.event_tables import COARSE_GROUP
from src.data.multi_league import LEAGUE_NAMES, built

NX, NY = 16, 12
OUT_DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
MIN_MINUTES = 900          # ratings shown / ranked only above this
N_BOOT = 200


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------

def cell(x, y, nx=NX, ny=NY):
    cx = np.clip((np.asarray(x, dtype=float) / 120.0 * nx).astype(int), 0, nx - 1)
    cy = np.clip((np.asarray(y, dtype=float) / 80.0 * ny).astype(int), 0, ny - 1)
    return cy * nx + cx


def open_play(actions):
    """Moves and shots used to fit and to value xT: open play, no penalties."""
    return actions[~actions["set_piece"] & ~actions["penalty"]]


def fit_xt(actions, nx=NX, ny=NY, max_iter=100, tol=1e-7):
    a = open_play(actions)
    n = nx * ny
    moves = a[a["type"].isin(["pass", "carry"])]
    shots = a[a["type"] == "shot"]
    start_m = cell(moves["x"], moves["y"], nx, ny)
    start_s = cell(shots["x"], shots["y"], nx, ny)
    n_move = np.bincount(start_m, minlength=n).astype(float)
    n_shot = np.bincount(start_s, minlength=n).astype(float)
    xg_sum = np.bincount(start_s, weights=shots["xg"].to_numpy(float), minlength=n)
    total = n_move + n_shot
    s = np.divide(n_shot, total, out=np.zeros(n), where=total > 0)
    m = np.divide(n_move, total, out=np.zeros(n), where=total > 0)
    g = np.divide(xg_sum, n_shot, out=np.zeros(n), where=n_shot > 0)
    ok = moves["success"].to_numpy(bool)
    end = cell(moves["end_x"].to_numpy()[ok], moves["end_y"].to_numpy()[ok], nx, ny)
    T = np.zeros((n, n))
    np.add.at(T, (start_m[ok], end), 1.0)
    T = np.divide(T, n_move[:, None], out=np.zeros_like(T), where=n_move[:, None] > 0)
    xt = np.zeros(n)
    for it in range(max_iter):
        new = s * g + m * (T @ xt)
        if np.max(np.abs(new - xt)) < tol:
            xt = new
            break
        xt = new
    return {"xt": xt, "s": s, "m": m, "g": g, "n_move": n_move, "n_shot": n_shot, "iterations": it + 1,
            "nx": nx, "ny": ny}


def load_grid(league=None):
    """Saved xT grid (pooled, or one league's) as a flat array of NX * NY cells."""
    with open(OUT_DIR / "xt_grids.json", "r", encoding="utf-8") as f:
        g = json.load(f)
    return np.array((g["leagues"][league] if league else g["pooled"])["xt"])


def value_actions(actions, xt, nx=NX, ny=NY):
    """xT added per action: completed open-play passes and carries only."""
    v = np.zeros(len(actions))
    mv = (actions["type"].isin(["pass", "carry"]) & actions["success"] & ~actions["set_piece"]).to_numpy()
    sub = actions[mv]
    v[mv] = xt[cell(sub["end_x"], sub["end_y"], nx, ny)] - xt[cell(sub["x"], sub["y"], nx, ny)]
    return v


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _auc_boot(y, scores, groups, rng, n_boot=N_BOOT):
    """AUC of each score and paired differences vs the last score, bootstrap over groups (matches)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_group = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    point = [roc_auc_score(y, s) for s in scores]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_group[p] for p in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        boots.append([roc_auc_score(yy, s[idx]) for s in scores])
    boots = np.array(boots)
    ci = [list(np.percentile(boots[:, k], [2.5, 97.5])) for k in range(len(scores))]
    diff = [list(np.percentile(boots[:, k] - boots[:, -1], [2.5, 97.5])) for k in range(len(scores) - 1)]
    return point, ci, diff


def leave_one_league_out(actions_by_league, rng):
    out = {}
    for held in actions_by_league:
        train = pd.concat([a for k, a in actions_by_league.items() if k != held], ignore_index=True)
        grid = fit_xt(train)["xt"]
        own = fit_xt(actions_by_league[held])["xt"]
        test = actions_by_league[held]
        test = test[test["type"].isin(["pass", "carry"]) & ~test["set_piece"]]
        test = test.groupby(["match_id", "possession", "team"], observed=True).sample(1, random_state=SEED)
        c = cell(test["x"], test["y"])
        dist = -np.hypot(120.0 - test["x"].to_numpy(float), 40.0 - test["y"].to_numpy(float))
        res = {"n_possessions": int(len(test))}
        for target, y in [("shot", (test["possession_xg"] > 0).to_numpy(int)),
                          ("goal", (test["possession_goal"] > 0).to_numpy(int))]:
            point, ci, diff = _auc_boot(y, [grid[c], own[c], dist], test["match_id"].to_numpy(), rng)
            res[target] = {"positive_rate": float(y.mean()),
                           "auc_xt_other_leagues": point[0], "ci_xt_other_leagues": ci[0],
                           "auc_xt_same_league_in_sample": point[1], "ci_xt_same_league_in_sample": ci[1],
                           "auc_distance_to_goal": point[2], "ci_distance_to_goal": ci[2],
                           "diff_xt_other_vs_distance_ci95": diff[0]}
        out[held] = res
        print(f"  LOLO {held}: shot AUC xT {res['shot']['auc_xt_other_leagues']:.3f} vs distance "
              f"{res['shot']['auc_distance_to_goal']:.3f}; goal AUC {res['goal']['auc_xt_other_leagues']:.3f} vs "
              f"{res['goal']['auc_distance_to_goal']:.3f}")
    return out


def split_half_reliability(actions, apps, rng, min_half=450):
    """Spearman between per-90 rates on alternate appearances (1st, 3rd, ... vs 2nd, 4th, ...)."""
    from scipy.stats import spearmanr
    order = apps.groupby(["league_key", "match_id", "player_id"], observed=True)["minutes"].sum().reset_index()
    dates = pd.concat([pd.read_csv(dataset_dirs(k)[0] / "matches.csv", usecols=["match_id", "match_date"])
                       for k in order["league_key"].unique()])
    order = order.merge(dates, on="match_id").sort_values(["player_id", "match_date", "match_id"])
    order["half"] = order.groupby("player_id").cumcount() % 2
    mins = order.groupby(["player_id", "half"])["minutes"].sum().unstack(fill_value=0)
    keep = mins[(mins[0] >= min_half) & (mins[1] >= min_half)].index
    a = actions.merge(order[["match_id", "player_id", "half"]], on=["match_id", "player_id"])
    a = a[a["player_id"].isin(keep)]
    mv = a["type"].isin(["pass", "carry"]) & a["success"] & ~a["set_piece"]
    a = a.assign(
        xt=a["xt_added"],
        xt_pos=a["xt_added"].clip(lower=0),
        passes=(a["type"] == "pass").astype(int),
        prog=(mv & (a["end_x"] - a["x"] >= 10)).astype(int),
        carries=(a["type"] == "carry").astype(int),
        npxg=np.where(a["penalty"], 0.0, a["xg"]),
    )
    per = a.groupby(["player_id", "half"])[["xt", "xt_pos", "passes", "prog", "carries", "npxg"]].sum()
    per = per.div(mins.loc[keep].stack().reindex(per.index), axis=0) * 90
    out = {"n_players": int(len(keep)), "min_minutes_each_half": min_half, "metrics": {}}
    labels = {"xt": "xT added / 90", "xt_pos": "positive xT / 90", "prog": "progressive actions / 90",
              "passes": "passes / 90", "carries": "carries / 90", "npxg": "non-penalty xG / 90"}
    wide = per.unstack("half")
    for k, lab in labels.items():
        h0, h1 = wide[(k, 0)].to_numpy(), wide[(k, 1)].to_numpy()
        rho = spearmanr(h0, h1).statistic
        boots = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(h0), len(h0))
            boots.append(spearmanr(h0[i], h1[i]).statistic)
        out["metrics"][k] = {"label": lab, "spearman": float(rho), "ci95": list(np.percentile(boots, [2.5, 97.5])),
                             "spearman_brown_full_season": float(2 * rho / (1 + rho))}
    return out


# ---------------------------------------------------------------------------
# ratings
# ---------------------------------------------------------------------------

def player_ratings(actions, apps, roles):
    mins = apps.groupby(["league_key", "player_id"], observed=True)["minutes"].sum().rename("minutes")
    team = (apps.groupby(["league_key", "player_id", "team"], observed=True)["minutes"].sum()
            .reset_index().sort_values("minutes").groupby(["league_key", "player_id"]).tail(1)
            .set_index(["league_key", "player_id"])["team"])
    pos = (apps.groupby(["league_key", "player_id", "position_group"], observed=True)["minutes"].sum()
           .reset_index().sort_values("minutes").groupby(["league_key", "player_id"]).tail(1)
           .set_index(["league_key", "player_id"])["position_group"])
    name = apps.groupby("player_id")["player"].agg(lambda s: s.value_counts().index[0])
    a = actions
    mv_ok = a["type"].isin(["pass", "carry"]) & a["success"] & ~a["set_piece"]
    box = (a["end_x"] >= 102) & (a["end_y"].between(18, 62))
    in_box = (a["x"] >= 102) & (a["y"].between(18, 62))
    feats = pd.DataFrame({
        "league_key": a["league_key"], "player_id": a["player_id"],
        "xt_pass": np.where(a["type"] == "pass", a["xt_added"], 0.0),
        "xt_carry": np.where(a["type"] == "carry", a["xt_added"], 0.0),
        "npxg": np.where((a["type"] == "shot") & ~a["penalty"], a["xg"], 0.0),
        "goals_np": ((a["type"] == "shot") & ~a["penalty"] & (a["goal"] == 1)).astype(int),
        "xa": a["xa"],
        "shots": (a["type"] == "shot").astype(int),
        "passes": (a["type"] == "pass").astype(int),
        "passes_ok": ((a["type"] == "pass") & a["success"]).astype(int),
        "prog_passes": (mv_ok & (a["type"] == "pass") & (a["end_x"] - a["x"] >= 10)).astype(int),
        "prog_carries": (mv_ok & (a["type"] == "carry") & (a["end_x"] - a["x"] >= 10)).astype(int),
        "box_entries": (mv_ok & box & ~in_box).astype(int),
    })
    tot = feats.groupby(["league_key", "player_id"]).sum()
    df = tot.join(mins, how="right").fillna(0)
    df["team"], df["position"], df["player"] = team, pos, df.index.get_level_values(1).map(name)
    df["group"] = df["position"].map(lambda p: COARSE_GROUP.get(p, "UNK"))
    per90 = ["xt_pass", "xt_carry", "npxg", "goals_np", "xa", "shots", "passes", "prog_passes", "prog_carries",
             "box_entries"]
    for c in per90:
        df[f"{c}_p90"] = df[c] / df["minutes"].clip(lower=1) * 90
    df["xt_p90"] = df["xt_pass_p90"] + df["xt_carry_p90"]
    df["pass_completion"] = df["passes_ok"] / df["passes"].replace(0, np.nan)
    if roles is not None:
        d = roles.groupby(["league_key", "player_id"])[["pressures", "interceptions", "ball_recoveries", "duels"]].sum()
        d = d.rename(columns=lambda c: f"{c}_p90")
        df = df.join(d)
        for c in d.columns:
            df[c] = df[c] / df["minutes"].clip(lower=1) * 90
    df["eligible"] = df["minutes"] >= MIN_MINUTES
    pct_cols = ["xt_p90", "xt_pass_p90", "xt_carry_p90", "npxg_p90", "xa_p90", "prog_passes_p90",
                "prog_carries_p90", "box_entries_p90", "pass_completion", "pressures_p90", "interceptions_p90",
                "ball_recoveries_p90"]
    elig = df[df["eligible"]]
    for c in pct_cols:
        if c in df:
            df[f"{c}_pct"] = np.nan
            df.loc[elig.index, f"{c}_pct"] = elig.groupby("group")[c].rank(pct=True) * 100
    df = df.reset_index()
    df["league"] = df["league_key"].map(LEAGUE_NAMES)
    return df.sort_values("xt_p90", ascending=False)


def team_tables(actions, grid, matches):
    a = actions[actions["xt_added"] != 0]
    by_team = a.groupby(["league_key", "team"], observed=True)
    zones = (a.assign(zone=cell(a["x"], a["y"])).groupby(["league_key", "team", "zone"], observed=True)["xt_added"]
             .sum().reset_index())
    n_matches = matches.groupby(["league_key", "team"]).size().rename("matches")
    created = by_team["xt_added"].sum().rename("xt_created")
    # threat conceded = the opponents' xT added in the same matches
    opp = matches[["match_id", "league_key", "team", "opponent"]]
    per_match = a.groupby(["match_id", "team"], observed=True)["xt_added"].sum().rename("xt").reset_index()
    conceded = (opp.merge(per_match, left_on=["match_id", "opponent"], right_on=["match_id", "team"],
                          suffixes=("", "_o")).groupby(["league_key", "team"])["xt"].sum().rename("xt_conceded"))
    prof = pd.concat([n_matches, created, conceded], axis=1).reset_index()
    prof["xt_created_pm"] = prof["xt_created"] / prof["matches"]
    prof["xt_conceded_pm"] = prof["xt_conceded"] / prof["matches"]
    zones = zones.merge(n_matches.reset_index(), on=["league_key", "team"])
    zones["xt_pm"] = zones["xt_added"] / zones["matches"]
    return prof, zones[["league_key", "team", "zone", "xt_pm"]]


def _load(table, keys):
    frames = []
    for k in keys:
        path = dataset_dirs(k)[0] / table
        df = pd.read_parquet(path) if table.endswith(".parquet") else pd.read_csv(path, low_memory=False)
        frames.append(df.assign(league_key=k))
    return pd.concat(frames, ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    keys = [k for k in BIG_LEAGUES_2015_16 if k in built(table="actions.parquet")]
    print(f"Leagues: {keys}")
    actions = _load("actions.parquet", keys)
    for c in ("team", "player", "type", "play_pattern"):
        actions[c] = actions[c].astype("category")
    by_league = {k: actions[actions["league_key"] == k] for k in keys}

    pooled = fit_xt(actions)
    per_league = {k: fit_xt(a) for k, a in by_league.items()}
    actions["xt_added"] = value_actions(actions, pooled["xt"])
    print(f"Pooled grid converged in {pooled['iterations']} iterations; max xT {pooled['xt'].max():.3f}")

    corr = {f"{a}|{b}": float(np.corrcoef(per_league[a]["xt"], per_league[b]["xt"])[0, 1])
            for i, a in enumerate(keys) for b in keys[i + 1:]}
    lolo = leave_one_league_out(by_league, rng)

    apps = _load("appearances.csv", keys)
    roles = _load("player_multi_match.csv", keys)
    reliability = split_half_reliability(actions, apps, rng)
    print("  split-half reliability: " + ", ".join(f"{m['label']} {m['spearman']:.2f}"
                                                   for m in reliability["metrics"].values()))
    ratings = player_ratings(actions, apps, roles)

    tm = _load("team_match_stats.csv", keys)[["match_id", "league_key", "team", "opponent"]]
    profiles, zones = team_tables(actions, pooled["xt"], tm)
    prof_extra = _load("team_match_stats.csv", keys).groupby(["league_key", "team"]).mean(numeric_only=True)
    profiles = profiles.merge(prof_extra.drop(columns=["match_id"], errors="ignore").reset_index(),
                              on=["league_key", "team"], how="left")
    profiles["league"] = profiles["league_key"].map(LEAGUE_NAMES)

    top = actions[actions["xt_added"] > 0].sort_values("xt_added", ascending=False)
    top = top.groupby(["league_key", "player_id"], observed=True).head(60)[
        ["league_key", "player_id", "match_id", "type", "x", "y", "end_x", "end_y", "xt_added", "elapsed"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grids = {"nx": NX, "ny": NY, "pooled": _grid_json(pooled),
             "leagues": {k: _grid_json(g) for k, g in per_league.items()}}
    with open(OUT_DIR / "xt_grids.json", "w", encoding="utf-8") as f:
        json.dump(grids, f)
    validation = {"leave_one_league_out": lolo, "grid_correlation_between_leagues": corr,
                  "split_half_reliability": reliability, "n_actions": int(len(actions)),
                  "n_valued_moves": int((actions["xt_added"] != 0).sum()), "leagues": keys,
                  "bootstrap": f"{N_BOOT} resamples (matches for AUC, players for reliability), seed {SEED}"}
    with open(OUT_DIR / "validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)
    ratings.to_csv(OUT_DIR / "player_ratings.csv", index=False)
    profiles.to_csv(OUT_DIR / "team_profiles.csv", index=False)
    zones.to_parquet(OUT_DIR / "team_zones.parquet", index=False)
    top.to_parquet(OUT_DIR / "top_actions.parquet", index=False)
    print(f"Saved {len(ratings)} player ratings ({int(ratings['eligible'].sum())} with >= {MIN_MINUTES} min), "
          f"{len(profiles)} team profiles -> {OUT_DIR.relative_to(PROJECT_ROOT)}")


def _grid_json(g):
    return {k: (np.round(v, 6).tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items()
            if k in ("xt", "s", "g", "n_move", "n_shot", "iterations")}


if __name__ == "__main__":
    main()
