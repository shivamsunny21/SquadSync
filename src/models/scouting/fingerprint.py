"""
Player style fingerprints, a re-identification test, and team style maps across the four 2015/16
leagues (added 2026-12-14).

    python -m src.models.scouting.fingerprint          # after src.features.actions and src.models.value.xt

A fingerprint is a vector of event-derived style features (where a player has the ball, how he
passes and carries, what he does without the ball, how much threat he adds). It is only useful for
"find players like X" if it describes the player rather than the matches he happened to play, so
it is tested before it is used:

  Re-identification. Build each player's fingerprint from his matches before 1 January 2016 and
  again from his matches after it (>= 600 minutes in each half). For every autumn fingerprint, rank
  all spring fingerprints of all leagues by cosine similarity. If fingerprints are stable and
  distinctive, the same player should come out on top. Reported: top-1 and top-5 accuracy and mean
  reciprocal rank, with 95 % CIs (bootstrap over players), against the chance rate, for volume-only,
  spatial-only and full feature sets, and once more among players of the same position group only.
  Players who moved between two of these leagues during the season give a small cross-league check.

Event data has no off-ball movement: positional features describe where a player had the ball or
made a defensive action, not where he stood.

Outputs: artifacts/cross_league/scouting/
    profiles.parquet  full-season fingerprints (>= 900 minutes) with raw and standardised features
    reid.json         re-identification results
    player_matches.parquet  per player and match: minutes, xT added, npxG, xA (for form charts)
    team_style.csv    team style table with a 2-D PCA map and nearest teams
"""

import json

import numpy as np
import pandas as pd

from src.config import BIG_LEAGUES_2015_16, PROJECT_ROOT, RAW_DIR, SEED, DATASETS, dataset_dirs
from src.data.event_tables import COARSE_GROUP
from src.data.multi_league import LEAGUE_NAMES

OUT_DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "scouting"
VALUE_DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
SPLIT_DATE = "2016-01-01"
MIN_HALF, MIN_SEASON = 600, 900
N_BOOT = 500
ZX, ZY = 6, 4

ROLE_COUNTS = ["receptions", "progressive_receptions", "box_receptions", "final_third_receptions", "pressures",
               "def_actions", "recoveries", "interceptions", "tackles", "clearances", "blocks",
               "successful_dribbles", "key_passes", "through_balls", "touches"]
VOLUME = ["passes_p90", "carries_p90", "shots_p90", "receptions_p90", "pressures_p90", "def_actions_p90",
          "interceptions_p90", "recoveries_p90", "tackles_p90", "clearances_p90"]
SPATIAL = [f"zone_{i}" for i in range(ZX * ZY)] + ["touch_x", "touch_y", "def_x"]
STYLE = ["pass_length", "forward_share", "long_share", "prog_pass_share", "pass_completion", "carry_length",
         "prog_carry_share", "dribbles_p90", "key_passes_p90", "through_balls_p90", "box_receptions_p90",
         "prog_receptions_p90", "xt_p90", "npxg_p90", "xa_p90"]
FEATURE_SETS = {"volume": VOLUME, "spatial": SPATIAL, "full": VOLUME + SPATIAL + STYLE}

FEATURE_LABELS = {
    "passes_p90": "Passes / 90", "carries_p90": "Carries / 90", "shots_p90": "Shots / 90",
    "receptions_p90": "Receptions / 90", "pressures_p90": "Pressures / 90", "def_actions_p90": "Defensive actions / 90",
    "interceptions_p90": "Interceptions / 90", "recoveries_p90": "Recoveries / 90", "tackles_p90": "Tackles / 90",
    "clearances_p90": "Clearances / 90", "touch_x": "Average touch height", "touch_y": "Average touch side",
    "def_x": "Defensive action height", "pass_length": "Pass length", "forward_share": "Forward pass share",
    "long_share": "Long pass share", "prog_pass_share": "Progressive pass share", "pass_completion": "Pass completion",
    "carry_length": "Carry length", "prog_carry_share": "Progressive carry share", "dribbles_p90": "Dribbles / 90",
    "key_passes_p90": "Key passes / 90", "through_balls_p90": "Through balls / 90",
    "box_receptions_p90": "Box receptions / 90", "prog_receptions_p90": "Progressive receptions / 90",
    "xt_p90": "xT added / 90", "npxg_p90": "Non-penalty xG / 90", "xa_p90": "xA / 90",
}


# ---------------------------------------------------------------------------
# per player-match counts
# ---------------------------------------------------------------------------

def player_match_counts(key):
    proc = dataset_dirs(key)[0]
    a = pd.read_parquet(proc / "actions.parquet")
    from src.models.value.xt import load_grid, value_actions
    a["xt_added"] = value_actions(a, load_grid())
    a = a[a["player_id"].notna()]
    zone = (np.clip((a["x"] / 120 * ZX).astype(int), 0, ZX - 1) + ZX * np.clip((a["y"] / 80 * ZY).astype(int), 0, ZY - 1))
    is_pass, is_carry = a["type"] == "pass", a["type"] == "carry"
    dx = a["end_x"] - a["x"]
    length = np.hypot(dx, a["end_y"] - a["y"])
    ok = a["success"] & ~a["set_piece"]
    f = pd.DataFrame({
        "match_id": a["match_id"], "player_id": a["player_id"].astype(int),
        "passes": is_pass.astype(int), "carries": is_carry.astype(int), "shots": (a["type"] == "shot").astype(int),
        "passes_ok": (is_pass & a["success"]).astype(int),
        "pass_len_sum": np.where(is_pass, length, 0.0), "fwd": (is_pass & (dx > 5)).astype(int),
        "long": (is_pass & (length > 30)).astype(int), "prog_pass": (is_pass & ok & (dx >= 10)).astype(int),
        "carry_len_sum": np.where(is_carry, length, 0.0), "prog_carry": (is_carry & (dx >= 10)).astype(int),
        "xt": a["xt_added"], "npxg": np.where(a["penalty"], 0.0, a["xg"]), "xa": a["xa"],
        "actions": 1,
    })
    zones = pd.get_dummies(zone, prefix="zone").astype(int)
    zones = zones.reindex(columns=[f"zone_{i}" for i in range(ZX * ZY)], fill_value=0)
    f = pd.concat([f, zones], axis=1).groupby(["match_id", "player_id"]).sum()
    roles = pd.read_csv(proc / "player_match_roles.csv").set_index(["match_id", "player_id"])
    roles = roles[ROLE_COUNTS + ["touch_x_sum", "touch_y_sum", "def_x_sum"]]
    apps = pd.read_csv(proc / "appearances.csv")
    mins = apps.groupby(["match_id", "player_id"])["minutes"].sum()
    dates = pd.read_csv(proc / "matches.csv", usecols=["match_id", "match_date"]).set_index("match_id")["match_date"]
    out = f.join(roles, how="outer").fillna(0).join(mins, how="inner")
    out = out.reset_index()
    out["match_date"] = out["match_id"].map(dates)
    out["league_key"] = key
    return out, apps


def fingerprints(counts):
    """counts: rows of player-match counts already filtered to the matches to aggregate."""
    g = counts.drop(columns=["match_id", "match_date"]).groupby(["league_key", "player_id"]).sum()
    m = g["minutes"].clip(lower=1)
    p = pd.DataFrame(index=g.index)
    p["minutes"] = g["minutes"]
    for c, src in [("passes_p90", "passes"), ("carries_p90", "carries"), ("shots_p90", "shots"),
                   ("receptions_p90", "receptions"), ("pressures_p90", "pressures"),
                   ("def_actions_p90", "def_actions"), ("interceptions_p90", "interceptions"),
                   ("recoveries_p90", "recoveries"), ("tackles_p90", "tackles"), ("clearances_p90", "clearances"),
                   ("dribbles_p90", "successful_dribbles"), ("key_passes_p90", "key_passes"),
                   ("through_balls_p90", "through_balls"), ("box_receptions_p90", "box_receptions"),
                   ("prog_receptions_p90", "progressive_receptions"), ("xt_p90", "xt"), ("npxg_p90", "npxg"),
                   ("xa_p90", "xa")]:
        p[c] = g[src] / m * 90
    zsum = g[[f"zone_{i}" for i in range(ZX * ZY)]].sum(axis=1).replace(0, np.nan)
    for i in range(ZX * ZY):
        p[f"zone_{i}"] = g[f"zone_{i}"] / zsum
    p["touch_x"] = g["touch_x_sum"] / g["touches"].replace(0, np.nan)
    p["touch_y"] = g["touch_y_sum"] / g["touches"].replace(0, np.nan)
    p["def_x"] = g["def_x_sum"] / g["def_actions"].replace(0, np.nan)
    passes = g["passes"].replace(0, np.nan)
    p["pass_length"] = g["pass_len_sum"] / passes
    p["forward_share"] = g["fwd"] / passes
    p["long_share"] = g["long"] / passes
    p["prog_pass_share"] = g["prog_pass"] / passes
    p["pass_completion"] = g["passes_ok"] / passes
    carries = g["carries"].replace(0, np.nan)
    p["carry_length"] = g["carry_len_sum"] / carries
    p["prog_carry_share"] = g["prog_carry"] / carries
    return p


def standardise(frames, cols, ref):
    mu, sd = ref[cols].mean(), ref[cols].std().replace(0, 1)
    return [((f[cols] - mu) / sd).fillna(0.0) for f in frames], mu, sd


def weighted(z, sets):
    """Each feature group gets equal total weight, whatever its number of features."""
    parts = [z[cols] / np.sqrt(len(cols)) for cols in sets]
    return pd.concat(parts, axis=1)


def _unit(x):
    x = np.asarray(x, float)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def reid_ranks(query, cand, query_ids, cand_ids, query_groups=None, cand_groups=None):
    """1-based rank of each query's own id among the candidates (cosine similarity)."""
    sim = _unit(query) @ _unit(cand).T
    if query_groups is not None:
        sim = np.where(np.asarray(query_groups)[:, None] == np.asarray(cand_groups)[None, :], sim, -np.inf)
    pos = {pid: j for j, pid in enumerate(cand_ids)}
    own = np.array([sim[i, pos[q]] for i, q in enumerate(query_ids)])
    return 1 + (sim > own[:, None]).sum(axis=1)


def _summary(ranks, n_cand, rng):
    ranks = np.asarray(ranks)
    stats = lambda r: (float(np.mean(r == 1)), float(np.mean(r <= 5)), float(np.mean(1.0 / r)))  # noqa: E731
    point = stats(ranks)
    boots = np.array([stats(ranks[rng.integers(0, len(ranks), len(ranks))]) for _ in range(N_BOOT)])
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"n_players": int(len(ranks)), "n_candidates": int(n_cand),
            "top1": point[0], "top1_ci95": list(ci[:, 0]), "top5": point[1], "top5_ci95": list(ci[:, 1]),
            "mrr": point[2], "mrr_ci95": list(ci[:, 2]), "median_rank": float(np.median(ranks)),
            "chance_top1": 1.0 / n_cand, "chance_top5": min(5.0 / n_cand, 1.0)}


def player_names(keys):
    """Display name (nickname when StatsBomb gives one) and country, from the cached lineups."""
    rows = {}
    for key in keys:
        comp, season = DATASETS[key]["competition"]
        with open(RAW_DIR / "matches" / f"{comp}_{season}.json", "r", encoding="utf-8") as f:
            for m in json.load(f):
                with open(RAW_DIR / "lineups" / f"{m['match_id']}.json", "r", encoding="utf-8") as g:
                    for team in json.load(g):
                        for p in team["lineup"]:
                            rows.setdefault(p["player_id"], (p.get("player_nickname") or p["player_name"],
                                                             (p.get("country") or {}).get("name")))
    return pd.DataFrame([(k, *v) for k, v in rows.items()], columns=["player_id", "display_name", "country"])


def main():
    rng = np.random.default_rng(SEED)
    keys = [k for k in BIG_LEAGUES_2015_16 if (dataset_dirs(k)[0] / "actions.parquet").exists()]
    parts, apps_all = [], []
    for k in keys:
        c, apps = player_match_counts(k)
        parts.append(c)
        apps_all.append(apps.assign(league_key=k))
        print(f"  {k}: {len(c):,} player-matches")
    counts = pd.concat(parts, ignore_index=True)
    apps = pd.concat(apps_all, ignore_index=True)
    pos = (apps.groupby(["league_key", "player_id", "position_group"])["minutes"].sum().reset_index()
           .sort_values("minutes").groupby(["league_key", "player_id"]).tail(1)
           .set_index(["league_key", "player_id"])["position_group"])

    # ----------------------------------------------------------- re-identification (autumn -> spring)
    h1 = fingerprints(counts[counts["match_date"] < SPLIT_DATE])
    h2 = fingerprints(counts[counts["match_date"] >= SPLIT_DATE])
    h1 = h1[h1["minutes"] >= MIN_HALF]
    h2 = h2[h2["minutes"] >= MIN_HALF]
    h1i = h1.droplevel(0)
    h2i = h2.droplevel(0)
    h1i = h1i[~h1i.index.duplicated()]
    h2i = h2i[~h2i.index.duplicated()]
    both = h1i.index.intersection(h2i.index)
    groups = pos.droplevel(0)
    groups = groups[~groups.index.duplicated()].map(lambda p: COARSE_GROUP.get(p, "UNK"))
    reid = {"split_date": SPLIT_DATE, "min_minutes_each_half": MIN_HALF, "feature_sets": {}}
    for name, cols in FEATURE_SETS.items():
        sets = [VOLUME, SPATIAL, STYLE] if name == "full" else [cols]
        (zq, zc), _, _ = standardise([h1i.loc[both], h2i], cols, pd.concat([h1i.loc[both], h2i]))
        q, c = weighted(zq, sets), weighted(zc, sets)
        ranks = reid_ranks(q.to_numpy(), c.to_numpy(), list(both), list(h2i.index))
        res = {"all_candidates": _summary(ranks, len(h2i), rng)}
        g_q, g_c = groups.reindex(both).to_numpy(), groups.reindex(h2i.index).to_numpy()
        ranks_g = reid_ranks(q.to_numpy(), c.to_numpy(), list(both), list(h2i.index), g_q, g_c)
        avg_pool = float(np.mean([np.sum(g_c == g) for g in g_q]))
        res["same_position_group"] = _summary(ranks_g, avg_pool, rng)
        reid["feature_sets"][name] = res
        print(f"  re-ID {name:<8} top-1 {res['all_candidates']['top1']:.3f} top-5 {res['all_candidates']['top5']:.3f} "
              f"(chance {res['all_candidates']['chance_top1']:.4f}); same group top-1 "
              f"{res['same_position_group']['top1']:.3f}")

    # ----------------------------------------------------------- full-season fingerprints
    season = fingerprints(counts)
    season = season[season["minutes"] >= MIN_SEASON].copy()
    cols = FEATURE_SETS["full"]
    (z,), mu, sd = standardise([season], cols, season)
    team = (apps.groupby(["league_key", "player_id", "team"])["minutes"].sum().reset_index()
            .sort_values("minutes").groupby(["league_key", "player_id"]).tail(1)
            .set_index(["league_key", "player_id"])["team"])
    names = player_names(keys).set_index("player_id")
    season["team"] = team.reindex(season.index)
    season["position"] = pos.reindex(season.index)
    season["group"] = season["position"].map(lambda p: COARSE_GROUP.get(p, "UNK"))
    season = season.reset_index()
    season["display_name"] = season["player_id"].map(names["display_name"])
    season["country"] = season["player_id"].map(names["country"])
    season["league"] = season["league_key"].map(LEAGUE_NAMES)
    zcols = weighted(z, [VOLUME, SPATIAL, STYLE]).reset_index(drop=True).add_prefix("z_")
    profiles = pd.concat([season, zcols], axis=1)

    # ----------------------------------------------------------- cross-league movers
    movers = []
    per_league = fingerprints(counts)
    per_league = per_league[per_league["minutes"] >= 300]
    multi = per_league.reset_index().groupby("player_id")["league_key"].nunique()
    first_date = counts.groupby(["player_id", "league_key"])["match_date"].min()
    for pid in multi[multi > 1].index:
        leagues = [lg for lg in first_date.loc[pid].sort_values().index if (lg, pid) in per_league.index]
        src, dst = leagues[0], leagues[-1]
        movers.append((pid, src, dst))
    if movers:
        ref = per_league
        (zall,), _, _ = standardise([ref], cols, ref)
        zall = weighted(zall, [VOLUME, SPATIAL, STYLE])
        ranks = []
        for pid, src, dst in movers:
            cand = zall.loc[dst]
            q = zall.loc[(src, pid)].to_numpy()[None, :]
            ranks.append(int(reid_ranks(q, cand.to_numpy(), [pid], list(cand.index))[0]))
        pool = float(np.mean([len(zall.loc[d]) for _, _, d in movers]))
        reid["cross_league_movers"] = {**_summary(np.array(ranks), pool, rng), "min_minutes_each_league": 300,
                                       "players": [{"player_id": int(p), "from": s, "to": d, "rank": r}
                                                   for (p, s, d), r in zip(movers, ranks)]}
        print(f"  cross-league movers: n={len(ranks)}, median rank {np.median(ranks):.0f} of ~{pool:.0f}")

    # ----------------------------------------------------------- teams
    teams = team_style(keys)
    if movers:
        reid["team_style_hypothesis"] = team_style_test(movers, zall, teams, team, rng)
        h = reid["team_style_hypothesis"]
        print(f"  team-style hypothesis (movers): Spearman {h['spearman']:.2f} {np.round(h['ci95'], 2).tolist()}, "
              f"n={h['n_players']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(OUT_DIR / "profiles.parquet", index=False)
    pm = counts[["league_key", "match_id", "match_date", "player_id", "minutes", "xt", "npxg", "xa"]].copy()
    pm[["xt", "npxg", "xa"]] = pm[["xt", "npxg", "xa"]].astype("float32")
    pm.to_parquet(OUT_DIR / "player_matches.parquet", index=False)
    teams.to_csv(OUT_DIR / "team_style.csv", index=False)
    reid["feature_labels"] = FEATURE_LABELS
    reid["feature_groups"] = {"volume": VOLUME, "spatial": SPATIAL, "style": STYLE}
    reid["bootstrap"] = f"{N_BOOT} resamples over players, seed {SEED}"
    with open(OUT_DIR / "reid.json", "w", encoding="utf-8") as f:
        json.dump(reid, f, indent=2, default=float)
    print(f"Saved {len(profiles)} season fingerprints and {len(teams)} team styles -> {OUT_DIR.relative_to(PROJECT_ROOT)}")


def team_style_test(movers, zall, teams, team_of, rng):
    """Exploratory test of the recruitment page's team-style hypothesis on the players who changed league:
    does a player's fingerprint change more when his new team plays less like his old one?
    Prediction: Spearman(team-style distance, fingerprint change) > 0."""
    from scipy.stats import spearmanr
    feats = list(TEAM_FEATURES)
    t = teams.set_index(["league_key", "team"])
    z = _unit(((t[feats] - t[feats].mean()) / t[feats].std()).to_numpy())
    pos = {k: i for i, k in enumerate(t.index)}
    rows = []
    for pid, src, dst in movers:
        a, b = _unit(zall.loc[[(src, pid)]].to_numpy())[0], _unit(zall.loc[[(dst, pid)]].to_numpy())[0]
        ta, tb = team_of.get((src, pid)), team_of.get((dst, pid))
        if (src, ta) not in pos or (dst, tb) not in pos:
            continue
        rows.append({"player_id": int(pid), "from_team": ta, "to_team": tb,
                     "team_style_distance": float(1 - z[pos[(src, ta)]] @ z[pos[(dst, tb)]]),
                     "fingerprint_change": float(1 - a @ b)})
    x = np.array([r["team_style_distance"] for r in rows])
    y = np.array([r["fingerprint_change"] for r in rows])
    rho = float(spearmanr(x, y)[0])
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            boots.append(spearmanr(x[i], y[i])[0])
    return {"n_players": len(rows), "spearman": rho, "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
            "prediction": "positive (a more different new team -> a bigger change in the player's fingerprint)",
            "players": rows}


TEAM_FEATURES = {
    "pass_share": "Possession (pass share)", "pass_accuracy": "Pass accuracy", "long_pass_share": "Long-pass share",
    "crosses": "Crosses", "through_balls": "Through balls", "final_third_passes": "Final-third passes",
    "wide_final_third_share": "Wide final-third share", "high_press_share": "High-press share",
    "defensive_line_height": "Defensive line height", "ppda": "PPDA (lower = more pressing)",
    "shots": "Shots", "xg": "xG for", "xg_against": "xG against", "counter_shots": "Counter-attack shots",
    "set_piece_xg": "Set-piece xG", "xt_created_pm": "xT created", "xt_conceded_pm": "xT conceded",
}


def team_style(keys):
    from sklearn.decomposition import PCA
    tm = pd.concat([pd.read_csv(dataset_dirs(k)[0] / "team_match_stats.csv").assign(league_key=k) for k in keys])
    prof = tm.groupby(["league_key", "team"]).mean(numeric_only=True)
    xt = pd.read_csv(VALUE_DIR / "team_profiles.csv").set_index(["league_key", "team"])
    prof = prof.join(xt[["xt_created_pm", "xt_conceded_pm"]])
    prof["points_pm"] = tm.groupby(["league_key", "team"])["points"].mean()
    feats = list(TEAM_FEATURES)
    z = (prof[feats] - prof[feats].mean()) / prof[feats].std()
    pca = PCA(n_components=2, random_state=SEED).fit(z)
    xy = pca.transform(z)
    out = prof[feats + ["points_pm"]].copy()
    out["pc1"], out["pc2"] = xy[:, 0], xy[:, 1]
    sim = _unit(z.to_numpy()) @ _unit(z.to_numpy()).T
    np.fill_diagonal(sim, -np.inf)
    idx = list(out.index)
    out["nearest"] = [" · ".join(f"{idx[j][1]} ({LEAGUE_NAMES[idx[j][0]]})" for j in np.argsort(-sim[i])[:3])
                      for i in range(len(idx))]
    out = out.reset_index()
    out["league"] = out["league_key"].map(LEAGUE_NAMES)
    load = pd.DataFrame(pca.components_.T, index=feats, columns=["pc1", "pc2"])
    out.attrs["explained"] = pca.explained_variance_ratio_.tolist()
    with open(OUT_DIR / "team_pca.json", "w", encoding="utf-8") as f:
        json.dump({"explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                   "loadings": load.round(4).to_dict(), "labels": TEAM_FEATURES}, f, indent=2)
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main()
