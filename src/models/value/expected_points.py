"""
Expected points (xPts) for the four 2015/16 leagues, and a test of what predicts the rest of a season
(added 2026-12-15).

    python -m src.models.value.expected_points        # after src.features.match_timeline

Per match, each team's goals are modelled as the sum of independent Bernoulli trials, one per shot with
p = StatsBomb xG (penalties included; own goals are not shots and are ignored). The exact distribution of
that sum (Poisson-binomial, by convolution) gives P(home win), P(draw), P(away win) and so
xPts = 3 P(win) + P(draw). Shots within a possession are not independent (a rebound only exists because the
first shot was saved), so this slightly overstates the chance of several goals; it is the standard
simplification.

Predictive test: each team's matches are split in date order into the first half of its season and the rest.
From the first half we take points, goal difference, xG difference and xPts per match, and ask which one
best predicts points per match in the second half (Pearson r over teams, and the paired difference in r
against points, 95 % CIs from 2,000 bootstrap resamples of teams). The prediction from the analytics
literature is that xG-based measures beat points; this checks it on these data instead of assuming it.

Outputs: artifacts/cross_league/value/expected_points.parquet (per match and team),
         artifacts/cross_league/value/expected_points.json (league tables are rebuilt from the parquet)
"""

import json

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, SEED

MATCHES = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"
OUT = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
N_BOOT = 2000
PREDICTORS = {"points": "points", "goal_diff": "goal difference", "xg_diff": "xG difference", "xpts": "xPts"}


def goal_distribution(xgs):
    """P(k goals) for k = 0..n when shot i scores with probability xgs[i], independently."""
    dist = np.array([1.0])
    for p in np.clip(np.asarray(xgs, float), 0, 1):
        dist = np.append(dist, 0.0) * (1 - p) + np.append(0.0, dist) * p
    return dist


def outcome_probs(home_xg, away_xg):
    h, a = goal_distribution(home_xg), goal_distribution(away_xg)
    joint = np.outer(h, a)
    win = float(np.tril(joint, -1).sum())
    draw = float(np.trace(joint))
    return win, draw, max(0.0, 1.0 - win - draw)


def per_match(meta, shots):
    rows = []
    by = shots.groupby(["match_id", "team"])["xg"].apply(list)
    for m in meta.itertuples(index=False):
        hx, ax = by.get((m.match_id, m.home_team), []), by.get((m.match_id, m.away_team), [])
        pw, pd_, pl = outcome_probs(hx, ax)
        for team, opp, gf, ga, xf, xa, w, l in ((m.home_team, m.away_team, m.home_score, m.away_score, hx, ax, pw, pl),
                                                 (m.away_team, m.home_team, m.away_score, m.home_score, ax, hx, pl, pw)):
            rows.append({"match_id": m.match_id, "league_key": m.league_key, "match_date": m.match_date,
                         "team": team, "opponent": opp, "gf": int(gf), "ga": int(ga),
                         "points": 3 if gf > ga else 1 if gf == ga else 0,
                         "xg_for": float(np.sum(xf)), "xg_against": float(np.sum(xa)),
                         "p_win": w, "p_draw": pd_, "p_loss": l, "xpts": 3 * w + pd_})
    return pd.DataFrame(rows)


def halves(pm):
    pm = pm.sort_values(["team", "match_date", "match_id"]).copy()
    pm["n"] = pm.groupby(["league_key", "team"]).cumcount()
    size = pm.groupby(["league_key", "team"])["n"].transform("max") + 1
    pm["half"] = np.where(pm["n"] < size // 2, 1, 2)
    agg = pm.assign(goal_diff=pm["gf"] - pm["ga"], xg_diff=pm["xg_for"] - pm["xg_against"]).groupby(
        ["league_key", "team", "half"])[["points", "goal_diff", "xg_diff", "xpts"]].mean().unstack("half")
    return agg


def predictive_test(agg, rng):
    y = agg[("points", 2)].to_numpy()
    X = {k: agg[(k, 1)].to_numpy() for k in PREDICTORS}
    r = {k: float(np.corrcoef(v, y)[0, 1]) for k, v in X.items()}
    idx = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    boot = {k: np.array([np.corrcoef(v[i], y[i])[0, 1] for i in idx]) for k, v in X.items()}
    out = {"n_teams": int(len(y)), "target": "points per match in the second half of the team's season",
           "predictors": {}}
    for k in PREDICTORS:
        d = boot[k] - boot["points"]
        out["predictors"][k] = {"label": PREDICTORS[k], "r": r[k], "r_ci95": np.percentile(boot[k], [2.5, 97.5]).tolist(),
                                "minus_points_r": r[k] - r["points"],
                                "minus_points_ci95": np.percentile(d, [2.5, 97.5]).tolist()}
    return out


def main():
    rng = np.random.default_rng(SEED)
    meta = pd.read_parquet(MATCHES / "meta.parquet")
    shots = pd.read_parquet(MATCHES / "shots.parquet")
    pm = per_match(meta, shots)
    assert len(pm) == 2 * len(meta)
    assert np.allclose(pm[["p_win", "p_draw", "p_loss"]].sum(axis=1), 1.0)
    season = pm.groupby(["league_key", "team"]).agg(matches=("points", "size"), points=("points", "sum"),
                                                     xpts=("xpts", "sum"), gf=("gf", "sum"), ga=("ga", "sum"),
                                                     xg_for=("xg_for", "sum"), xg_against=("xg_against", "sum"))
    season["diff"] = season["points"] - season["xpts"]
    r_season = float(np.corrcoef(season["points"], season["xpts"])[0, 1])
    # calibration: predicted outcome probabilities vs what happened (each match once, home side)
    home = pm.merge(meta[["match_id", "home_team"]], on="match_id")
    home = home[home["team"] == home["home_team"]]
    res = np.select([home["gf"] > home["ga"], home["gf"] == home["ga"]], [0, 1], 2)
    probs = home[["p_win", "p_draw", "p_loss"]].to_numpy()
    onehot = np.eye(3)[res]
    cum_p, cum_o = np.cumsum(probs, 1)[:, :2], np.cumsum(onehot, 1)[:, :2]
    rps = float(np.mean(np.sum((cum_p - cum_o) ** 2, 1) / 2))
    base = onehot.mean(0)
    rps_base = float(np.mean(np.sum((np.cumsum(base)[:2] - cum_o) ** 2, 1) / 2))
    out = {"matches": int(len(meta)), "team_matches": int(len(pm)),
           "model": "Poisson-binomial over shot xG (StatsBomb), penalties included, own goals ignored",
           "season_points_vs_xpts_r": r_season,
           "same_match_rps": rps, "same_match_rps_base_rate": rps_base,
           "same_match_note": "xG of the match itself is used, so this is a description of the match, not a forecast",
           "mean_abs_points_minus_xpts": float(season["diff"].abs().mean()),
           "luckiest": season["diff"].nlargest(5).round(2).reset_index()[["league_key", "team", "diff"]].values.tolist(),
           "unluckiest": season["diff"].nsmallest(5).round(2).reset_index()[["league_key", "team", "diff"]].values
           .tolist(),
           "predictive_test": predictive_test(halves(pm), rng),
           "bootstrap": f"{N_BOOT} resamples of teams, seed {SEED}"}
    OUT.mkdir(parents=True, exist_ok=True)
    num = ["xg_for", "xg_against", "p_win", "p_draw", "p_loss", "xpts"]
    pm[num] = pm[num].astype("float32")
    pm.to_parquet(OUT / "expected_points.parquet", index=False)
    with open(OUT / "expected_points.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  season points vs xPts: r = {r_season:.3f}; mean |points − xPts| = {out['mean_abs_points_minus_xpts']:.1f}")
    print(f"  same-match RPS {rps:.4f} vs base rate {rps_base:.4f}")
    print("  luckiest:", out["luckiest"][:3])
    print("  unluckiest:", out["unluckiest"][:3])
    for k, v in out["predictive_test"]["predictors"].items():
        print(f"  first half {v['label']:<16} -> second-half points: r = {v['r']:.3f} "
              f"{np.round(v['r_ci95'], 3).tolist()}, minus points {v['minus_points_r']:+.3f} "
              f"{np.round(v['minus_points_ci95'], 3).tolist()}")
    print(f"Saved expected points for {len(pm):,} team-matches -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
