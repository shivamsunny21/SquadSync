"""
Season replays: how the 2015/16 tables could have ended given every match's chances (added 2026-12-15).

    python -m src.models.value.season_sim        # after src.models.value.expected_points

Every match is replayed N_SIM times. In each replay a team's goals are drawn from the exact distribution of
its shots (each shot scores with probability = its StatsBomb xG, independently: the expected-points model),
so goals, results, points and goal difference stay consistent. Each replayed season is ranked by points,
then goal difference, then goals scored. That is the Premier League and Ligue 1 rule; La Liga and Serie A
use head-to-head first, so their simulated positions are a simplification. Own goals are not shots and are
ignored, as in xPts. Only matches with event data are replayed (Ligue 1: 377 of 380).

This describes the chances the teams actually created and conceded: it is not a forecast and it does not
model squad strength, injuries or tactics. The check below asserts that the mean simulated points equal each
team's xPts (same model, so they must agree up to simulation noise).

Outputs: artifacts/cross_league/value/season_sim.parquet (league_key, team, position, prob)
         artifacts/cross_league/value/season_sim_teams.csv (per team: actual, xPts, simulated mean and
         5-95 % interval of points, P(title), P(top 4), P(bottom 3), share of replays with at least the
         actual points)
         artifacts/cross_league/value/season_sim.json
"""

import json

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, SEED
from src.models.value.expected_points import goal_distribution

MATCHES = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"
OUT = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
N_SIM = 10000


def draw_goals(xgs, rng, n):
    d = goal_distribution(xgs)
    return rng.choice(len(d), size=n, p=d / d.sum()).astype(np.int16)


def rank(points, gd, gf):
    """Positions (1 = top) per replay; arrays are teams x replays. Sort key: points, then GD, then GF."""
    key = points.astype(np.int64) * 10**8 + (gd.astype(np.int64) + 5000) * 10**4 + gf.astype(np.int64)
    order = np.argsort(-key, axis=0, kind="stable")
    pos = np.empty_like(order)
    np.put_along_axis(pos, order, np.arange(1, key.shape[0] + 1)[:, None].repeat(key.shape[1], 1), axis=0)
    return pos


def simulate_league(meta, shots, rng, n=N_SIM):
    teams = sorted(set(meta["home_team"]) | set(meta["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    pts = np.zeros((len(teams), n), np.int32)
    gf = np.zeros_like(pts)
    ga = np.zeros_like(pts)
    by = {k: g["xg"].to_numpy() for k, g in shots.groupby(["match_id", "team"])}
    for m in meta.itertuples():
        h = draw_goals(by.get((m.match_id, m.home_team), []), rng, n)
        a = draw_goals(by.get((m.match_id, m.away_team), []), rng, n)
        i, j = idx[m.home_team], idx[m.away_team]
        gf[i] += h
        ga[i] += a
        gf[j] += a
        ga[j] += h
        pts[i] += np.where(h > a, 3, np.where(h == a, 1, 0))
        pts[j] += np.where(a > h, 3, np.where(a == h, 1, 0))
    return teams, pts, gf, ga, rank(pts, gf - ga, gf)


def main():
    rng = np.random.default_rng(SEED)
    meta = pd.read_parquet(MATCHES / "meta.parquet")
    shots = pd.read_parquet(MATCHES / "shots.parquet", columns=["match_id", "team", "xg"])
    ep = pd.read_parquet(OUT / "expected_points.parquet")
    pos_rows, team_rows, summary = [], [], {}
    for lk, lm in meta.groupby("league_key"):
        teams, pts, gf, ga, pos = simulate_league(lm, shots[shots["match_id"].isin(lm["match_id"])], rng)
        e = ep[ep["league_key"] == lk].groupby("team").agg(points=("points", "sum"), xpts=("xpts", "sum"),
                                                          gf=("gf", "sum"), ga=("ga", "sum"))
        e["gd"] = e["gf"] - e["ga"]
        actual = e.sort_values(["points", "gd", "gf"], ascending=False)
        actual_pos = {t: k + 1 for k, t in enumerate(actual.index)}
        nt = len(teams)
        for i, t in enumerate(teams):
            assert abs(pts[i].mean() - e.loc[t, "xpts"]) < 0.6, (lk, t, pts[i].mean(), e.loc[t, "xpts"])
            counts = np.bincount(pos[i], minlength=nt + 1)[1:] / pos.shape[1]
            pos_rows += [(lk, t, k + 1, float(c)) for k, c in enumerate(counts)]
            team_rows.append({
                "league_key": lk, "team": t, "actual_points": int(e.loc[t, "points"]), "actual_pos": actual_pos[t],
                "xpts": float(e.loc[t, "xpts"]), "sim_mean": float(pts[i].mean()),
                "sim_p05": float(np.percentile(pts[i], 5)), "sim_p95": float(np.percentile(pts[i], 95)),
                "mean_pos": float(pos[i].mean()), "p_title": float((pos[i] == 1).mean()),
                "p_top4": float((pos[i] <= 4).mean()), "p_bottom3": float((pos[i] > nt - 3).mean()),
                "p_at_least_actual": float((pts[i] >= e.loc[t, "points"]).mean())})
        champ = actual.index[0]
        tr = pd.DataFrame([r for r in team_rows if r["league_key"] == lk]).set_index("team")
        summary[lk] = {"champion": champ, "champion_p_title": float(tr.loc[champ, "p_title"]),
                       "most_likely_champion": tr["p_title"].idxmax(), "its_p_title": float(tr["p_title"].max()),
                       "champion_p_at_least_actual": float(tr.loc[champ, "p_at_least_actual"])}
        print(f"  {lk}: champion {champ} won {tr.loc[champ, 'p_title'] * 100:.1f} % of replays; most titles: "
              f"{tr['p_title'].idxmax()} {tr['p_title'].max() * 100:.1f} %")
    pd.DataFrame(pos_rows, columns=["league_key", "team", "position", "prob"]).to_parquet(
        OUT / "season_sim.parquet", index=False)
    tt = pd.DataFrame(team_rows)
    tt.round(4).to_csv(OUT / "season_sim_teams.csv", index=False)
    res = {"n_sim": N_SIM, "seed": SEED, "tie_break": "points, goal difference, goals scored",
           "check": "mean simulated points within 0.6 of xPts for every team (asserted)",
           "max_abs_mean_minus_xpts": float((tt["sim_mean"] - tt["xpts"]).abs().max()),
           "leagues": summary}
    with open(OUT / "season_sim.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  max |simulated mean - xPts| = {res['max_abs_mean_minus_xpts']:.3f}")
    print(f"Saved {N_SIM:,} replays per league -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
