"""
Title race over time: what the season simulation said before every week (added 2026-12-15).

    python -m src.models.match_outcome.title_race_history --all-leagues    # after dixon_coles --all-leagues
    python -m src.models.match_outcome.title_race_history --league seriea

For every calendar week (Monday) of the current season and of the completed test seasons (2023/24 onwards),
only the matches played BEFORE that Monday are used:
  * Dixon-Coles is refitted on them (the league's half-life and ridge from its params.json, which were chosen on
    2020/21-2022/23, before every season replayed here; same three-year window as the rolling forecast),
  * the table at that moment is taken, and
  * the rest of the double round-robin is simulated N_SIM times (dixon_coles.simulate_season).
So for a finished season this is an honest replay of what the model would have said at the time. The last
point of the current season uses the same fit and 20,000 simulations as the main page, and must reproduce
season_simulation.csv exactly (asserted).

Ablation: the same simulation with every team rated equal (attack = defence = 0, no promoted offsets; the
fitted base rate and home advantage kept), i.e. what the table alone says about the rest of the season.

Validation (finished seasons): Brier score of P(title), P(top 4) and P(relegated directly) at every
snapshot against the final table (points, goal difference, goals; head-to-head not modelled), the model
against the equal-strength ablation, paired difference with a 95 % bootstrap over league-seasons (snapshots
of one season are strongly correlated, so seasons are resampled, not rows). Plus a reliability table and,
per season, the week from which the eventual champion stayed the favourite.

Outputs (local only, git-ignored like everything from football-data.co.uk):
  artifacts/match_outcome[/{league}]/title_race_history.csv
  artifacts/match_outcome/title_race_validation.json      (every league on disk)
"""

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import SEED
from src.models.match_outcome.dixon_coles import (LEAGUES, OUT_DIR, TEST_FROM, WINDOW_DAYS, current_table, fit,
                                                  load_matches, matches_file, out_dir, simulate_season)

N_SIM = 4000
N_SIM_NOW = 20000           # the current snapshot, identical to the main page's simulation
N_BOOT = 2000
EVENTS = {"title": "p_title", "top4": "p_top4", "relegation": "p_relegation"}


def table_at(before, season, teams):
    """League table from the matches already played; every club of the season listed (0 points before kick-off)."""
    cols = ["played", "won", "drawn", "lost", "goals_for", "goals_against", "goal_diff", "points"]
    t = current_table(before, season) if len(before) else pd.DataFrame(columns=["team"] + cols)
    t = t.set_index("team").reindex(teams)
    t[cols] = t[cols].fillna(0).astype(int)
    t.index.name = "team"
    t = t.reset_index()
    return t.sort_values(["points", "goal_diff", "goals_for", "team"], ascending=[False, False, False, True]
                         ).reset_index(drop=True)


def fixtures_left(before, teams, promoted):
    """Ordered (home, away) pairs of the double round-robin not played yet. Dates are unknown."""
    played = set(zip(before["home_team"], before["away_team"]))
    fx = pd.DataFrame([(h, a) for h in teams for a in teams if h != a and (h, a) not in played],
                      columns=["home_team", "away_team"])
    fx["home_promoted"] = fx["home_team"].isin(promoted)
    fx["away_promoted"] = fx["away_team"].isin(promoted)
    return fx


def equal_strength(params):
    return {**params, "att": {}, "dfn": {}, "prom_att": 0.0, "prom_def": 0.0}


def snapshot(m, season, cutoff, promoted, hl, ridge, relegated, playoff, n_sims):
    """Fit on matches before `cutoff`, simulate the rest of `season`. Returns one row per club."""
    s = m[m["season"] == season]
    teams = sorted(set(s["home_team"]) | set(s["away_team"]))
    before = s[s["date"] < cutoff]
    train = m[(m["date"] < cutoff) & (m["date"] >= cutoff - pd.Timedelta(days=WINDOW_DAYS))]
    params = fit(train, sorted(set(train["home_team"]) | set(train["away_team"])), cutoff, np.log(2) / hl, ridge)
    tab = table_at(before, season, teams)
    fx = fixtures_left(before, teams, promoted)
    kw = dict(n_sims=n_sims, seed=SEED, relegated=relegated, playoff=playoff)
    sim, _ = simulate_season(params, tab, fx, teams, **kw)
    eq, _ = simulate_season(equal_strength(params), tab, fx, teams, **kw)
    out = tab[["team", "played", "points", "goal_diff"]].assign(position_now=np.arange(1, len(tab) + 1))
    out = out.merge(sim[["team", "expected_points", "p_title", "p_top4", "p_relegation", "p_playoff"]], on="team")
    out = out.merge(eq[["team", "p_title", "p_top4", "p_relegation"]].rename(columns=lambda c: "eq_" + c
                    if c != "team" else c), on="team")
    return out.assign(snapshot=cutoff, matches_played=len(before), fixtures_left=len(fx),
                      converged=params["converged"])


def season_history(league, season, m, promoted, hl, ridge, current):
    name, relegated, playoff = LEAGUES[league]
    s = m[m["season"] == season]
    weeks = sorted(s["week"].unique())
    jobs = [(pd.Timestamp(w), N_SIM) for w in weeks]
    if current:                                   # "now": the same moment and fit as the main page
        jobs.append((m["date"].max() + pd.Timedelta(days=1), N_SIM_NOW))
    rows = [snapshot(m, season, c, promoted, hl, ridge, relegated, playoff, n) for c, n in jobs]
    h = pd.concat(rows, ignore_index=True).assign(league=league, season=season, current=current)
    if not current:                               # final table of the finished season
        final = table_at(s, season, sorted(set(s["home_team"]) | set(s["away_team"])))
        h["final_pos"] = h["team"].map(dict(zip(final["team"], range(1, len(final) + 1))))
    else:
        h["final_pos"] = np.nan
    return h


def build(league):
    m, promoted_by_season = load_matches(matches_file(league))
    params = json.loads((out_dir(league) / "params.json").read_text(encoding="utf-8"))
    hl, ridge = params["half_life_days"], params["ridge"]
    seasons = sorted(m["season"].unique())
    current = seasons[-1]
    todo = [s for s in seasons if s >= TEST_FROM]
    _, relegated, playoff = LEAGUES[league]
    for s in todo:                                 # the replayed seasons all use today's format
        n = len(set(m.loc[m["season"] == s, "home_team"]))
        assert n in (18, 20) and (n == 18) == (playoff == 1), f"{league} {s}: {n} clubs"
    hist = Parallel(n_jobs=-1)(delayed(season_history)(league, s, m, promoted_by_season[s], hl, ridge, s == current)
                               for s in todo)
    h = pd.concat(hist, ignore_index=True)
    now = h[h["current"] & (h["snapshot"] == h.loc[h["current"], "snapshot"].max())].set_index("team")
    main = pd.read_csv(out_dir(league) / "season_simulation.csv").set_index("team")
    for c in ("p_title", "p_top4", "p_relegation"):        # same fit, seed and runs as the main page
        assert np.allclose(now[c], main.loc[now.index, c]), (league, c)
    assert h["converged"].all(), f"{league}: a refit did not converge"
    h.to_csv(out_dir(league) / "title_race_history.csv", index=False)
    print(f"  {LEAGUES[league][0]}: {h.groupby('season')['snapshot'].nunique().to_dict()} snapshots; "
          "current point matches the main simulation")
    return h


# ---------------------------------------------------------------------------
# Validation on the finished seasons
# ---------------------------------------------------------------------------

def outcomes(h):
    n = h.groupby(["league", "season", "snapshot"])["team"].transform("size")      # clubs in the league
    rel = h["league"].map({k: v[1] for k, v in LEAGUES.items()})
    return {"title": (h["final_pos"] == 1).astype(float), "top4": (h["final_pos"] <= 4).astype(float),
            "relegation": (h["final_pos"] > n - rel).astype(float)}


def brier_by_season(h):
    """Mean Brier score per league-season and event, for the model and the equal-strength ablation."""
    y = outcomes(h)
    rows = []
    for ev, col in EVENTS.items():
        d = h.assign(y=y[ev], bm=(h[col] - y[ev]) ** 2, be=(h["eq_" + col] - y[ev]) ** 2)
        g = d.groupby(["league", "season"]).agg(model=("bm", "mean"), equal=("be", "mean")).reset_index()
        rows.append(g.assign(event=ev))
    return pd.concat(rows, ignore_index=True)


def reliability(h, col, ev, bins=(0, .02, .1, .3, .5, .7, .9, .98, 1.0001)):
    y = outcomes(h)[ev]
    b = pd.cut(h[col], bins, right=False)
    t = pd.DataFrame({"p": h[col], "y": y, "b": b}).groupby("b", observed=True).agg(
        mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    t["bin"] = t["b"].astype(str)
    return t.drop(columns="b").to_dict("records")


def champion_story(h):
    out = []
    for (lg, s), g in h.groupby(["league", "season"]):
        champ = g.loc[g["final_pos"] == 1, "team"].iloc[0]
        snaps = sorted(g["snapshot"].unique())
        fav = g.loc[g.groupby("snapshot")["p_title"].idxmax()].set_index("snapshot")["team"]
        first = next((i for i in range(len(snaps)) if all(fav[x] == champ for x in snaps[i:])), None)
        c = g[g["team"] == champ].set_index("snapshot")["p_title"]
        out.append({"league": lg, "season": s, "champion": champ, "snapshots": len(snaps),
                    "preseason_p_title": float(c[snaps[0]]), "preseason_favourite": fav[snaps[0]],
                    "favourite_from_snapshot": None if first is None else first + 1,
                    "favourite_from_date": None if first is None else str(pd.Timestamp(snaps[first]).date()),
                    "favourite_from_matches_played": None if first is None else
                    int(g.loc[g["snapshot"] == snaps[first], "matches_played"].iloc[0]),
                    "lowest_p_title": float(c.min()),
                    "lowest_on": str(pd.Timestamp(c.idxmin()).date())})
    return out


def validate(h):
    done = h[~h["current"]].copy()
    if done.empty:
        return None
    bs = brier_by_season(done)
    rng = np.random.default_rng(SEED)
    keys = bs[["league", "season"]].drop_duplicates().reset_index(drop=True)
    res = {"league_seasons": len(keys), "snapshots": int(done.groupby(["league", "season"])["snapshot"].nunique().sum()),
           "n_boot": N_BOOT, "events": {}}
    for ev in EVENTS:
        e = bs[bs["event"] == ev].merge(keys, on=["league", "season"]).reset_index(drop=True)
        diff = (e["model"] - e["equal"]).to_numpy()           # negative = the ratings help
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
        res["events"][ev] = {
            "brier_model": float(e["model"].mean()), "brier_equal_strength": float(e["equal"].mean()),
            "diff_model_minus_equal": float(diff.mean()),
            "diff_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "seasons_model_better": int((diff < 0).sum()),
            "by_league": {lg: {"model": float(g["model"].mean()), "equal": float(g["equal"].mean())}
                          for lg, g in e.groupby("league")},
            "reliability": reliability(done, EVENTS[ev], ev)}
    res["champions"] = champion_story(done)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--league", default="epl", choices=list(LEAGUES))
    ap.add_argument("--all-leagues", action="store_true")
    a = ap.parse_args()
    built = [k for k in LEAGUES if (out_dir(k) / "params.json").exists() and matches_file(k).exists()]
    for lg in (built if a.all_leagues else [a.league]):
        build(lg)
    hs = [pd.read_csv(out_dir(k) / "title_race_history.csv", parse_dates=["snapshot"])
          for k in LEAGUES if (out_dir(k) / "title_race_history.csv").exists()]
    res = validate(pd.concat(hs, ignore_index=True))
    if res is None:
        return
    res["leagues"] = sorted({c["league"] for c in res["champions"]})
    res["note"] = ("Replays use only matches before each snapshot; final positions by points, goal difference, "
                   "goals (head-to-head not modelled); bootstrap over league-seasons.")
    with open(OUT_DIR / "title_race_validation.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for ev, r in res["events"].items():
        lo, hi = r["diff_ci95"]
        print(f"  {ev:10s} Brier model {r['brier_model']:.4f} vs equal strength {r['brier_equal_strength']:.4f} "
              f"diff [{lo:+.4f}, {hi:+.4f}]  model better in {r['seasons_model_better']}/{res['league_seasons']}")
    for c in res["champions"]:
        print(f"  {c['league']:10s} {c['season']} {c['champion']:22s} pre-season {c['preseason_p_title']:.0%} "
              f"(favourite {c['preseason_favourite']}); favourite for good from {c['favourite_from_date']}")


if __name__ == "__main__":
    main()
