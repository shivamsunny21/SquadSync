"""
Club seasons in the big five leagues, 2015/16 to the current season (football-data.co.uk; added 2026-12-15,
four more leagues the same day).

    python -m src.data.football_data_uk --all-leagues      # results for E0, SP1, I1, D1, F1
    python -m src.models.match_outcome.club_seasons        # every league whose results are on disk

Match-level data only (results, shots, shots on target, corners, cards, pre-match average odds; per-team xG
only from 2026/27, provider not stated by the site). No players, passes or locations.

Per club and season: record, points per game, league position (points, then goal difference, then goals;
for the season in progress: the standing so far), shots and shots on target for and against per match,
shot share TSR = shots for / (for + against), shots-on-target share SoTR (same with shots on target), goals
per shot on target ("conversion"), share of opponents' shots on target that did not go in ("save rate", a
proxy that also absorbs defenders' blocks on the line and own goals), PDO = conversion + save rate (in
%, 100 = average luck), and market expected points: 3 P(win) + P(draw) from the normalised pre-match
average odds, summed over matches.

Two checks on the completed seasons, each club's matches split in date order into the first and the last
half of its season (19 + 19 games with 20 clubs, 17 + 17 with 18), per league and pooled over the leagues:
  * repeatability: correlation of each number between the two halves (a skill should repeat, luck should not)
  * prediction: which first-half number best predicts points per game in the second half (Pearson r; paired
    difference to points per game; 95 % CIs from 2,000 bootstrap resamples of club-seasons. Seasons of the
    same club are not independent, so the intervals are somewhat optimistic.)

Source terms: football-data.co.uk is "All Rights Reserved" with no redistribution licence, so everything
this module writes (artifacts/match_outcome/club_seasons/) is git-ignored and must stay local.

A season counts as complete when every club played 2 x (clubs - 1) games. Ligue 1 2019/20 was stopped
after 27-28 games (COVID-19): it is kept in the table, ranked by points per game as the league itself did,
flagged "curtailed", and left out of both checks. A handful of matches without shots or odds in the source
are left out of those ratios only (counted in the JSON).

Outputs: artifacts/match_outcome/club_seasons/season_table.csv (column `league`), club_seasons.json (the
Premier League at the top level, as before; every league under "leagues"; all of them under "pooled")
"""

import json

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR, SEED

OUT = PROJECT_ROOT / "artifacts" / "match_outcome" / "club_seasons"
TEAM_FILE = RESULTS_DIR / "epl_team_matches.csv"
LEAGUES = {"epl": "Premier League", "laliga": "La Liga", "seriea": "Serie A", "bundesliga": "Bundesliga",
           "ligue1": "Ligue 1"}
N_BOOT = 2000
METRICS = {"ppg": "points per game", "gd_pm": "goal difference per match", "tsr": "shot share (TSR)",
           "sotr": "shots-on-target share", "mkt_ppg": "market expected points per game",
           "conversion": "goals per shot on target", "save": "save rate", "pdo": "PDO (conversion + save rate)"}
PREDICTORS = ["ppg", "gd_pm", "tsr", "sotr", "mkt_ppg", "pdo"]


def aggregate(tm, keys):
    """Season-style numbers for any grouping of team-match rows."""
    has_sot = tm["shots_on_target_for"].notna() & tm["shots_on_target_against"].notna()
    g = tm.assign(w=tm["points"] == 3, d=tm["points"] == 1, l=tm["points"] == 0,
                  mkt=3 * tm["market_p_win"] + tm["market_p_draw"],
                  gf_s=tm["goals_for"].where(has_sot), ga_s=tm["goals_against"].where(has_sot)).groupby(keys)
    t = g.agg(P=("points", "size"), W=("w", "sum"), D=("d", "sum"), L=("l", "sum"), Pts=("points", "sum"),
              GF=("goals_for", "sum"), GA=("goals_against", "sum"), gf_s=("gf_s", "sum"), ga_s=("ga_s", "sum"),
              mkt_n=("mkt", "count"), shots_for=("shots_for", "sum"),
              shots_against=("shots_against", "sum"), sot_for=("shots_on_target_for", "sum"),
              sot_against=("shots_on_target_against", "sum"), corners_for=("corners_for", "sum"),
              corners_against=("corners_against", "sum"), yellows=("yellows_for", "sum"), reds=("reds_for", "sum"),
              mkt_xpts=("mkt", "sum"), xg_for=("xg_for", lambda s: s.sum(min_count=1)),
              xg_against=("xg_against", lambda s: s.sum(min_count=1))).reset_index()
    t["GD"] = t["GF"] - t["GA"]
    t["ppg"] = t["Pts"] / t["P"]
    t["gd_pm"] = t["GD"] / t["P"]
    # matches without odds (a handful in the source) are left out of the market average, not counted as 0
    t["mkt_ppg"] = t["mkt_xpts"] / t["mkt_n"].replace(0, np.nan)
    t["mkt_xpts"] = t["mkt_ppg"] * t["P"]
    t["tsr"] = t["shots_for"] / (t["shots_for"] + t["shots_against"])
    t["sotr"] = t["sot_for"] / (t["sot_for"] + t["sot_against"])
    t["conversion"] = t["gf_s"] / t["sot_for"].replace(0, np.nan)
    t["save"] = 1 - t["ga_s"] / t["sot_against"].replace(0, np.nan)
    t["pdo"] = 100 * (t["conversion"] + t["save"])
    return t.drop(columns=["gf_s", "ga_s", "mkt_n"])


def games_per_season(tm):
    """Games each club plays in a full season: 2 x (clubs - 1), per season."""
    return tm.groupby("season")["team"].nunique().mul(2).sub(2)


def _full(tm, full):
    if full is None:
        return tm["season"].map(games_per_season(tm))
    return pd.Series(full, index=tm.index)


def season_table(tm, full=None):
    """One row per club and season. `full` = games in a full season (default: 2 x (clubs - 1))."""
    t = aggregate(tm, ["season", "team"])
    fs = games_per_season(tm) if full is None else pd.Series(full, index=sorted(tm["season"].unique()))
    t["full_games"] = t["season"].map(fs)
    t["complete"] = t["P"] == t["full_games"]
    latest = t["season"].max()
    stopped = t.groupby("season")["complete"].transform("all").eq(False) & t["season"].ne(latest)
    t["curtailed"] = stopped           # a past season that was not finished (Ligue 1 2019/20)
    # curtailed seasons were decided on points per game, as the league did; everything else on points
    t["rank_key"] = np.where(t["curtailed"], t["ppg"], t["Pts"])
    t = t.sort_values(["season", "rank_key", "GD", "GF"], ascending=[True, False, False, False])
    t["pos"] = t.groupby("season").cumcount() + 1
    t = t.drop(columns="rank_key")
    t["pts_minus_market"] = t["Pts"] - t["mkt_xpts"]
    for c in ("shots_for", "shots_against", "sot_for", "sot_against", "corners_for", "corners_against",
              "xg_for", "xg_against", "GF", "GA"):
        t[f"{c}_pm"] = t[c] / t["P"]
    return t.reset_index(drop=True)


def halves(tm, full=None):
    """First and last half (date order) of every complete club-season, as two aggregated rows."""
    tm = tm.sort_values(["season", "team", "date", "match_key"]).copy()
    tm["_full"] = _full(tm, full)
    n = tm.groupby(["season", "team"])["points"].transform("size")
    tm = tm[n == tm["_full"]].copy()
    tm["half"] = np.where(tm.groupby(["season", "team"]).cumcount() < tm["_full"] // 2, 1, 2)
    a = aggregate(tm.drop(columns="_full"), ["season", "team", "half"])
    return a.pivot(index=["season", "team"], columns="half")


def _boot_r(x, y, idx):
    return np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])


def checks(h, rng):
    h = h.dropna(subset=[(m, k) for m in METRICS for k in (1, 2)])
    idx = [rng.integers(0, len(h), len(h)) for _ in range(N_BOOT)]
    rep = {}
    for m in METRICS:
        x, y = h[(m, 1)].to_numpy(float), h[(m, 2)].to_numpy(float)
        b = _boot_r(x, y, idx)
        rep[m] = {"label": METRICS[m], "r": float(np.corrcoef(x, y)[0, 1]),
                  "ci95": np.percentile(b, [2.5, 97.5]).tolist()}
    target = h[("ppg", 2)].to_numpy(float)
    base = _boot_r(h[("ppg", 1)].to_numpy(float), target, idx)
    pred = {}
    for m in PREDICTORS:
        x = h[(m, 1)].to_numpy(float)
        b = _boot_r(x, target, idx)
        pred[m] = {"label": METRICS[m], "r": float(np.corrcoef(x, target)[0, 1]),
                   "ci95": np.percentile(b, [2.5, 97.5]).tolist(),
                   "minus_ppg_r": float(np.corrcoef(x, target)[0, 1] - np.corrcoef(h[("ppg", 1)], target)[0, 1]),
                   "minus_ppg_ci95": np.percentile(b - base, [2.5, 97.5]).tolist()}
    return rep, pred


def league_summary(tm, st, h, rng):
    full = st[st["complete"]]
    seasons = sorted(st["season"].unique())
    rep, pred = checks(h, rng)
    latest = seasons[-1]
    return {"seasons": seasons,
            "current_season": latest if not st[st["season"] == latest]["complete"].all() else None,
            "curtailed_seasons": sorted(st[st["curtailed"]]["season"].unique()),
            "latest_match_date": str(tm["date"].max()), "n_club_seasons_complete": int(len(full)),
            "n_club_seasons_in_halves_test": int(len(h.dropna(subset=[(m, k) for m in METRICS for k in (1, 2)]))),
            "team_matches_without_shots": int(tm["shots_on_target_for"].isna().sum()),
            "team_matches_without_odds": int(tm["market_p_win"].isna().sum()),
            "repeatability": rep, "predict_second_half_ppg": pred,
            "league_average": {m: float(full[m].mean()) for m in ("tsr", "sotr", "conversion", "save", "pdo")}}


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    tables, all_halves, out = [], [], {}
    for key, name in LEAGUES.items():
        path = RESULTS_DIR / f"{key}_team_matches.csv"
        if not path.exists():
            print(f"  {name}: no results on disk ({path.name}); skipped")
            continue
        tm = pd.read_csv(path)
        st = season_table(tm)
        full = st[st["complete"]]
        assert (full.groupby("season")["W"].sum() == full.groupby("season")["L"].sum()).all(), name
        n_clubs = full.groupby("season").size()
        assert (n_clubs == full.groupby("season")["full_games"].first() // 2 + 1).all(), name
        h = halves(tm)
        out[key] = {"name": name, **league_summary(tm, st, h, rng)}
        tables.append(st.assign(league=key))
        all_halves.append(h.assign(league=key).set_index("league", append=True))
        s = out[key]
        print(f"  {name}: {len(s['seasons'])} seasons, {s['n_club_seasons_complete']} complete club-seasons, "
              f"latest match {s['latest_match_date']}; curtailed {s['curtailed_seasons'] or 'none'}; "
              f"SoT share r {s['repeatability']['sotr']['r']:.2f}, PDO r {s['repeatability']['pdo']['r']:.2f}")
    assert "epl" in out, "the Premier League results are required (python -m src.data.football_data_uk)"
    pooled_h = pd.concat(all_halves)
    rep, pred = checks(pooled_h, rng)
    pooled = {"leagues": list(out), "n_club_seasons_in_halves_test": int(len(pooled_h)),
              "repeatability": rep, "predict_second_half_ppg": pred,
              "note": "Club-seasons of all leagues together; league means of these shares and rates are similar, "
                      "and seasons of the same club are not independent, so the intervals are somewhat optimistic."}
    epl = out["epl"]
    res = {"source": "football-data.co.uk (match level; All Rights Reserved, kept local)",
           **{k: epl[k] for k in ("seasons", "current_season", "latest_match_date", "n_club_seasons_complete",
                                  "n_club_seasons_in_halves_test", "repeatability", "predict_second_half_ppg",
                                  "league_average")},
           "n_boot": N_BOOT, "split": "first half vs second half of each club's season (19 + 19 with 20 clubs)",
           "leagues": out, "pooled": pooled}
    pd.concat(tables, ignore_index=True).round(5).to_csv(OUT / "season_table.csv", index=False)
    with open(OUT / "club_seasons.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  pooled ({len(out)} leagues, {pooled['n_club_seasons_in_halves_test']} club-seasons): repeatability",
          ", ".join(f"{m} {v['r']:.2f}" for m, v in rep.items()))
    print("  predicting second-half points per game:",
          ", ".join(f"{m} {v['r']:.3f} ({v['minus_ppg_r']:+.3f} [{v['minus_ppg_ci95'][0]:+.3f}, "
                    f"{v['minus_ppg_ci95'][1]:+.3f}])" for m, v in pred.items()))
    print(f"Saved -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
