"""
Premier League club seasons, 2015/16 to the current season (football-data.co.uk; added 2026-12-15).

    python -m src.models.match_outcome.club_seasons        # after src.data.football_data_uk

Match-level data only (results, shots, shots on target, corners, cards, pre-match average odds; per-team xG
only from 2026/27, provider not stated by the site). No players, passes or locations.

Per club and season: record, points per game, league position (points, then goal difference, then goals;
for the season in progress: the standing so far), shots and shots on target for and against per match,
shot share TSR = shots for / (for + against), shots-on-target share SoTR (same with shots on target), goals
per shot on target ("conversion"), share of opponents' shots on target that did not go in ("save rate", a
proxy that also absorbs defenders' blocks on the line and own goals), PDO = conversion + save rate (in
%, 100 = average luck), and market expected points: 3 P(win) + P(draw) from the normalised pre-match
average odds, summed over matches.

Two checks on the completed seasons (220 club-seasons), each club's matches split in date order into the
first and the last 19:
  * repeatability: correlation of each number between the two halves (a skill should repeat, luck should not)
  * prediction: which first-half number best predicts points per game in the second half (Pearson r; paired
    difference to points per game; 95 % CIs from 2,000 bootstrap resamples of club-seasons. Seasons of the
    same club are not independent, so the intervals are somewhat optimistic.)

Source terms: football-data.co.uk is "All Rights Reserved" with no redistribution licence, so everything
this module writes (artifacts/match_outcome/club_seasons/) is git-ignored and must stay local.

Outputs: artifacts/match_outcome/club_seasons/season_table.csv, club_seasons.json
"""

import json

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, RESULTS_DIR, SEED

OUT = PROJECT_ROOT / "artifacts" / "match_outcome" / "club_seasons"
TEAM_FILE = RESULTS_DIR / "epl_team_matches.csv"
FULL = 38
HALF = 19
N_BOOT = 2000
METRICS = {"ppg": "points per game", "gd_pm": "goal difference per match", "tsr": "shot share (TSR)",
           "sotr": "shots-on-target share", "mkt_ppg": "market expected points per game",
           "conversion": "goals per shot on target", "save": "save rate", "pdo": "PDO (conversion + save rate)"}
PREDICTORS = ["ppg", "gd_pm", "tsr", "sotr", "mkt_ppg", "pdo"]


def aggregate(tm, keys):
    """Season-style numbers for any grouping of team-match rows."""
    g = tm.assign(w=tm["points"] == 3, d=tm["points"] == 1, l=tm["points"] == 0,
                  mkt=3 * tm["market_p_win"] + tm["market_p_draw"]).groupby(keys)
    t = g.agg(P=("points", "size"), W=("w", "sum"), D=("d", "sum"), L=("l", "sum"), Pts=("points", "sum"),
              GF=("goals_for", "sum"), GA=("goals_against", "sum"), shots_for=("shots_for", "sum"),
              shots_against=("shots_against", "sum"), sot_for=("shots_on_target_for", "sum"),
              sot_against=("shots_on_target_against", "sum"), corners_for=("corners_for", "sum"),
              corners_against=("corners_against", "sum"), yellows=("yellows_for", "sum"), reds=("reds_for", "sum"),
              mkt_xpts=("mkt", "sum"), xg_for=("xg_for", lambda s: s.sum(min_count=1)),
              xg_against=("xg_against", lambda s: s.sum(min_count=1))).reset_index()
    t["GD"] = t["GF"] - t["GA"]
    t["ppg"] = t["Pts"] / t["P"]
    t["gd_pm"] = t["GD"] / t["P"]
    t["mkt_ppg"] = t["mkt_xpts"] / t["P"]
    t["tsr"] = t["shots_for"] / (t["shots_for"] + t["shots_against"])
    t["sotr"] = t["sot_for"] / (t["sot_for"] + t["sot_against"])
    t["conversion"] = t["GF"] / t["sot_for"].replace(0, np.nan)
    t["save"] = 1 - t["GA"] / t["sot_against"].replace(0, np.nan)
    t["pdo"] = 100 * (t["conversion"] + t["save"])
    return t


def season_table(tm):
    t = aggregate(tm, ["season", "team"])
    t = t.sort_values(["season", "Pts", "GD", "GF"], ascending=[True, False, False, False])
    t["pos"] = t.groupby("season").cumcount() + 1
    t["complete"] = t["P"] == FULL
    t["pts_minus_market"] = t["Pts"] - t["mkt_xpts"]
    for c in ("shots_for", "shots_against", "sot_for", "sot_against", "corners_for", "corners_against",
              "xg_for", "xg_against", "GF", "GA"):
        t[f"{c}_pm"] = t[c] / t["P"]
    return t.reset_index(drop=True)


def halves(tm):
    """First and last 19 matches (date order) of every complete club-season, as two aggregated rows."""
    tm = tm.sort_values(["season", "team", "date", "match_key"])
    n = tm.groupby(["season", "team"])["points"].transform("size")
    tm = tm[n == FULL].copy()
    tm["half"] = np.where(tm.groupby(["season", "team"]).cumcount() < HALF, 1, 2)
    a = aggregate(tm, ["season", "team", "half"])
    return a.pivot(index=["season", "team"], columns="half")


def _boot_r(x, y, idx):
    return np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])


def checks(h, rng):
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


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    tm = pd.read_csv(TEAM_FILE)
    st = season_table(tm)
    seasons = sorted(st["season"].unique())
    full = st[st["complete"]]
    assert (full.groupby("season").size() == 20).all(), "every complete season should have 20 clubs"
    assert (full.groupby("season")["W"].sum() == full.groupby("season")["L"].sum()).all()
    h = halves(tm)
    rep, pred = checks(h, rng)
    current = [s for s in seasons if not st[st["season"] == s]["complete"].all()]
    res = {"source": "football-data.co.uk (match level; All Rights Reserved, kept local)",
           "seasons": seasons, "current_season": current[-1] if current else None,
           "latest_match_date": str(tm["date"].max()), "n_club_seasons_complete": int(len(full)),
           "n_club_seasons_in_halves_test": int(len(h)), "n_boot": N_BOOT, "split": "first 19 vs last 19 matches",
           "repeatability": rep, "predict_second_half_ppg": pred,
           "league_average": {m: float(full[m].mean()) for m in ("tsr", "sotr", "conversion", "save", "pdo")}}
    st.round(5).to_csv(OUT / "season_table.csv", index=False)
    with open(OUT / "club_seasons.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  {len(seasons)} seasons ({seasons[0]} -> {seasons[-1]}), {len(full)} complete club-seasons; "
          f"latest match {res['latest_match_date']}")
    print("  repeatability (first vs second half):",
          ", ".join(f"{m} {v['r']:.2f}" for m, v in rep.items()))
    print("  predicting second-half points per game:",
          ", ".join(f"{m} {v['r']:.3f} ({v['minus_ppg_r']:+.3f} [{v['minus_ppg_ci95'][0]:+.3f}, "
                    f"{v['minus_ppg_ci95'][1]:+.3f}])" for m, v in pred.items()))
    print(f"Saved -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
