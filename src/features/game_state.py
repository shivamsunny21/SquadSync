"""
Game state (score effects) for the four 2015/16 leagues (added 2026-12-15).

    python -m src.features.game_state        # after src.features.match_timeline

Question: does a team play differently when it is leading, level or trailing? Each playing minute of every
match gets the score state of each team at the start of that minute (goals before it, own goals included).
Per team, match and state we sum the minutes, the xT gained by completed open-play moves (for and against),
and the shots and xG (StatsBomb) for and against. A shot's state counts goals before the shot, so the shot
that scores is counted in the state before the goal.

Summary (game_state.json):
* threat share = xT for / (xT for + xT against) by state, pooled over all team-matches;
* the within-team effect: for each team with >= 90 minutes in both states, share when trailing minus
  share when leading, averaged over teams. A team-level comparison removes "good teams lead more often"
  but not time: trailing is more common late in matches, when play changes anyway, so the same effect
  is also reported for second halves only;
* 95 % CIs from 1,000 bootstrap resamples of teams (seed 42).

* the within-match effect: the same team in the same match against the same opponent, trailing (or
  leading) minus level, for team-matches with >= 15 minutes in both states; 95 % CI from a bootstrap of
  matches. This removes opponent strength, but level minutes tend to come earlier in a match, so any
  change in tempo over the match is still mixed in.

This is an observational association, not the causal effect of a goal.

Outputs: artifacts/cross_league/matches/game_state.parquet, game_state.json
"""

import json

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, SEED

DIR = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"
STATES = ["trailing", "level", "leading"]
MIN_STATE_MINUTES = 90
N_BOOT = 1000


def _state(diff):
    return np.where(diff > 0, "leading", np.where(diff < 0, "trailing", "level"))


def team_minutes(meta, goals):
    """One row per match, team and playing minute: the team's score state at the start of the minute."""
    rows = []
    g = goals.groupby("match_id")
    for m in meta.itertuples(index=False):
        minutes = np.arange(int(np.ceil(m.total)))
        mg = g.get_group(m.match_id) if m.match_id in g.groups else goals.iloc[:0]
        for team, opp in ((m.home_team, m.away_team), (m.away_team, m.home_team)):
            gf = np.sort(mg.loc[mg["team"] == team, "elapsed"].to_numpy())
            ga = np.sort(mg.loc[mg["team"] == opp, "elapsed"].to_numpy())
            diff = np.searchsorted(gf, minutes, side="left") - np.searchsorted(ga, minutes, side="left")
            rows.append(pd.DataFrame({"match_id": m.match_id, "team": team, "opponent": opp, "minute": minutes,
                                      "state": _state(diff),
                                      "second_half": minutes >= np.floor(m.half_time)}))
    return pd.concat(rows, ignore_index=True)


def shot_states(shots, goals, meta):
    """State of the shooting team just before each shot."""
    out = []
    g = goals.groupby("match_id")
    teams = meta.set_index("match_id")[["home_team", "away_team"]]
    for mid, s in shots.groupby("match_id"):
        mg = g.get_group(mid) if mid in g.groups else goals.iloc[:0]
        home, away = teams.loc[mid]
        for team, opp in ((home, away), (away, home)):
            ss = s[s["team"] == team]
            if ss.empty:
                continue
            gf = np.sort(mg.loc[mg["team"] == team, "elapsed"].to_numpy())
            ga = np.sort(mg.loc[mg["team"] == opp, "elapsed"].to_numpy())
            e = ss["elapsed"].to_numpy()
            diff = np.searchsorted(gf, e, side="left") - np.searchsorted(ga, e, side="left")
            out.append(ss.assign(opponent=opp, state=_state(diff)))
    return pd.concat(out, ignore_index=True)


def build_table(meta, goals, threat, shots):
    tm = team_minutes(meta, goals)
    th = threat[["match_id", "team", "minute", "xt_pos"]]
    tm = tm.merge(th, on=["match_id", "team", "minute"], how="left")
    tm = tm.merge(th.rename(columns={"team": "opponent", "xt_pos": "xt_pos_against"}),
                  on=["match_id", "opponent", "minute"], how="left")
    tm[["xt_pos", "xt_pos_against"]] = tm[["xt_pos", "xt_pos_against"]].fillna(0.0)
    keys = ["match_id", "team", "state", "second_half"]
    table = tm.groupby(keys, as_index=False).agg(minutes=("minute", "size"), opponent=("opponent", "first"),
                                                 xt_for=("xt_pos", "sum"), xt_against=("xt_pos_against", "sum"))
    ss = shot_states(shots, goals, meta)
    ss["second_half"] = ss["elapsed"] >= ss["match_id"].map(meta.set_index("match_id")["half_time"].apply(np.floor))
    sf = ss.groupby(keys, as_index=False).agg(shots_for=("xg", "size"), xg_for=("xg", "sum"))
    # the defending team's state is the mirror image of the shooter's
    flip = {"leading": "trailing", "trailing": "leading", "level": "level"}
    sa = ss.assign(team=ss["opponent"], state=ss["state"].map(flip)).groupby(keys, as_index=False) \
        .agg(shots_against=("xg", "size"), xg_against=("xg", "sum"))
    # outer joins: a shot just after a goal in the same minute can fall in a state with no full minute
    table = table.drop(columns="opponent").merge(sf, on=keys, how="outer").merge(sa, on=keys, how="outer")
    table["minutes"] = table["minutes"].fillna(0).astype(int)
    num = ["xt_for", "xt_against", "xg_for", "xg_against"]
    table[num] = table[num].fillna(0.0)
    table[["shots_for", "shots_against"]] = table[["shots_for", "shots_against"]].fillna(0).astype(int)
    pairs = pd.concat([meta[["match_id", "home_team", "away_team"]].set_axis(["match_id", "team", "opponent"], axis=1),
                       meta[["match_id", "away_team", "home_team"]].set_axis(["match_id", "team", "opponent"], axis=1)])
    table = table.merge(pairs, on=["match_id", "team"]).merge(meta[["match_id", "league_key"]], on="match_id")
    return table


def team_state_profile(table, second_half_only=False):
    t = table[table["second_half"]] if second_half_only else table
    p = t.groupby(["league_key", "team", "state"])[["minutes", "xt_for", "xt_against", "shots_for", "xg_for",
                                                    "shots_against", "xg_against"]].sum().reset_index()
    p["share"] = p["xt_for"] / (p["xt_for"] + p["xt_against"]).replace(0, np.nan)
    for c in ("xg_for", "xg_against", "xt_for", "xt_against"):
        p[f"{c}_p90"] = p[c] / p["minutes"] * 90
    return p


def within_team_effect(profile, rng, a="trailing", b="leading"):
    w = profile.pivot_table(index=["league_key", "team"], columns="state", values=["share", "minutes", "xg_for_p90"])
    ok = (w[("minutes", a)] >= MIN_STATE_MINUTES) & (w[("minutes", b)] >= MIN_STATE_MINUTES)
    d_share = (w.loc[ok, ("share", a)] - w.loc[ok, ("share", b)]).to_numpy()
    d_xg = (w.loc[ok, ("xg_for_p90", a)] - w.loc[ok, ("xg_for_p90", b)]).to_numpy()
    boot = np.array([[d_share[i].mean(), d_xg[i].mean()]
                     for i in (rng.integers(0, len(d_share), len(d_share)) for _ in range(N_BOOT))])
    return {"n_teams": int(ok.sum()), "share_diff": float(d_share.mean()),
            "share_diff_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
            "teams_with_higher_share": int((d_share > 0).sum()),
            "xg_for_p90_diff": float(d_xg.mean()), "xg_for_p90_diff_ci95": np.percentile(boot[:, 1], [2.5, 97.5]).tolist()}


def within_match_effect(table, rng, state, base="level", min_minutes=15):
    """Same team, same match, same opponent: `state` minus `base` (threat share, xG per 90), averaged over
    team-matches with >= min_minutes in both states; 95 % CI from a bootstrap of matches."""
    g = table.groupby(["match_id", "team", "state"])[["minutes", "xt_for", "xt_against", "xg_for"]].sum()
    g["share"] = g["xt_for"] / (g["xt_for"] + g["xt_against"]).replace(0, np.nan)
    g["xg_p90"] = g["xg_for"] / g["minutes"].clip(lower=1) * 90
    w = g.reset_index().pivot_table(index=["match_id", "team"], columns="state",
                                    values=["share", "minutes", "xg_p90"])
    ok = (w[("minutes", state)] >= min_minutes) & (w[("minutes", base)] >= min_minutes)
    w = w[ok]
    d = pd.DataFrame({"match_id": w.index.get_level_values(0),
                      "share": (w[("share", state)] - w[("share", base)]).to_numpy(),
                      "xg": (w[("xg_p90", state)] - w[("xg_p90", base)]).to_numpy()}).dropna()
    per = d.groupby("match_id").agg(share=("share", "sum"), xg=("xg", "sum"), n=("share", "size"))
    s, x, n = per["share"].to_numpy(), per["xg"].to_numpy(), per["n"].to_numpy()
    boot = np.array([[s[i].sum() / n[i].sum(), x[i].sum() / n[i].sum()]
                     for i in (rng.integers(0, len(per), len(per)) for _ in range(N_BOOT))])
    return {"n_team_matches": int(len(d)), "n_matches": int(len(per)), "min_minutes_each": min_minutes,
            "share_diff": float(d["share"].mean()), "share_diff_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
            "xg_for_p90_diff": float(d["xg"].mean()), "xg_for_p90_diff_ci95": np.percentile(boot[:, 1], [2.5, 97.5]).tolist()}


def pooled(table):
    p = table.groupby("state")[["minutes", "xt_for", "xt_against", "xg_for", "shots_for"]].sum()
    return {s: {"minutes": int(p.loc[s, "minutes"]) // 2,  # every minute is counted once per team
                "share": float(p.loc[s, "xt_for"] / (p.loc[s, "xt_for"] + p.loc[s, "xt_against"])),
                "xg_for_p90": float(p.loc[s, "xg_for"] / p.loc[s, "minutes"] * 90),
                "shots_for_p90": float(p.loc[s, "shots_for"] / p.loc[s, "minutes"] * 90)} for s in STATES}


def main():
    rng = np.random.default_rng(SEED)
    meta = pd.read_parquet(DIR / "meta.parquet")
    goals = pd.read_parquet(DIR / "goals.parquet")
    threat = pd.read_parquet(DIR / "threat.parquet")
    shots = pd.read_parquet(DIR / "shots.parquet")
    table = build_table(meta, goals, threat, shots)
    # consistency: every team-match has as many minutes as the match, and shots/xG add up to the totals
    per_match = table.groupby(["match_id", "team"])["minutes"].sum()
    expect = meta.set_index("match_id")["total"].apply(np.ceil).astype(int)
    assert (per_match.droplevel(1) == expect.reindex(per_match.index.get_level_values(0)).to_numpy()).all()
    assert table["shots_for"].sum() == len(shots) == table["shots_against"].sum()
    assert np.isclose(table["xg_for"].sum(), shots["xg"].sum(), rtol=1e-5)
    assert np.isclose(table["xg_against"].sum(), shots["xg"].sum(), rtol=1e-5)
    res = {"matches": int(len(meta)), "states": STATES, "min_state_minutes": MIN_STATE_MINUTES,
           "bootstrap": f"{N_BOOT} resamples of teams, seed {SEED}",
           "pooled": pooled(table), "pooled_second_half": pooled(table[table["second_half"]])}
    for name, second in (("all_minutes", False), ("second_half", True)):
        prof = team_state_profile(table, second)
        res[f"within_team_{name}"] = {"trailing_vs_leading": within_team_effect(prof, rng),
                                      "trailing_vs_level": within_team_effect(prof, rng, "trailing", "level"),
                                      "level_vs_leading": within_team_effect(prof, rng, "level", "leading")}
        e = res[f"within_team_{name}"]["trailing_vs_leading"]
        print(f"  {name}: trailing minus leading threat share {e['share_diff']:+.3f} "
              f"{np.round(e['share_diff_ci95'], 3).tolist()} over {e['n_teams']} teams "
              f"({e['teams_with_higher_share']} higher when trailing); xG/90 {e['xg_for_p90_diff']:+.3f} "
              f"{np.round(e['xg_for_p90_diff_ci95'], 3).tolist()}")
    res["within_match"] = {"trailing_vs_level": within_match_effect(table, rng, "trailing"),
                           "leading_vs_level": within_match_effect(table, rng, "leading")}
    for k, e in res["within_match"].items():
        print(f"  within match {k}: share {e['share_diff']:+.3f} {np.round(e['share_diff_ci95'], 3).tolist()}, "
              f"xG/90 {e['xg_for_p90_diff']:+.2f} {np.round(e['xg_for_p90_diff_ci95'], 2).tolist()}, "
              f"n={e['n_team_matches']} team-matches")
    for s in STATES:
        print(f"  pooled {s:<9} {res['pooled'][s]['minutes']:>7,} min  share {res['pooled'][s]['share']:.3f}  "
              f"xG/90 {res['pooled'][s]['xg_for_p90']:.2f}")
    table.to_parquet(DIR / "game_state.parquet", index=False)
    with open(DIR / "game_state.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(table):,} team-match-state rows -> {DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
