"""
Where teams win the ball back (four leagues, 2015/16; added 2026-12-15).

    python -m src.features.regains        # after src.features.actions

PROXY, not a direct measurement: the location of the first on-ball action (pass, carry or shot) of every
open-play possession a team starts (StatsBomb play pattern "Regular Play" or "From Counter", so restarts such
as goal kicks, throw-ins, corners and free kicks are excluded). Such a possession begins where the team got
the ball in open play: an interception, a tackle, a loose ball, or an opponent's bad pass. The first action
can come a few metres after the regain itself.

Per team: regains per match on a 12 x 8 grid (10 x 10 StatsBomb units; the pitch is 120 x 80), mean regain
height (x, 0 = own goal line, 120 = opponent's), share
of regains in the attacking third (x >= 80; "high regains") and high regains per match that led to a shot in
the same possession.

Construct check: a team that presses more (lower PPDA, from team_profiles.csv) should win the ball higher up.
Pearson r between mean regain height and PPDA over the 80 teams, 95 % CI from 2,000 bootstrap resamples.

Set pieces (same table): corners and free kicks per match, taken and faced, and the xG of the possessions
they started (StatsBomb play pattern "From Corner" / "From Free Kick"; a possession can include a second
phase after the first clearance).

Outputs: artifacts/cross_league/value/regains.parquet (league_key, team, zone, per_match),
         artifacts/cross_league/value/regains_teams.csv, regains.json
"""

import json

import numpy as np
import pandas as pd

from src.config import BIG_LEAGUES_2015_16, PROJECT_ROOT, SEED, dataset_dirs

OUT = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
GX, GY = 12, 8
OPEN = ("Regular Play", "From Counter")
N_BOOT = 2000


def possession_starts(a, open_play=True):
    """First on-ball action of each possession (open-play possessions only, unless open_play=False)."""
    a = a.sort_values(["match_id", "index"])
    first = a.groupby(["match_id", "possession"], sort=False).head(1)
    if open_play:
        first = first[first["play_pattern"].astype(str).isin(OPEN)]
    return first[["match_id", "team", "x", "y", "play_pattern", "possession_xg"]]


SET_PIECES = {"From Corner": "corner", "From Free Kick": "free_kick"}


def set_pieces(a, matches):
    """Corners and free kicks taken and faced per match, and the xG of the possessions they started
    (possession_xg: the taking team's xG in that possession)."""
    st = possession_starts(a, open_play=False)
    st = st[st["play_pattern"].astype(str).isin(SET_PIECES)].copy()
    st["kind"] = st["play_pattern"].astype(str).map(SET_PIECES)
    pair = a.groupby("match_id")["team"].unique()
    st["opponent"] = [next((t for t in pair[m] if t != team), None) for m, team in zip(st["match_id"], st["team"])]
    out = []
    for kind in SET_PIECES.values():
        d = st[st["kind"] == kind]
        f = d.groupby("team").agg(n=("x", "size"), xg=("possession_xg", "sum"))
        g = d.groupby("opponent").agg(n=("x", "size"), xg=("possession_xg", "sum"))
        t = pd.DataFrame({f"{kind}s_pm": f["n"] / matches, f"{kind}_xg_per": f["xg"] / f["n"],
                          f"{kind}s_against_pm": (g["n"] / matches).reindex(f.index),
                          f"{kind}_xg_per_against": (g["xg"] / g["n"]).reindex(f.index)})
        out.append(t)
    return pd.concat(out, axis=1).rename_axis("team").reset_index()


def zone(x, y):
    zx = np.clip((np.asarray(x) / (120 / GX)).astype(int), 0, GX - 1)
    zy = np.clip((np.asarray(y) / (80 / GY)).astype(int), 0, GY - 1)
    return zy * GX + zx


def main():
    rng = np.random.default_rng(SEED)
    zones, teams = [], []
    for key in BIG_LEAGUES_2015_16:
        path = dataset_dirs(key)[0] / "actions.parquet"
        if not path.exists():
            continue
        a = pd.read_parquet(path, columns=["match_id", "index", "possession", "team", "x", "y", "play_pattern",
                                           "possession_xg"])
        a["team"] = a["team"].astype(str)
        st = possession_starts(a)
        matches = a.groupby("team")["match_id"].nunique()
        st = st.assign(zone=zone(st["x"], st["y"]), high=st["x"] >= 80,
                       high_shot=(st["x"] >= 80) & (st["possession_xg"].fillna(0) > 0))
        z = st.groupby(["team", "zone"]).size().rename("n").reset_index()
        z["per_match"] = z["n"] / z["team"].map(matches)
        zones.append(z.assign(league_key=key))
        t = st.groupby("team").agg(regains=("x", "size"), mean_x=("x", "mean"), high_share=("high", "mean"),
                                   high_shot=("high_shot", "sum")).reset_index()
        t["matches"] = t["team"].map(matches)
        t["regains_pm"] = t["regains"] / t["matches"]
        t["high_shot_pm"] = t["high_shot"] / t["matches"]
        t = t.merge(set_pieces(a, matches), on="team", how="left")
        teams.append(t.assign(league_key=key))
        print(f"  {key}: {len(st):,} open-play possession starts")
    z = pd.concat(zones, ignore_index=True)
    t = pd.concat(teams, ignore_index=True)
    prof = pd.read_csv(OUT / "team_profiles.csv")[["league_key", "team", "ppda", "high_press_share"]]
    t = t.merge(prof, on=["league_key", "team"], how="left")
    assert t["ppda"].notna().all(), "team names differ from team_profiles.csv"
    x, y = t["mean_x"].to_numpy(), t["ppda"].to_numpy()
    r = float(np.corrcoef(x, y)[0, 1])
    boot = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    r2 = float(np.corrcoef(t["high_share"], t["high_press_share"])[0, 1])
    res = {"definition": "first on-ball action of each open-play possession (Regular Play / From Counter): a proxy "
                         "for where the ball was won", "grid": [GX, GY], "n_teams": int(len(t)),
           "possession_starts": int(t["regains"].sum()),
           "construct_check": {"mean_regain_height_vs_ppda_r": r, "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                               "prediction": "negative (more pressing = lower PPDA = higher regains)",
                               "high_share_vs_high_press_share_r": r2},
           "set_pieces": {"corner_xg_per_mean": float(t["corner_xg_per"].mean()),
                          "free_kick_xg_per_mean": float(t["free_kick_xg_per"].mean()),
                          "corners_pm_mean": float(t["corners_pm"].mean()),
                          "best_corner_teams": t.nlargest(5, "corner_xg_per")[["league_key", "team", "corner_xg_per"]]
                          .round(4).values.tolist()},
           "highest": t.nlargest(5, "mean_x")[["league_key", "team", "mean_x"]].round(2).values.tolist(),
           "lowest": t.nsmallest(5, "mean_x")[["league_key", "team", "mean_x"]].round(2).values.tolist()}
    z[["league_key", "team", "zone", "n", "per_match"]].to_parquet(OUT / "regains.parquet", index=False)
    t.round(4).to_csv(OUT / "regains_teams.csv", index=False)
    with open(OUT / "regains.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  regain height vs PPDA: r = {r:.3f} {np.round(res['construct_check']['ci95'], 3).tolist()}; "
          f"high-regain share vs high-press share r = {r2:.3f}")
    print("  highest:", res["highest"][:3], " lowest:", res["lowest"][:3])
    sp = res["set_pieces"]
    print(f"  corners {sp['corners_pm_mean']:.2f} per match, xG per corner {sp['corner_xg_per_mean']:.4f}, "
          f"per free kick {sp['free_kick_xg_per_mean']:.4f}; best corners: {sp['best_corner_teams'][:3]}")
    print(f"Saved regains for {len(t)} teams -> {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
