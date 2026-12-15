"""
Dixon-Coles match-outcome model for the big five leagues (Premier League 2026-12-06; the other four
leagues added 2026-12-15).

    python -m src.models.match_outcome.dixon_coles                    # Premier League: tune, evaluate,
                                                                      # current ratings, simulation
    python -m src.models.match_outcome.dixon_coles --league laliga    # one other league
    python -m src.models.match_outcome.dixon_coles --all-leagues      # all five, one after another
    python -m src.models.match_outcome.dixon_coles --quick            # small grid + few simulations (smoke test)

Data
----
data/processed/match_results/{league}_matches.csv (football-data.co.uk, built by
src/data/football_data_uk.py): PLAYED league matches 2015/16 onwards.
Every league is tuned, evaluated and simulated on its own matches only.
Only dates, goals and the pre-match average odds are used. Nothing is
invented: the current-season simulation uses only the remaining home/away
pairings implied by the double round-robin (every pair meets once at each
ground); the dates and order of those fixtures are unknown.

The source is "All Rights Reserved": everything this module writes
(artifacts/match_outcome/ for the Premier League, artifacts/match_outcome/{league}/
for the others) stays local and is git-ignored.

League formats used by the simulation (current seasons; checked against the
data: in every completed season these places were the ones that left the league)
  Premier League, La Liga, Serie A (20 clubs): bottom 3 relegated
  Bundesliga, Ligue 1 (18 clubs): bottom 2 relegated, 16th to a relegation play-off
Ties are broken by points, goal difference, goals scored, then at random. La Liga
and Serie A use head-to-head records first, which is not modelled (La Liga
2025/26: three clubs ended on 42 points and head-to-head, not goal difference,
decided who went down).

Model (Dixon & Coles 1997, including their time weighting)
----------------------------------------------------------
    home goals X ~ Poisson(lam),  away goals Y ~ Poisson(mu)
    log lam = base + home_adv + att[h] - dfn[a]  (+ promoted offsets)
    log mu  = base            + att[a] - dfn[h]  (+ promoted offsets)
    P(X=x, Y=y) = tau(x, y) * Pois(x; lam) * Pois(y; mu)
        tau(0,0) = 1 - lam*mu*rho     tau(0,1) = 1 + lam*rho
        tau(1,0) = 1 + mu*rho         tau(1,1) = 1 - rho        (otherwise 1)
    tau re-weights the four low scores (draws 0-0 / 1-1 are more common than
    independent Poissons say) and leaves the total probability exactly 1.

  * time decay: every past match is weighted by exp(-xi * days_ago)
  * ridge penalty lambda * sum(att^2 + dfn^2): pulls teams with little recent
    data towards the league average (and makes the parameters identified)
  * promoted offsets (attack, defence), shared by all teams in their first
    season back in the league, so a newly promoted side starts as a "typical
    promoted side" rather than at league average
  Fitted by maximising the weighted, penalised log-likelihood (L-BFGS-B with
  the analytic gradient, checked against a numerical one in tests).

Evaluation (no look-ahead)
--------------------------
Rolling forecast: matches are grouped into calendar weeks (Monday-Sunday).
Before each week the model is refitted on earlier matches only (window of
WINDOW_DAYS) and predicts that week. xi and lambda are chosen on VALIDATION
seasons, then frozen and scored on TEST seasons. Compared with
  * base rate   home / draw / away frequencies of all earlier matches
  * Poisson     the same model with rho = 0 (ablation of the Dixon-Coles term)
  * market      average pre-match bookmaker odds, overround removed by
                normalisation (a strong reference, not a bar we expect to clear)
Metrics: ranked probability score (RPS, primary; H/D/A are ordered), log loss,
Brier, with paired match-bootstrap 95 % CIs of the differences.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import poisson

from src.config import PROJECT_ROOT, RESULTS_DIR, SEED

OUT_DIR = PROJECT_ROOT / "artifacts" / "match_outcome"
MATCHES_FILE = RESULTS_DIR / "epl_matches.csv"
# league key: (name, places relegated directly, places in a relegation play-off) in the current format
LEAGUES = {"epl": ("Premier League", 3, 0), "laliga": ("La Liga", 3, 0), "seriea": ("Serie A", 3, 0),
           "bundesliga": ("Bundesliga", 2, 1), "ligue1": ("Ligue 1", 2, 1)}
HEAD_TO_HEAD_FIRST = {"laliga", "seriea"}

VAL_SEASONS = ["2020/21", "2021/22", "2022/23"]
TEST_FROM = "2023/24"
WINDOW_DAYS = 3 * 365
MAX_GOALS = 10
HALF_LIVES = [120, 240, 365, 730]           # days
RIDGE = [1.0, 3.0, 10.0, 30.0]
RHO_BOUNDS = (-0.2, 0.2)
OUTCOMES = ["H", "D", "A"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def out_dir(league="epl"):
    """The Premier League keeps the original folder; the other leagues get a subfolder each."""
    return OUT_DIR if league == "epl" else OUT_DIR / league


def matches_file(league="epl"):
    return RESULTS_DIR / f"{league}_matches.csv"


def load_matches(path=MATCHES_FILE):
    m = pd.read_csv(path, parse_dates=["date"]).sort_values(["date", "home_team"]).reset_index(drop=True)
    m = m.dropna(subset=["home_goals", "away_goals"])
    m["home_goals"] = m["home_goals"].astype(int)
    m["away_goals"] = m["away_goals"].astype(int)
    m["week"] = (m["date"] - pd.to_timedelta(m["date"].dt.weekday, unit="D")).dt.normalize()

    # promoted = not in the league the previous season (unknown for the first season -> False)
    seasons = sorted(m["season"].unique())
    teams_in = {s: set(m.loc[m["season"] == s, "home_team"]) | set(m.loc[m["season"] == s, "away_team"])
                for s in seasons}
    promoted = {(s, t): (i > 0 and t not in teams_in[seasons[i - 1]])
                for i, s in enumerate(seasons) for t in teams_in[s]}
    m["home_promoted"] = [promoted[(s, t)] for s, t in zip(m["season"], m["home_team"])]
    m["away_promoted"] = [promoted[(s, t)] for s, t in zip(m["season"], m["away_team"])]

    odds = m[["odds_avg_home", "odds_avg_draw", "odds_avg_away"]].to_numpy(float)
    implied = 1.0 / odds
    m[["market_H", "market_D", "market_A"]] = implied / implied.sum(axis=1, keepdims=True)
    m["overround"] = implied.sum(axis=1) - 1.0
    return m, {s: sorted(t for t in teams_in[s] if promoted[(s, t)]) for s in seasons}


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def _unpack(theta, n):
    return theta[0], theta[1], theta[2], theta[3], theta[4], theta[5:5 + n], theta[5 + n:5 + 2 * n]


def _log_rates(theta, d):
    base, home, _, pa, pdf, att, dfn = _unpack(theta, d["n"])
    hi, ai, hp, ap = d["hi"], d["ai"], d["hp"], d["ap"]
    log_lam = base + home + att[hi] + pa * hp - dfn[ai] - pdf * ap
    log_mu = base + att[ai] + pa * ap - dfn[hi] - pdf * hp
    return log_lam, log_mu


def _tau_terms(x, y, lam, mu, rho):
    """tau and the derivatives of log tau w.r.t. log lam, log mu and rho (zero outside the 2x2 corner)."""
    tau = np.ones_like(lam)
    d_ll, d_lm, d_rho = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
    m00, m01, m10, m11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau[m00] = 1 - lam[m00] * mu[m00] * rho
    tau[m01] = 1 + lam[m01] * rho
    tau[m10] = 1 + mu[m10] * rho
    tau[m11] = 1 - rho
    tau = np.maximum(tau, 1e-10)
    d_ll[m00] = -lam[m00] * mu[m00] * rho / tau[m00]
    d_lm[m00] = d_ll[m00]
    d_rho[m00] = -lam[m00] * mu[m00] / tau[m00]
    d_ll[m01] = lam[m01] * rho / tau[m01]
    d_rho[m01] = lam[m01] / tau[m01]
    d_lm[m10] = mu[m10] * rho / tau[m10]
    d_rho[m10] = mu[m10] / tau[m10]
    d_rho[m11] = -1.0 / tau[m11]
    return tau, d_ll, d_lm, d_rho


def objective(theta, d, ridge):
    """Penalised negative weighted log-likelihood (factorial constants dropped) and its gradient."""
    n = d["n"]
    _, _, rho, _, _, att, dfn = _unpack(theta, n)
    log_lam, log_mu = _log_rates(theta, d)
    lam, mu = np.exp(log_lam), np.exp(log_mu)
    x, y, w = d["x"], d["y"], d["w"]
    tau, t_ll, t_lm, t_rho = _tau_terms(x, y, lam, mu, rho)
    ll = w * (x * log_lam - lam + y * log_mu - mu + np.log(tau))
    g_lam = w * (x - lam + t_ll)
    g_mu = w * (y - mu + t_lm)

    grad = np.zeros_like(theta)
    grad[0] = g_lam.sum() + g_mu.sum()
    grad[1] = g_lam.sum()
    grad[2] = (w * t_rho).sum()
    grad[3] = (g_lam * d["hp"]).sum() + (g_mu * d["ap"]).sum()
    grad[4] = -(g_lam * d["ap"]).sum() - (g_mu * d["hp"]).sum()
    grad[5:5 + n] = np.bincount(d["hi"], g_lam, n) + np.bincount(d["ai"], g_mu, n)
    grad[5 + n:] = -np.bincount(d["ai"], g_lam, n) - np.bincount(d["hi"], g_mu, n)

    pen = ridge * (att @ att + dfn @ dfn)
    g_pen = np.zeros_like(theta)
    g_pen[5:5 + n], g_pen[5 + n:] = 2 * ridge * att, 2 * ridge * dfn
    return -ll.sum() + pen, -grad + g_pen


def _design(df, index, ref_date=None, xi=0.0):
    days = (ref_date - df["date"]).dt.days.to_numpy(float) if ref_date is not None else np.zeros(len(df))
    return {
        "n": len(index),
        "hi": df["home_team"].map(index).to_numpy(int), "ai": df["away_team"].map(index).to_numpy(int),
        "hp": df["home_promoted"].to_numpy(float), "ap": df["away_promoted"].to_numpy(float),
        "x": df["home_goals"].to_numpy(float), "y": df["away_goals"].to_numpy(float),
        "w": np.exp(-xi * days),
    }


def fit(train, teams, ref_date, xi, ridge, rho_free=True, init=None):
    """Fit on `train` (matches before ref_date). Returns a parameter dict keyed by team name."""
    index = {t: i for i, t in enumerate(teams)}
    d = _design(train, index, ref_date, xi)
    n = len(teams)
    theta0 = np.zeros(5 + 2 * n)
    theta0[0], theta0[1] = 0.25, 0.25
    if init is not None:
        theta0[:5] = [init["base"], init["home"], init["rho"] if rho_free else 0.0, init["prom_att"], init["prom_def"]]
        for t, i in index.items():
            theta0[5 + i] = init["att"].get(t, 0.0)
            theta0[5 + n + i] = init["dfn"].get(t, 0.0)
    bounds = [(None, None), (None, None), RHO_BOUNDS if rho_free else (0.0, 0.0)] + [(None, None)] * (2 + 2 * n)
    res = minimize(objective, theta0, args=(d, ridge), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000})
    base, home, rho, pa, pdf, att, dfn = _unpack(res.x, n)
    return {"base": float(base), "home": float(home), "rho": float(rho), "prom_att": float(pa),
            "prom_def": float(pdf), "att": dict(zip(teams, map(float, att))), "dfn": dict(zip(teams, map(float, dfn))),
            "converged": bool(res.success), "effective_matches": float(d["w"].sum())}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def expected_goals(params, home, away, home_promoted=False, away_promoted=False):
    """lam, mu for arrays (or scalars) of team names."""
    home, away = np.atleast_1d(home), np.atleast_1d(away)
    hp, ap = np.atleast_1d(home_promoted).astype(float), np.atleast_1d(away_promoted).astype(float)
    att = np.array([params["att"].get(t, 0.0) for t in home]), np.array([params["att"].get(t, 0.0) for t in away])
    dfn = np.array([params["dfn"].get(t, 0.0) for t in home]), np.array([params["dfn"].get(t, 0.0) for t in away])
    lam = np.exp(params["base"] + params["home"] + att[0] + params["prom_att"] * hp - dfn[1] - params["prom_def"] * ap)
    mu = np.exp(params["base"] + att[1] + params["prom_att"] * ap - dfn[0] - params["prom_def"] * hp)
    return lam, mu


def score_matrix(lam, mu, rho, max_goals=MAX_GOALS):
    """P(home = i, away = j) for each match: array (n, max_goals + 1, max_goals + 1), renormalised."""
    lam, mu = np.atleast_1d(lam), np.atleast_1d(mu)
    g = np.arange(max_goals + 1)
    p = poisson.pmf(g[None, :, None], lam[:, None, None]) * poisson.pmf(g[None, None, :], mu[:, None, None])
    p[:, 0, 0] *= 1 - lam * mu * rho
    p[:, 0, 1] *= 1 + lam * rho
    p[:, 1, 0] *= 1 + mu * rho
    p[:, 1, 1] *= 1 - rho
    p = np.clip(p, 0, None)
    return p / p.sum(axis=(1, 2), keepdims=True)


def outcome_probs(grid):
    """(n, 3) home / draw / away probabilities from score matrices."""
    home = np.tril(np.ones(grid.shape[1:]), -1)
    return np.stack([(grid * home).sum((1, 2)), np.trace(grid, axis1=1, axis2=2), (grid * home.T).sum((1, 2))], 1)


def predict(params, df):
    lam, mu = expected_goals(params, df["home_team"], df["away_team"], df["home_promoted"], df["away_promoted"])
    return outcome_probs(score_matrix(lam, mu, params["rho"])), lam, mu


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def outcome_index(df):
    return np.select([df["home_goals"] > df["away_goals"], df["home_goals"] == df["away_goals"]], [0, 1], 2)


def per_match_scores(probs, k):
    """RPS, log loss and Brier for each match (probs (n, 3) in H, D, A order; k = observed index)."""
    obs = np.eye(3)[k]
    cum_p, cum_o = np.cumsum(probs, 1)[:, :2], np.cumsum(obs, 1)[:, :2]
    p = np.clip(probs, 1e-12, 1)
    return {
        "rps": ((cum_p - cum_o) ** 2).sum(1) / 2.0,
        "log_loss": -np.log(p[np.arange(len(k)), k]),
        "brier": ((probs - obs) ** 2).sum(1),
    }


def summarise(probs_by_model, k, n_boot=2000, reference="dixon_coles", seed=SEED):
    scores = {m: per_match_scores(p, k) for m, p in probs_by_model.items()}
    out = {m: {s: float(v.mean()) for s, v in sc.items()} for m, sc in scores.items()}
    for m, p in probs_by_model.items():
        out[m]["accuracy"] = float((p.argmax(1) == k).mean())
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(k), len(k)) for _ in range(n_boot)]
    for m in probs_by_model:
        if m == reference:
            continue
        out[m]["diff_vs_" + reference + "_ci95"] = {}
        for s in ("rps", "log_loss", "brier"):
            diff = scores[m][s] - scores[reference][s]   # positive = reference better
            boots = np.array([diff[i].mean() for i in idx])
            out[m]["diff_vs_" + reference + "_ci95"][s] = [float(np.percentile(boots, 2.5)),
                                                          float(np.percentile(boots, 97.5))]
    return out


def calibration_table(probs, k, bins=10):
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for j, o in enumerate(OUTCOMES):
        b = np.clip(np.digitize(probs[:, j], edges) - 1, 0, bins - 1)
        for i in range(bins):
            mask = b == i
            if mask.sum():
                rows.append({"outcome": o, "bin": i, "mean_predicted": float(probs[mask, j].mean()),
                             "observed_rate": float((k[mask] == j).mean()), "n": int(mask.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Rolling forecast
# ---------------------------------------------------------------------------

def rolling_forecast(m, eval_mask, half_life, ridge, rho_free=True):
    """Refit before every calendar week in eval_mask; returns per-match predictions (no look-ahead)."""
    xi = np.log(2) / half_life
    rows, params = [], None
    for week in sorted(m.loc[eval_mask, "week"].unique()):
        target = m[eval_mask & (m["week"] == week)]
        train = m[(m["date"] < week) & (m["date"] >= week - pd.Timedelta(days=WINDOW_DAYS))]
        teams = sorted(set(train["home_team"]) | set(train["away_team"]) | set(target["home_team"])
                       | set(target["away_team"]))
        params = fit(train, teams, week, xi, ridge, rho_free=rho_free, init=params)
        probs, lam, mu = predict(params, target)
        hist = m[m["date"] < week]
        base_rate = np.bincount(outcome_index(hist), minlength=3) / len(hist)
        rows.append(pd.DataFrame({
            "match_key": target["match_key"].to_numpy(), "season": target["season"].to_numpy(),
            "date": target["date"].to_numpy(), "home_team": target["home_team"].to_numpy(),
            "away_team": target["away_team"].to_numpy(), "home_goals": target["home_goals"].to_numpy(),
            "away_goals": target["away_goals"].to_numpy(),
            "lam": lam, "mu": mu, "p_H": probs[:, 0], "p_D": probs[:, 1], "p_A": probs[:, 2],
            "base_H": base_rate[0], "base_D": base_rate[1], "base_A": base_rate[2],
            "market_H": target["market_H"].to_numpy(), "market_D": target["market_D"].to_numpy(),
            "market_A": target["market_A"].to_numpy(), "rho": params["rho"], "home_adv": params["home"],
            "converged": params["converged"],
        }))
    return pd.concat(rows, ignore_index=True)


def _val_score(m, mask, half_life, ridge):
    pred = rolling_forecast(m, mask, half_life, ridge)
    k = outcome_index(pred)
    sc = per_match_scores(pred[["p_H", "p_D", "p_A"]].to_numpy(), k)
    return {"half_life_days": half_life, "ridge": ridge, "rps": float(sc["rps"].mean()),
            "log_loss": float(sc["log_loss"].mean()), "n": int(len(pred)),
            "all_converged": bool(pred["converged"].all())}


# ---------------------------------------------------------------------------
# Current season: ratings and simulation of the remaining round-robin
# ---------------------------------------------------------------------------

def current_table(m, season):
    s = m[m["season"] == season]
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        g = s.assign(team=s[f"{side}_team"], gf=s[f"{side}_goals"], ga=s[f"{other}_goals"])
        rows.append(g[["team", "gf", "ga"]])
    t = pd.concat(rows)
    t["w"], t["d"], t["l"] = (t["gf"] > t["ga"]).astype(int), (t["gf"] == t["ga"]).astype(int), (t["gf"] < t["ga"]).astype(int)
    tab = t.groupby("team").agg(played=("gf", "size"), won=("w", "sum"), drawn=("d", "sum"), lost=("l", "sum"),
                                goals_for=("gf", "sum"), goals_against=("ga", "sum")).reset_index()
    tab["goal_diff"] = tab["goals_for"] - tab["goals_against"]
    tab["points"] = 3 * tab["won"] + tab["drawn"]
    return tab.sort_values(["points", "goal_diff", "goals_for"], ascending=False).reset_index(drop=True)


def remaining_fixtures(m, season, promoted):
    """Ordered (home, away) pairs of the double round-robin not yet played. Dates are unknown."""
    s = m[m["season"] == season]
    teams = sorted(set(s["home_team"]) | set(s["away_team"]))
    played = set(zip(s["home_team"], s["away_team"]))
    rem = [(h, a) for h in teams for a in teams if h != a and (h, a) not in played]
    df = pd.DataFrame(rem, columns=["home_team", "away_team"])
    df["home_promoted"] = df["home_team"].isin(promoted)
    df["away_promoted"] = df["away_team"].isin(promoted)
    return df, teams


def simulate_season(params, table, fixtures, teams, n_sims=10000, seed=SEED, relegated=3, playoff=0):
    """Monte Carlo of the remaining fixtures from the Dixon-Coles score matrices (ratings frozen).

    relegated = places relegated directly (the bottom ones), playoff = places just above them that go to a
    relegation play-off (its result is not simulated: p_playoff is the chance of finishing there)."""
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(teams)}
    lam, mu = expected_goals(params, fixtures["home_team"], fixtures["away_team"],
                             fixtures["home_promoted"], fixtures["away_promoted"])
    grids = score_matrix(lam, mu, params["rho"]).reshape(len(fixtures), -1)
    side = MAX_GOALS + 1
    base = table.set_index("team").reindex(teams)
    pts = np.tile(base["points"].to_numpy(float), (n_sims, 1))
    gd = np.tile(base["goal_diff"].to_numpy(float), (n_sims, 1))
    gf = np.tile(base["goals_for"].to_numpy(float), (n_sims, 1))
    for f, (h, a) in enumerate(zip(fixtures["home_team"], fixtures["away_team"])):
        cell = rng.choice(grids.shape[1], n_sims, p=grids[f])
        hg, ag = cell // side, cell % side
        hi, ai = idx[h], idx[a]
        pts[:, hi] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        pts[:, ai] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        gd[:, hi] += hg - ag
        gd[:, ai] += ag - hg
        gf[:, hi] += hg
        gf[:, ai] += ag
    # rank by points, goal difference, goals scored, then random (head-to-head not modelled)
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + rng.random(pts.shape) * 0.5
    pos = (-key).argsort(1).argsort(1) + 1
    n = len(teams)
    out = pd.DataFrame({
        "team": teams,
        "current_points": base["points"].to_numpy(int), "played": base["played"].to_numpy(int),
        "remaining": (2 * (n - 1) - base["played"]).to_numpy(int),
        "expected_points": pts.mean(0), "points_p10": np.percentile(pts, 10, 0), "points_p90": np.percentile(pts, 90, 0),
        "expected_position": pos.mean(0),
        "p_title": (pos == 1).mean(0), "p_top4": (pos <= 4).mean(0), "p_relegation": (pos > n - relegated).mean(0),
        "p_playoff": ((pos > n - relegated - playoff) & (pos <= n - relegated)).mean(0),
    })
    position_dist = pd.DataFrame((pos[:, :, None] == np.arange(1, n + 1)).mean(0), index=teams,
                                 columns=[str(i) for i in range(1, n + 1)])
    return out.sort_values("expected_points", ascending=False).reset_index(drop=True), position_dist


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(quick=False, league="epl"):
    t0 = time.time()
    name, relegated, playoff = LEAGUES[league]
    out = out_dir(league)
    out.mkdir(parents=True, exist_ok=True)
    m, promoted_by_season = load_matches(matches_file(league))
    seasons = sorted(m["season"].unique())
    for s in seasons[1:]:     # 3 a season in the 20-club leagues; 2 or 3 where a play-off decides the last place
        assert 2 <= len(promoted_by_season[s]) <= 3, f"{s}: unexpected promoted teams {promoted_by_season[s]}"
        if not playoff:
            assert len(promoted_by_season[s]) == 3, f"{s}: expected 3 promoted teams, got {promoted_by_season[s]}"
    current = seasons[-1]
    print(f"{name}: {len(m)} played matches, {seasons[0]} -> {current} (last {m['date'].max().date()})")

    half_lives, ridges = ([240, 730], [3.0, 10.0]) if quick else (HALF_LIVES, RIDGE)
    val_seasons = VAL_SEASONS[-1:] if quick else VAL_SEASONS
    val_mask = m["season"].isin(val_seasons)
    grid = Parallel(n_jobs=-1)(delayed(_val_score)(m, val_mask, h, r) for h in half_lives for r in ridges)
    grid = pd.DataFrame(grid).sort_values("rps").reset_index(drop=True)
    best = grid.iloc[0]
    print("Validation grid (top 5 by RPS):")
    print(grid.head().to_string(index=False))
    hl, ridge = float(best["half_life_days"]), float(best["ridge"])

    test_mask = m["season"] >= TEST_FROM
    dc, pois = Parallel(n_jobs=2)(delayed(rolling_forecast)(m, test_mask, hl, ridge, rf) for rf in (True, False))
    k = outcome_index(dc)
    probs = {
        "dixon_coles": dc[["p_H", "p_D", "p_A"]].to_numpy(),
        "independent_poisson": pois[["p_H", "p_D", "p_A"]].to_numpy(),
        "base_rate": dc[["base_H", "base_D", "base_A"]].to_numpy(),
        "market_average_odds": dc[["market_H", "market_D", "market_A"]].to_numpy(),
    }
    has_odds = np.isfinite(probs["market_average_odds"]).all(1)   # every model is scored on the same matches
    if not has_odds.all():
        print(f"  {int((~has_odds).sum())} test match(es) without odds left out of every model's score")
        dc, pois, k = dc[has_odds].reset_index(drop=True), pois[has_odds].reset_index(drop=True), k[has_odds]
        probs = {mm: p[has_odds] for mm, p in probs.items()}
    overall = summarise(probs, k)
    by_season = {s: summarise({mm: p[(dc["season"] == s).to_numpy()] for mm, p in probs.items()},
                              k[(dc["season"] == s).to_numpy()], n_boot=500)
                 for s in sorted(dc["season"].unique())}
    dc["p_H_poisson"], dc["p_D_poisson"], dc["p_A_poisson"] = probs["independent_poisson"].T
    dc.to_csv(out / "test_predictions.csv", index=False)
    calibration_table(probs["dixon_coles"], k).assign(model="dixon_coles").pipe(
        lambda c: pd.concat([c, calibration_table(probs["market_average_odds"], k).assign(model="market_average_odds")])
    ).to_csv(out / "calibration.csv", index=False)

    print(f"\nTEST {TEST_FROM} -> {current}: {len(dc)} matches (half-life {hl:.0f} days, ridge {ridge:g})")
    for name, r in overall.items():
        ci = r.get("diff_vs_dixon_coles_ci95", {}).get("rps")
        extra = f"  RPS diff vs DC [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""
        print(f"  {name:22s} RPS {r['rps']:.4f}  log loss {r['log_loss']:.4f}  Brier {r['brier']:.4f}  "
              f"acc {r['accuracy']:.3f}{extra}")

    # ---- current ratings (all data up to the day after the last match) ----
    ref = m["date"].max() + pd.Timedelta(days=1)
    train = m[m["date"] >= ref - pd.Timedelta(days=WINDOW_DAYS)]
    cur_teams = sorted(set(m.loc[m["season"] == current, "home_team"]) | set(m.loc[m["season"] == current, "away_team"]))
    params = fit(train, sorted(set(train["home_team"]) | set(train["away_team"])), ref, np.log(2) / hl, ridge)
    promoted_now = promoted_by_season[current]
    ratings = pd.DataFrame({"team": cur_teams})
    ratings["promoted_this_season"] = ratings["team"].isin(promoted_now)
    ratings["attack"] = [params["att"][t] + params["prom_att"] * p for t, p in zip(ratings["team"], ratings["promoted_this_season"])]
    ratings["defence"] = [params["dfn"][t] + params["prom_def"] * p for t, p in zip(ratings["team"], ratings["promoted_this_season"])]
    ratings["net_rating"] = ratings["attack"] + ratings["defence"]
    # goals for / against per match against an average (rating 0) team, averaged over home and away
    ha = np.exp(params["home"] / 2)
    ratings["exp_goals_for_vs_avg"] = np.exp(params["base"] + ratings["attack"]) * ha
    ratings["exp_goals_against_vs_avg"] = np.exp(params["base"] - ratings["defence"]) * ha
    ratings = ratings.sort_values("net_rating", ascending=False).reset_index(drop=True)
    ratings.to_csv(out / "current_ratings.csv", index=False)

    table = current_table(m, current)
    fixtures, teams = remaining_fixtures(m, current, promoted_now)
    assert len(fixtures) == len(teams) * (len(teams) - 1) - int(table["played"].sum() / 2), "fixture count mismatch"
    sim, pos_dist = simulate_season(params, table, fixtures, teams, n_sims=2000 if quick else 20000,
                                    relegated=relegated, playoff=playoff)
    table.to_csv(out / "current_table.csv", index=False)
    sim.to_csv(out / "season_simulation.csv", index=False)
    pos_dist.to_csv(out / "position_distribution.csv")
    print(f"\n{current}: {int(table['played'].sum() / 2)} played, {len(fixtures)} remaining round-robin fixtures simulated")
    print(sim.head(6)[["team", "current_points", "expected_points", "p_title", "p_top4"]].to_string(index=False))

    with open(out / "params.json", "w", encoding="utf-8") as f:
        json.dump({**params, "promoted_current_season": promoted_now, "fitted_through": str(m["date"].max().date()),
                   "half_life_days": hl, "ridge": ridge, "season": current, "league": league}, f, indent=2)
    report = {
        "league": league, "league_name": name,
        "data": {"file": str(matches_file(league).relative_to(PROJECT_ROOT)), "matches": int(len(m)),
                 "first": str(m["date"].min().date()), "last": str(m["date"].max().date()),
                 "source": "football-data.co.uk (All Rights Reserved; local use only)",
                 "market": "average pre-match odds (odds_avg_*), overround removed by normalisation",
                 "mean_overround": float(m["overround"].mean())},
        "protocol": {"refit": "before every calendar week (Mon-Sun), earlier matches only",
                     "window_days": WINDOW_DAYS, "validation_seasons": val_seasons,
                     "test_seasons": sorted(dc["season"].unique().tolist()), "quick": quick},
        "validation_grid": grid.to_dict("records"),
        "selected": {"half_life_days": hl, "ridge": ridge},
        "test": {"n_matches": int(len(dc)), "n_without_odds_excluded": int((~has_odds).sum()),
                 "overall": overall, "by_season": by_season,
                 "mean_rho": float(dc["rho"].mean()), "mean_home_adv": float(dc["home_adv"].mean()),
                 "all_fits_converged": bool(dc["converged"].all())},
        "current": {"season": current, "played": int(table["played"].sum() / 2),
                    "remaining_fixtures": int(len(fixtures)), "promoted": promoted_now, "clubs": len(teams),
                    "relegated_places": relegated, "playoff_places": playoff,
                    "head_to_head_first": league in HEAD_TO_HEAD_FIRST,
                    "simulation_note": "ratings frozen at the last data date; remaining fixtures from the double "
                                       "round-robin (dates unknown); ties after points, goal difference and goals "
                                       "scored broken at random (head-to-head not modelled)"},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved to {out} ({report['runtime_seconds']} s)")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--league", default="epl", choices=list(LEAGUES))
    ap.add_argument("--all-leagues", action="store_true", help="every league whose results file exists")
    a = ap.parse_args()
    for lg in ([k for k in LEAGUES if matches_file(k).exists()] if a.all_leagues else [a.league]):
        run(quick=a.quick, league=lg)
        print()
