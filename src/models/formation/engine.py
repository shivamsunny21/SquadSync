"""
Formation Intelligence Engine - TRANSPARENT RULE-BASED RANKING.

There are no legitimate supervised labels for "formation X is best for squad
Y against opponent Z" in this data (34 matches, formations confounded with
opponent strength, injuries, game state ...). This engine is therefore NOT a
trained neural network. It ranks candidate formations with explicit,
documented rules over real data:

  1. Player-role fit (40 %)   - optimal assignment (Hungarian algorithm) of the
                                selected squad to formation slots using real
                                StatsBomb position minutes + event-derived
                                role profiles (src/models/compatibility/data.py)
  2. Objective alignment (25 %) - structural properties of the formation
                                (derived from its slots) vs the chosen objective
  3. Opponent context (20 %)  - opponent tendencies measured from event data,
                                relative to the other opponents in the dataset
  4. Observed usage (15 %)    - minutes the team actually spent in the formation
                                family and the xG for/against per 90 there
                                (descriptive, small samples)

Uncertainty: Monte-Carlo perturbation of the four weights (Dirichlet) gives a
score interval and the probability that each formation ranks first.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.data.event_tables import POSITION_INFO

# ---------------------------------------------------------------------------
# Formation templates (x: 0 own goal -> 120 opponent goal, y: 0 = left touchline)
# ---------------------------------------------------------------------------
FORMATIONS = {
    "4-3-3": [("GK", "GK", 5, 40), ("RB", "FB", 32, 70), ("RCB", "CB", 25, 50), ("LCB", "CB", 25, 30),
              ("LB", "FB", 32, 10), ("CDM", "DM", 45, 40), ("RCM", "CM", 60, 55), ("LCM", "CM", 60, 25),
              ("RW", "W", 88, 68), ("ST", "ST", 98, 40), ("LW", "W", 88, 12)],
    "4-2-3-1": [("GK", "GK", 5, 40), ("RB", "FB", 32, 70), ("RCB", "CB", 25, 50), ("LCB", "CB", 25, 30),
                ("LB", "FB", 32, 10), ("RDM", "DM", 45, 50), ("LDM", "DM", 45, 30), ("RAM", "W", 78, 66),
                ("CAM", "AM", 76, 40), ("LAM", "W", 78, 14), ("ST", "ST", 98, 40)],
    "4-4-2": [("GK", "GK", 5, 40), ("RB", "FB", 32, 70), ("RCB", "CB", 25, 50), ("LCB", "CB", 25, 30),
              ("LB", "FB", 32, 10), ("RM", "WM", 65, 70), ("RCM", "CM", 55, 50), ("LCM", "CM", 55, 30),
              ("LM", "WM", 65, 10), ("RCF", "ST", 95, 48), ("LCF", "ST", 95, 32)],
    "3-5-2": [("GK", "GK", 5, 40), ("RCB", "CB", 25, 58), ("CB", "CB", 22, 40), ("LCB", "CB", 25, 22),
              ("RWB", "WB", 55, 72), ("CDM", "DM", 45, 40), ("RCM", "CM", 60, 52), ("LCM", "CM", 60, 28),
              ("LWB", "WB", 55, 8), ("RCF", "ST", 95, 48), ("LCF", "ST", 95, 32)],
    "3-4-3": [("GK", "GK", 5, 40), ("RCB", "CB", 25, 58), ("CB", "CB", 22, 40), ("LCB", "CB", 25, 22),
              ("RWB", "WB", 55, 72), ("RCM", "DM", 50, 50), ("LCM", "DM", 50, 30), ("LWB", "WB", 55, 8),
              ("RW", "W", 84, 62), ("ST", "ST", 98, 40), ("LW", "W", 84, 18)],
}

# StatsBomb formation codes -> candidate family (closest structural match).
FAMILY = {
    "433": "4-3-3", "4141": "4-3-3", "4321": "4-3-3", "451": "4-3-3",
    "4231": "4-2-3-1", "4411": "4-2-3-1",
    "442": "4-4-2", "41212": "4-4-2", "4222": "4-4-2", "4132": "4-4-2", "4312": "4-4-2",
    "352": "3-5-2", "3511": "3-5-2", "3412": "3-5-2", "3142": "3-5-2", "31312": "3-5-2", "3232": "3-5-2",
    "343": "3-4-3", "3421": "3-4-3", "3241": "3-4-3", "3331": "3-4-3",
}

# Position-group -> slot-role compatibility (football domain prior).
ROLE_COMPAT = {
    "GK": {"GK": 1.0},
    "CB": {"CB": 1.0, "DM": 0.6, "FB": 0.5},
    "FB": {"FB": 1.0, "WB": 0.85, "CB": 0.5, "WM": 0.5},
    "WB": {"WB": 1.0, "FB": 0.85, "WM": 0.75, "W": 0.6},
    "DM": {"DM": 1.0, "CM": 0.85, "CB": 0.5},
    "CM": {"CM": 1.0, "DM": 0.85, "AM": 0.75, "WM": 0.5},
    "AM": {"AM": 1.0, "W": 0.8, "CM": 0.7, "ST": 0.5},
    "W": {"W": 1.0, "AM": 0.8, "WM": 0.85, "WB": 0.5, "ST": 0.6},
    "WM": {"WM": 1.0, "W": 0.85, "WB": 0.7, "FB": 0.5, "AM": 0.6},
    "ST": {"ST": 1.0, "AM": 0.5, "W": 0.5},
}

# Event-derived role-axis emphasis per slot role (profile fit).
ROLE_PROFILE = {
    "GK": {},
    "CB": {"defending": 0.5, "retention": 0.3, "progression": 0.2},
    "FB": {"defending": 0.35, "progression": 0.35, "creation": 0.15, "retention": 0.15},
    "WB": {"progression": 0.35, "creation": 0.25, "runner_proxy": 0.2, "defending": 0.2},
    "DM": {"retention": 0.35, "defending": 0.35, "progression": 0.3},
    "CM": {"retention": 0.3, "progression": 0.3, "creation": 0.2, "defending": 0.2},
    "AM": {"creation": 0.45, "progression": 0.3, "threat": 0.25},
    "W": {"creation": 0.3, "threat": 0.3, "runner_proxy": 0.2, "progression": 0.2},
    "WM": {"progression": 0.3, "creation": 0.3, "defending": 0.2, "runner_proxy": 0.2},
    "ST": {"threat": 0.5, "runner_proxy": 0.3, "creation": 0.2},
}

OBJECTIVES = {
    "Balanced": {"width": 0.2, "central_control": 0.2, "rest_defence": 0.2, "front_press": 0.2, "box_presence": 0.2},
    "Possession & build-up": {"central_control": 0.5, "rest_defence": 0.2, "width": 0.2, "front_press": 0.1},
    "High press": {"front_press": 0.5, "central_control": 0.3, "width": 0.2},
    "Counter-attack": {"box_presence": 0.35, "rest_defence": 0.35, "width": 0.3},
    "Wide attacking play": {"width": 0.6, "box_presence": 0.3, "front_press": 0.1},
    "Defensive solidity": {"rest_defence": 0.6, "central_control": 0.25, "width": 0.15},
}

WEIGHTS = {"player_role_fit": 0.40, "objective_alignment": 0.25, "opponent_context": 0.20, "observed_usage": 0.15}


def slot_side(label):
    if label.startswith("R"):
        return "R"
    if label.startswith("L"):
        return "L"
    return "C"


def position_side(position):
    if position.startswith("Right"):
        return "R"
    if position.startswith("Left"):
        return "L"
    return "C"


def formation_properties(name):
    roles = [r for _, r, _, _ in FORMATIONS[name]]
    c = {r: roles.count(r) for r in set(roles)}
    g = lambda k: c.get(k, 0)
    raw = {
        "width": g("W") + g("WB") + g("WM") + 0.5 * g("FB"),
        "central_control": g("DM") + g("CM") + g("AM"),
        "rest_defence": g("CB") + 0.5 * g("FB") + 0.5 * g("DM") + 0.3 * g("WB"),
        "front_press": g("ST") + g("W") + 0.5 * g("AM") + 0.3 * g("WM"),
        "box_presence": g("ST") + 0.5 * g("W") + 0.3 * g("AM"),
    }
    return raw


def _normalised_properties():
    props = pd.DataFrame({f: formation_properties(f) for f in FORMATIONS}).T
    # ratio to the best candidate (min-max would turn 2 vs 3 midfielders into 0 vs 1)
    return props / props.max().replace(0, 1)


PROPS = _normalised_properties()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass
class SquadPlayer:
    player_id: int
    player: str
    minutes: float
    position_minutes: dict   # StatsBomb position -> minutes
    axes: dict               # role axis percentiles


def build_squad(appearances, profiles, team, min_minutes=270.0):
    apps = appearances[appearances["team"] == team]
    pm = apps.groupby(["player_id", "position"])["minutes"].sum()
    total = apps.groupby("player_id")["minutes"].sum()
    squad = []
    for pid, mins in total.items():
        if mins < min_minutes:
            continue
        axes = {a: float(profiles.loc[pid, a]) if pid in profiles.index else 0.5
                for a in ["creation", "progression", "threat", "runner_proxy", "retention", "defending"]}
        squad.append(SquadPlayer(int(pid), apps.loc[apps["player_id"] == pid, "player"].iloc[0], float(mins),
                                 pm.loc[pid].to_dict(), axes))
    return sorted(squad, key=lambda p: -p.minutes)


def player_slot_fit(p, slot_label, slot_role):
    """Returns (fit, experience_fit, profile_fit, best_position, minutes_in_best)."""
    side = slot_side(slot_label)
    best, best_pos, best_min = 0.0, None, 0.0
    for pos, mins in p.position_minutes.items():
        if mins < 45:
            continue
        group = POSITION_INFO.get(pos, ("MID",))[0]
        compat = ROLE_COMPAT.get(group, {}).get(slot_role, 0.0)
        ps = position_side(pos)
        side_f = 1.0 if (ps == side or slot_role in ("GK",)) else (0.92 if "C" in (ps, side) else 0.85)
        confidence = min(1.0, (mins / 450.0) ** 0.5)
        val = compat * side_f * (0.6 + 0.4 * confidence)
        if val > best:
            best, best_pos, best_min = val, pos, mins
    weights = ROLE_PROFILE.get(slot_role, {})
    profile = sum(w * p.axes.get(a, 0.5) for a, w in weights.items()) if weights else best
    if slot_role == "GK":
        fit = best
    else:
        fit = 0.65 * best + 0.35 * profile if best > 0 else 0.25 * profile
    return fit, best, profile, best_pos, best_min


def assign(squad, formation):
    slots = FORMATIONS[formation]
    fit = np.zeros((len(squad), len(slots)))
    info = {}
    for i, p in enumerate(squad):
        for j, (label, role, _, _) in enumerate(slots):
            f, e, pr, bp, bm = player_slot_fit(p, label, role)
            fit[i, j] = f
            info[(i, j)] = (e, pr, bp, bm)
    rows, cols = linear_sum_assignment(-fit)
    out = []
    for i, j in zip(rows, cols):
        label, role, x, y = slots[j]
        e, pr, bp, bm = info[(i, j)]
        out.append({"slot": label, "role": role, "x": x, "y": y, "player": squad[i].player,
                    "player_id": squad[i].player_id, "fit": fit[i, j], "experience_fit": e,
                    "profile_fit": pr, "natural_position": bp, "minutes_in_position": bm})
    order = {s[0]: k for k, s in enumerate(slots)}
    return sorted(out, key=lambda r: order[r["slot"]])


def opponent_tendencies(team_stats, opponent, squad_team):
    """Opponent indicators as percentiles among all teams that faced the same squad team."""
    peers = team_stats[team_stats["team"] != squad_team].groupby("team").mean(numeric_only=True)
    cols = ["pass_share", "ppda", "wide_final_third_share", "counter_shots", "long_pass_share",
            "high_press_share", "xg", "crosses", "defensive_line_height"]
    if opponent not in peers.index:
        return None
    out = {}
    for c in cols:
        vals = peers[c].dropna()
        v = peers.loc[opponent, c]
        out[c] = {"value": float(v), "percentile": float((vals < v).mean() + 0.5 * (vals == v).mean())}
    out["_n_matches"] = int((team_stats["team"] == opponent).sum())
    return out


def opponent_rules(tend):
    """Transparent rules: (description, property preferences)."""
    if tend is None:
        return []
    rules = []
    t = lambda k: tend[k]["percentile"]
    if t("wide_final_third_share") >= 0.65:
        rules.append((f"Opponent attacks wide ({tend['wide_final_third_share']['value']:.0f}% of final-third passes "
                      f"into wide channels, {t('wide_final_third_share'):.0%} pct) -> value width / wide cover",
                      {"width": 1.0}))
    if t("pass_share") >= 0.65:
        rules.append((f"Opponent keeps the ball ({tend['pass_share']['value']:.0f}% pass share, {t('pass_share'):.0%} pct) "
                      f"-> value pressing front line and central control", {"front_press": 0.6, "central_control": 0.4}))
    if tend["ppda"]["value"] == tend["ppda"]["value"] and t("ppda") <= 0.35:
        rules.append((f"Opponent presses aggressively (PPDA {tend['ppda']['value']:.1f}, {t('ppda'):.0%} pct) "
                      f"-> value extra central build-up options and rest defence", {"central_control": 0.5, "rest_defence": 0.5}))
    if t("counter_shots") >= 0.65:
        rules.append((f"Opponent creates shots from counters ({tend['counter_shots']['value']:.1f} per match, "
                      f"{t('counter_shots'):.0%} pct) -> value rest defence", {"rest_defence": 1.0}))
    if t("long_pass_share") >= 0.65:
        rules.append((f"Opponent plays long ({tend['long_pass_share']['value']:.0f}% long passes, {t('long_pass_share'):.0%} pct) "
                      f"-> value a deeper, aerial-secure back line", {"rest_defence": 1.0}))
    if t("defensive_line_height") <= 0.35:
        rules.append((f"Opponent defends deep (avg defensive action at x={tend['defensive_line_height']['value']:.0f}, "
                      f"{t('defensive_line_height'):.0%} pct) -> value width and box presence to break a low block",
                      {"width": 0.5, "box_presence": 0.5}))
    return rules


def observed_usage(formations, shots, team):
    """Minutes and xG for/against per 90 for each candidate family (descriptive)."""
    f = formations.copy()
    f["family"] = f["formation"].astype(str).map(FAMILY).fillna("other")
    team_f = f[f["team"] == team]
    total = team_f["minutes"].sum()
    out = {}
    for fam in FORMATIONS:
        rows = team_f[team_f["family"] == fam]
        mins = rows["minutes"].sum()
        xg_for = xg_against = 0.0
        for r in rows.itertuples():
            s = shots[(shots["match_id"] == r.match_id) & (shots["elapsed"] >= r.start) & (shots["elapsed"] < r.end)]
            xg_for += s.loc[s["team"] == team, "statsbomb_xg"].sum()
            xg_against += s.loc[s["team"] != team, "statsbomb_xg"].sum()
        out[fam] = {"minutes": float(mins), "share": float(mins / total) if total else 0.0,
                    "matches": int(rows["match_id"].nunique()),
                    "xg_for_p90": float(90 * xg_for / mins) if mins else None,
                    "xg_against_p90": float(90 * xg_against / mins) if mins else None}
    return out


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_formations(squad, objective, tendencies, usage, n_mc=1000, seed=42):
    rules = opponent_rules(tendencies)
    results = {}
    for fam in FORMATIONS:
        xi = assign(squad, fam)
        fits = np.array([r["fit"] for r in xi])
        role_fit = float(fits.mean())
        obj_w = OBJECTIVES[objective]
        alignment = float(sum(w * PROPS.loc[fam, k] for k, w in obj_w.items()) / sum(obj_w.values()))
        if rules:
            opp = float(np.mean([sum(w * PROPS.loc[fam, k] for k, w in pref.items()) / sum(pref.values())
                                 for _, pref in rules]))
        else:
            opp = 0.5
        u = usage.get(fam, {"share": 0.0})
        usage_score = float(min(1.0, 0.3 + 0.7 * np.sqrt(u["share"]))) if u["share"] > 0 else 0.3
        comps = {"player_role_fit": role_fit, "objective_alignment": alignment,
                 "opponent_context": opp, "observed_usage": usage_score}
        score = 100 * sum(WEIGHTS[k] * v for k, v in comps.items())
        results[fam] = {"score": score, "components": comps, "xi": xi}

    # ---- Monte-Carlo weight sensitivity ----
    rng = np.random.default_rng(seed)
    keys = list(WEIGHTS)
    alpha = np.array([WEIGHTS[k] for k in keys]) * 20
    comp_mat = np.array([[results[f]["components"][k] for k in keys] for f in FORMATIONS])
    w = rng.dirichlet(alpha, size=n_mc)
    sims = 100 * w @ comp_mat.T  # [n_mc, F]
    wins = np.bincount(sims.argmax(axis=1), minlength=len(FORMATIONS)) / n_mc
    for k, fam in enumerate(FORMATIONS):
        results[fam]["p_top"] = float(wins[k])
        results[fam]["score_interval"] = [float(np.percentile(sims[:, k], 5)), float(np.percentile(sims[:, k], 95))]
        results[fam]["evidence"], results[fam]["weaknesses"] = _narrative(fam, results[fam], objective, rules, usage)
        results[fam]["confidence"] = _confidence(results[fam], tendencies, usage.get(fam, {}))
    ranking = sorted(results, key=lambda f: -results[f]["score"])
    return ranking, results, rules


def _narrative(fam, res, objective, rules, usage):
    ev, wk = [], []
    xi = res["xi"]
    natural = [r for r in xi if r["experience_fit"] >= 0.85]
    ev.append(f"{len(natural)}/11 slots filled by players with natural experience in that role "
              f"(mean player-role fit {res['components']['player_role_fit']:.2f}).")
    best = max(xi, key=lambda r: r["fit"])
    ev.append(f"Best individual fit: {best['player']} at {best['slot']} ({best['fit']:.2f}; "
              f"{best['minutes_in_position']:.0f} min as {best['natural_position']}).")
    props = PROPS.loc[fam]
    top_prop = props.idxmax()
    ev.append(f"Structural strength: {top_prop.replace('_', ' ')} ({props[top_prop]:.2f} of max among candidates); "
              f"alignment with '{objective}' = {res['components']['objective_alignment']:.2f}.")
    u = usage.get(fam, {})
    if u.get("minutes", 0) > 0:
        ev.append(f"Observed: {u['minutes']:.0f} min in this family across {u['matches']} matches; "
                  f"xG for {u['xg_for_p90']:.2f} / against {u['xg_against_p90']:.2f} per 90 (descriptive, confounded by opponents).")
    else:
        wk.append("Never used by this team in the dataset - no observed evidence for this structure.")
    for r in sorted(xi, key=lambda r: r["fit"])[:2]:
        if r["fit"] < 0.6:
            wk.append(f"Weak slot {r['slot']} ({r['role']}): best available {r['player']} fit {r['fit']:.2f}"
                      + (f" (usually {r['natural_position']})." if r["natural_position"] else " (no experience in a related role)."))
    low_prop = props.idxmin()
    wk.append(f"Structural trade-off: lowest {low_prop.replace('_', ' ')} among the candidates ({props[low_prop]:.2f}).")
    for desc, pref in rules:
        val = sum(w * props[k] for k, w in pref.items()) / sum(pref.values())
        (ev if val >= 0.6 else wk).append(("Opponent rule satisfied: " if val >= 0.6 else "Opponent rule poorly met: ") + desc)
    return ev, wk


def _confidence(res, tend, usage):
    natural_share = np.mean([r["experience_fit"] >= 0.85 for r in res["xi"]])
    width = res["score_interval"][1] - res["score_interval"][0]
    score = 0.4 * natural_share + 0.3 * min(1.0, usage.get("minutes", 0) / 900) + 0.3 * (1 - min(1.0, width / 15))
    level = "High" if score >= 0.7 else "Medium" if score >= 0.45 else "Low"
    notes = [f"{natural_share:.0%} of slots have natural-role experience",
             f"{usage.get('minutes', 0):.0f} observed minutes in this family",
             f"weight-sensitivity interval {res['score_interval'][0]:.1f}-{res['score_interval'][1]:.1f}",
             f"ranks first in {res['p_top']:.0%} of weight perturbations"]
    if tend is not None:
        n = tend["_n_matches"]
        notes.append(f"opponent profile from {n} matches" + (" (very few: weak evidence)" if n < 5 else ""))
    return {"level": level, "value": float(score), "notes": notes}
