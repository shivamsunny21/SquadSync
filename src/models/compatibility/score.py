"""
Explainable EXPERIMENTAL compatibility score.

This is deliberately NOT a trained model: no supervised "compatibility"
ground truth exists in football event data, so the score is a transparent
combination of football-motivated components. Its weights are fixed a priori
(never tuned on test data). The score is then *validated* against held-out
joint-involvement outcomes in train_role_compat.py.

Components (each in [0, 1]):
  role_complementarity       provider -> receiver fit (creation/progression of one
                             player vs runner-proxy/threat of the other) minus
                             role redundancy. Profile-based: works for
                             hypothetical pairs.
  observed_interaction       ONLY for pairs with >= 90 shared minutes: chance-
                             creating combinations, progressive connections,
                             advanced receptions, joint xG-chain and joint
                             regains per 90 shared minutes (percentile vs the
                             team's other pairs), shrunk towards 0.5 when the
                             sample is small.
  attacking_contribution     mean attacking profile (creation, progression, threat)
  defensive_complementarity  defensive cover provided by the pair
  tactical_context           zone linkage: proximity of average on-ball
                             locations and staggered lines (supply angles)

Pass frequency between the pair is reported for context but is NOT a
component, so the score cannot collapse into "who passes most".
Player SIMILARITY (cosine of profiles) is likewise reported separately: similar
players are often redundant, not complementary.
"""

import math

import numpy as np
import pandas as pd

from src.models.compatibility.data import AXIS_NAMES, MIN_OBSERVED_SHARED

COMPONENTS = ["role_complementarity", "observed_interaction", "attacking_contribution",
              "defensive_complementarity", "tactical_context"]

OBJECTIVE_WEIGHTS = {
    "balanced": {"role_complementarity": 0.25, "observed_interaction": 0.25,
                 "attacking_contribution": 0.20, "defensive_complementarity": 0.15,
                 "tactical_context": 0.15},
    "chance_creation": {"role_complementarity": 0.35, "observed_interaction": 0.25,
                        "attacking_contribution": 0.25, "defensive_complementarity": 0.05,
                        "tactical_context": 0.10},
    "defensive_solidity": {"role_complementarity": 0.10, "observed_interaction": 0.20,
                           "attacking_contribution": 0.05, "defensive_complementarity": 0.45,
                           "tactical_context": 0.20},
}

OBSERVED_METRICS = ["chance_combos_p90", "progressive_between_p90", "advanced_receptions_p90",
                    "xg_chain_together_p90", "regains_together_p90"]


def observed_metrics(obs):
    """Per-90-shared-minute interaction metrics from InteractionData.pair_observed()."""
    sh = obs.get("shared_minutes", 0.0)
    if sh <= 0:
        return None
    g = lambda k: obs.get(f"{k}_uv", 0.0) + obs.get(f"{k}_vu", 0.0)
    f = 90.0 / sh
    return {
        "shared_minutes": sh,
        "matches_together": obs.get("matches_together", 0),
        "passes_between_p90": g("passes") * f,
        "chance_combos_p90": (g("key_passes") + g("through_balls")) * f,
        "xa_between_p90": g("xa") * f,
        "progressive_between_p90": g("progressive_passes") * f,
        "advanced_receptions_p90": (g("final_third_receptions") + g("box_receptions")) * f,
        "xg_chain_together_p90": obs.get("xg_chain_together", 0.0) * f,
        "regains_together_p90": obs.get("regains_together", 0.0) * f,
    }


class ObservedReference:
    """Distribution of observed metrics over a team's pairs (for percentiles)."""

    def __init__(self, rows):
        df = pd.DataFrame([r for r in rows if r and r["shared_minutes"] >= MIN_OBSERVED_SHARED])
        self.ref = {m: np.sort(df[m].to_numpy()) if len(df) else np.array([0.0]) for m in OBSERVED_METRICS}

    def pct(self, metric, value):
        ref = self.ref[metric]
        return float(np.searchsorted(ref, value, side="right") / max(1, len(ref)))


def _axes(p):
    return np.array([p[a] for a in AXIS_NAMES], dtype=float)


def provider(p):
    return 0.6 * p["creation"] + 0.4 * p["progression"]


def receiver(p):
    return 0.5 * p["runner_proxy"] + 0.5 * p["threat"]


def attacking(p):
    return (p["creation"] + p["progression"] + p["threat"]) / 3.0


def pair_components(pu, pv, obs_metrics, reference, xy_u=None, xy_v=None):
    """
    pu, pv: profile rows (Series) from InteractionData.profiles().
    obs_metrics: dict from observed_metrics() or None.
    Returns (components dict, details dict for explanations).
    """
    # --- role complementarity (geometric mean of supply and arrival) ---
    fit_uv = math.sqrt(max(0.0, provider(pu) * receiver(pv)))
    fit_vu = math.sqrt(max(0.0, provider(pv) * receiver(pu)))
    au, av = _axes(pu) - 0.5, _axes(pv) - 0.5
    cos = float(au @ av / (np.linalg.norm(au) * np.linalg.norm(av) + 1e-9))
    redundancy = (1 + cos) / 2
    role = 0.7 * max(fit_uv, fit_vu) + 0.3 * (1 - redundancy)

    # --- attacking / defensive ---
    attack = 0.5 * (attacking(pu) + attacking(pv))
    du, dv = pu["defending"], pv["defending"]
    defence = 0.6 * max(du, dv) + 0.4 * min(du, dv)

    # --- tactical context (zone linkage) ---
    xu = (pu["avg_x"], pu["avg_y"]) if xy_u is None else xy_u
    xv = (pv["avg_x"], pv["avg_y"]) if xy_v is None else xy_v
    dist = math.hypot(xu[0] - xv[0], xu[1] - xv[1])
    stagger = 1.0 if 5 <= abs(xu[0] - xv[0]) <= 35 else 0.5
    context = 0.7 * math.exp(-dist / 30.0) + 0.3 * stagger

    # --- observed interaction quality (observed pairs only) ---
    observed = None
    reliability = 0.0
    if obs_metrics and obs_metrics["shared_minutes"] >= MIN_OBSERVED_SHARED:
        q_attack = np.mean([reference.pct(m, obs_metrics[m]) for m in OBSERVED_METRICS[:4]])
        q_def = reference.pct("regains_together_p90", obs_metrics["regains_together_p90"])
        q = 0.8 * q_attack + 0.2 * q_def
        reliability = obs_metrics["shared_minutes"] / (obs_metrics["shared_minutes"] + 270.0)
        observed = reliability * q + (1 - reliability) * 0.5

    comps = {"role_complementarity": role, "observed_interaction": observed,
             "attacking_contribution": attack, "defensive_complementarity": defence,
             "tactical_context": context}
    details = {"fit_uv": fit_uv, "fit_vu": fit_vu, "redundancy": redundancy,
               "profile_cosine": cos, "zone_distance": dist, "reliability": reliability}
    return comps, details


def combine(comps, objective="balanced"):
    w = OBJECTIVE_WEIGHTS[objective]
    avail = {k: v for k, v in comps.items() if v is not None}
    total_w = sum(w[k] for k in avail)
    return sum(w[k] * v for k, v in avail.items()) / total_w


def explain(name_u, name_v, pu, pv, comps, details, obs_metrics):
    """Evidence-grounded sentences (no claims beyond the computed numbers)."""
    lines = []
    if details["fit_uv"] >= details["fit_vu"]:
        sup, rec, ps, pr = name_u, name_v, pu, pv
    else:
        sup, rec, ps, pr = name_v, name_u, pv, pu
    lines.append(
        f"Supply -> arrival fit: {sup} (creation {ps['creation']:.0%}, progression {ps['progression']:.0%} percentile) "
        f"-> {rec} (runner proxy {pr['runner_proxy']:.0%}, threat {pr['threat']:.0%})."
    )
    lines.append(
        f"Role redundancy {details['redundancy']:.2f} (1 = identical role profiles); "
        f"average on-ball zones {details['zone_distance']:.0f} yards apart."
    )
    if comps["observed_interaction"] is None:
        lines.append("HYPOTHETICAL: fewer than 90 shared minutes in the reference matches - "
                     "no observed interaction evidence; estimate uses profiles only.")
    else:
        m = obs_metrics
        lines.append(
            f"OBSERVED over {m['shared_minutes']:.0f} shared minutes ({m['matches_together']} matches): "
            f"{m['chance_combos_p90']:.2f} chance-creating combinations, {m['progressive_between_p90']:.2f} progressive passes, "
            f"{m['xg_chain_together_p90']:.2f} joint xG-chain and {m['regains_together_p90']:.2f} joint regains per 90 together "
            f"(evidence reliability {details['reliability']:.0%})."
        )
    lines.append("Runner proxy = receptions of through balls / progressive passes / in the box (event data, not tracking).")
    return lines
