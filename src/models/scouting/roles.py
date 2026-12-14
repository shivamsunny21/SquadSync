"""
Role classifier: can a player's role be read from his style fingerprint alone? (added 2026-12-14)

    python -m src.models.scouting.roles        # after src.models.scouting.fingerprint

Label: the position a player played most minutes in (StatsBomb lineups), outfield only, wing-backs merged
into full-backs: CB, FB, DM, CM, AM, WM, W, ST. Features: the standardised fingerprint (volume, pitch zones,
style; see fingerprint.py). Evaluation keeps players apart: 5-fold GroupKFold by player, so no player is
ever scored by a model that saw him (players who appear in two leagues stay in one fold). Every player's
role probabilities shown in the dashboard are these out-of-fold predictions.

Baselines: the majority class, and a location-only model (mean touch height, distance of the mean touch
from the centre line of the pitch's width, mean height of defensive actions) — does the fingerprint know
more than where a player usually is? 95 % CIs from 500 bootstrap resamples of players.

Outputs: artifacts/cross_league/scouting/roles.json, role_probs.parquet
"""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.models.scouting.fingerprint import OUT_DIR

ROLES = ["CB", "FB", "DM", "CM", "AM", "WM", "W", "ST"]
ROLE_LABELS = {"CB": "centre-back", "FB": "full-back / wing-back", "DM": "defensive midfielder",
               "CM": "central midfielder", "AM": "attacking midfielder", "WM": "wide midfielder", "W": "winger",
               "ST": "striker"}
N_BOOT = 500


def load():
    p = pd.read_parquet(OUT_DIR / "profiles.parquet")
    p = p[p["group"] != "GK"].copy()
    p["role"] = p["position"].replace({"WB": "FB"})
    p = p[p["role"].isin(ROLES)].reset_index(drop=True)
    p["wideness"] = (p["touch_y"] - 40).abs()
    return p


def models():
    return {
        "majority": None,
        "location_only": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "fingerprint_logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
        "fingerprint_boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                               l2_regularization=1.0, random_state=SEED),
    }


def out_of_fold(p, name, model, feats, folds):
    y = p["role"].to_numpy()
    probs = np.zeros((len(p), len(ROLES)))
    for tr, te in folds:
        if model is None:
            freq = pd.Series(y[tr]).value_counts(normalize=True).reindex(ROLES, fill_value=0).to_numpy()
            probs[te] = freq
            continue
        m = model.fit(p.loc[tr, feats].to_numpy(), y[tr])
        pr = m.predict_proba(p.loc[te, feats].to_numpy())
        cols = list(m.classes_) if not hasattr(m, "steps") else list(m.steps[-1][1].classes_)
        probs[te] = pd.DataFrame(pr, columns=cols).reindex(columns=ROLES, fill_value=0).to_numpy()
    return probs


def scores(y, probs):
    pred = np.array(ROLES)[probs.argmax(1)]
    clipped = np.clip(probs, 1e-6, 1)
    clipped = clipped / clipped.sum(1, keepdims=True)
    true = clipped[np.arange(len(y)), [ROLES.index(r) for r in y]]     # columns are in ROLES order, not sorted
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro",
                                                                                     labels=ROLES, zero_division=0)),
            "log_loss": float(-np.mean(np.log(true)))}


def main():
    rng = np.random.default_rng(SEED)
    p = load()
    z = [c for c in p.columns if c.startswith("z_")]
    loc = ["touch_x", "wideness", "def_x"]
    p[loc] = p[loc].fillna(p[loc].mean())
    feats = {"majority": [], "location_only": loc, "fingerprint_logistic": z, "fingerprint_boosting": z}
    folds = list(GroupKFold(n_splits=5).split(p, groups=p["player_id"]))
    y = p["role"].to_numpy()
    oof = {name: out_of_fold(p, name, m, feats[name], folds) for name, m in models().items()}
    res = {"n_players": int(len(p)), "roles": ROLES, "role_labels": ROLE_LABELS,
           "class_counts": p["role"].value_counts().reindex(ROLES).astype(int).to_dict(),
           "evaluation": "5-fold GroupKFold by player (out-of-fold predictions); 95 % CIs from "
                         f"{N_BOOT} bootstrap resamples of players, seed {SEED}", "models": {}}
    boot_idx = [rng.integers(0, len(p), len(p)) for _ in range(N_BOOT)]
    for name, pr in oof.items():
        point = scores(y, pr)
        bs = np.array([[scores(y[i], pr[i])[k] for k in ("accuracy", "macro_f1")] for i in boot_idx])
        res["models"][name] = {**point, "accuracy_ci95": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
                               "macro_f1_ci95": np.percentile(bs[:, 1], [2.5, 97.5]).tolist(),
                               "features": len(feats[name])}
        print(f"  {name:<22} accuracy {point['accuracy']:.3f}  macro-F1 {point['macro_f1']:.3f}  "
              f"log loss {point['log_loss']:.3f}")
    best = max(("fingerprint_logistic", "fingerprint_boosting"), key=lambda k: res["models"][k]["macro_f1"])
    diff = []
    for i in boot_idx:
        a = scores(y[i], oof[best][i]); b = scores(y[i], oof["location_only"][i])  # noqa: E702
        diff.append([a["accuracy"] - b["accuracy"], a["macro_f1"] - b["macro_f1"]])
    diff = np.array(diff)
    res["best"] = best
    res["best_minus_location"] = {"accuracy": float(res["models"][best]["accuracy"]
                                                    - res["models"]["location_only"]["accuracy"]),
                                  "accuracy_ci95": np.percentile(diff[:, 0], [2.5, 97.5]).tolist(),
                                  "macro_f1": float(res["models"][best]["macro_f1"]
                                                    - res["models"]["location_only"]["macro_f1"]),
                                  "macro_f1_ci95": np.percentile(diff[:, 1], [2.5, 97.5]).tolist()}
    pred = np.array(ROLES)[oof[best].argmax(1)]
    res["confusion"] = {"labels": ROLES, "matrix": confusion_matrix(y, pred, labels=ROLES).tolist()}
    res["per_role_f1"] = dict(zip(ROLES, f1_score(y, pred, labels=ROLES, average=None, zero_division=0).round(4)
                                  .tolist()))
    d = res["best_minus_location"]
    print(f"  best = {best}; minus location-only: accuracy {d['accuracy']:+.3f} {np.round(d['accuracy_ci95'], 3).tolist()}"
          f", macro-F1 {d['macro_f1']:+.3f} {np.round(d['macro_f1_ci95'], 3).tolist()}")
    print("  per-role F1:", res["per_role_f1"])
    out = p[["league_key", "player_id", "role"]].copy()
    for j, r in enumerate(ROLES):
        out[f"p_{r}"] = oof[best][:, j].astype("float32")
    out["predicted"] = pred
    out.to_parquet(OUT_DIR / "role_probs.parquet", index=False)
    with open(OUT_DIR / "roles.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved roles.json and role_probs.parquet ({len(out)} players)")


if __name__ == "__main__":
    main()
