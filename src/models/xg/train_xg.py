"""
Train and evaluate the neural xG model.

    python -m src.models.xg.train_xg

Data
  * training pool: StatsBomb Open Data men's competitions listed in
    src/config.py (XG_POOL_COMPETITIONS), non-penalty shots
  * split BY MATCH (GroupShuffleSplit): 70 % train / 15 % validation / 15 % test
  * external test: every shot of the selected primary dataset (default: Bayer
    Leverkusen's 2023/24 Bundesliga matches; src/config.py DATASETS). Its
    competition is removed from the pool, so it is never used for training

Models compared on identical shots
  * Logistic regression - distance + angle (classical baseline)
  * Logistic regression - all features
  * Gradient boosting (sklearn HistGradientBoosting, number of trees chosen
    on validation log loss) and the same model with isotonic calibration
    fitted on the validation shots (added 2026-12-06: the standard strong
    tabular baseline in the xG literature)
  * MLP (PyTorch, BCEWithLogitsLoss), 5 seeds
  * StatsBomb xG - external reference only (a commercial model, NOT an input)

Metrics: ROC-AUC, log loss, Brier score, expected calibration error (ECE),
calibration curve; 95 % bootstrap CI (resampling matches) on the external set.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from src.config import FIGURES_DIR, PRIMARY_LABEL, SEED, XG_DIR, ensure_dirs

EXTERNAL_NAME = PRIMARY_LABEL.split(" (")[0]   # e.g. 'Premier League 2015/16 - all 380 matches'
from src.data.validation import SCHEMAS, load_table, validate_frame
from src.models.gnn.gcn import set_seed
from src.models.xg.xg_model import BASELINE_FEATURES, XGMLP, XGPreprocessor, add_engineered


def paired_diff_ci(y, preds, groups, reference, n_boot=1000, seed=SEED):
    """95 % CI of (model - reference) for AUC and log loss, resampling whole matches (paired)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    out = {k: {"roc_auc": [], "log_loss": []} for k in preds if k != reference}
    for _ in range(n_boot):
        sample = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        ys = y[sample]
        if ys.min() == ys.max():
            continue
        ref = np.clip(preds[reference][sample], 1e-6, 1 - 1e-6)
        ref_auc, ref_ll = roc_auc_score(ys, ref), log_loss(ys, ref)
        for k in out:
            pp = np.clip(preds[k][sample], 1e-6, 1 - 1e-6)
            out[k]["roc_auc"].append(roc_auc_score(ys, pp) - ref_auc)
            out[k]["log_loss"].append(log_loss(ys, pp) - ref_ll)
    return {k: {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in d.items()}
            for k, d in out.items()}


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "mean_pred": float(p.mean()), "goal_rate": float(y.mean()), "n_shots": int(len(y))}


def bootstrap_ci(y, preds, groups, n_boot=1000, seed=SEED):
    """95 % CI by resampling whole matches."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    out = {k: {"roc_auc": [], "log_loss": [], "brier": []} for k in preds}
    for _ in range(n_boot):
        sample = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if y[sample].min() == y[sample].max():
            continue
        for k, p in preds.items():
            pp = np.clip(p[sample], 1e-6, 1 - 1e-6)
            out[k]["roc_auc"].append(roc_auc_score(y[sample], pp))
            out[k]["log_loss"].append(log_loss(y[sample], pp))
            out[k]["brier"].append(brier_score_loss(y[sample], pp))
    return {k: {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in d.items()}
            for k, d in out.items()}


def train_mlp(x_tr, y_tr, x_va, y_va, seed, epochs=200, patience=12, batch=512, lr=1e-3):
    set_seed(seed)
    model = XGMLP(x_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.as_tensor(np.array(x_tr)), torch.as_tensor(np.array(y_tr), dtype=torch.float32)
    xv, yv = torch.as_tensor(np.array(x_va)), torch.as_tensor(np.array(y_va), dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best = {"loss": np.inf, "epoch": 0, "state": None}
    hist = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for i in range(0, len(xt), batch):
            b = perm[i:i + batch]
            loss = loss_fn(model(xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(xv), yv).item()
        hist.append({"epoch": epoch, "train_loss": tot / len(xt), "val_loss": vloss})
        if vloss < best["loss"] - 1e-5:
            best = {"loss": vloss, "epoch": epoch, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    return model, pd.DataFrame(hist), best


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x))).numpy()


def permutation_importance(model, x, y, names, seed=SEED, repeats=3):
    rng = np.random.default_rng(seed)
    base = log_loss(y, np.clip(predict(model, x), 1e-6, 1 - 1e-6))
    out = []
    # group one-hot columns of the same categorical variable
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(n.split("=")[0], []).append(i)
    for gname, cols in groups.items():
        deltas = []
        for _ in range(repeats):
            xp = x.copy()
            perm = rng.permutation(len(x))
            xp[:, cols] = x[perm][:, cols]
            deltas.append(log_loss(y, np.clip(predict(model, xp), 1e-6, 1 - 1e-6)) - base)
        out.append({"feature": gname, "log_loss_increase": float(np.mean(deltas))})
    return pd.DataFrame(out).sort_values("log_loss_increase", ascending=False)


def run(n_seeds=5):
    """
    Single-threaded maths makes results bit-for-bit reproducible on any machine:
    multi-threaded BLAS sums floats in a thread-count-dependent order, and early
    stopping amplifies those tiny differences.
    """
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        return _run(n_seeds)


def _run(n_seeds=5):
    ensure_dirs()
    t0 = time.time()
    pool = validate_frame(pd.read_csv(load_path("xg_pool_shots.csv"), low_memory=False), "xg_pool_shots.csv",
                          required=SCHEMAS["shots.csv"])
    primary = load_table("shots.csv")

    penalty_rate = float(pool.loc[pool["shot_type"] == "Penalty", "goal"].mean())
    pool = pool[pool["shot_type"] != "Penalty"].reset_index(drop=True)
    ext = primary[primary["shot_type"] != "Penalty"].reset_index(drop=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, rest = next(gss.split(pool, groups=pool["match_id"]))
    rest_df = pool.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_rel, te_rel = next(gss2.split(rest_df, groups=rest_df["match_id"]))
    train, val, test = pool.iloc[tr_idx], rest_df.iloc[va_rel], rest_df.iloc[te_rel]
    assert not (set(train.match_id) & set(val.match_id) | set(train.match_id) & set(test.match_id)
                | set(val.match_id) & set(test.match_id)), "match leakage"
    print(f"Shots - train {len(train)} ({train.match_id.nunique()} matches), val {len(val)}, "
          f"test {len(test)}, external {EXTERNAL_NAME} {len(ext)}; penalty rate {penalty_rate:.3f}")

    pre = XGPreprocessor().fit(train)
    X = {k: pre.transform(d) for k, d in [("train", train), ("val", val), ("test", test), ("ext", ext)]}
    Y = {k: d["goal"].to_numpy() for k, d in [("train", train), ("val", val), ("test", test), ("ext", ext)]}

    # ---- logistic regression baselines ----
    base_idx = [pre.feature_names.index(f) for f in BASELINE_FEATURES]
    lr_base = LogisticRegression(max_iter=2000).fit(X["train"][:, base_idx], Y["train"])
    lr_full = LogisticRegression(max_iter=4000, C=1.0).fit(X["train"], Y["train"])

    # ---- gradient boosting: trees chosen on validation, then isotonic calibration on validation ----
    gbm_params = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                      early_stopping=False, random_state=SEED)
    probe_gbm = HistGradientBoostingClassifier(max_iter=600, **gbm_params).fit(X["train"], Y["train"])
    val_curve = [log_loss(Y["val"], np.clip(pp[:, 1], 1e-6, 1 - 1e-6))
                 for pp in probe_gbm.staged_predict_proba(X["val"])]
    gbm_iters = int(np.argmin(val_curve)) + 1
    gbm = HistGradientBoostingClassifier(max_iter=gbm_iters, **gbm_params).fit(X["train"], Y["train"])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(
        gbm.predict_proba(X["val"])[:, 1], Y["val"])
    print(f"  Gradient boosting: {gbm_iters} trees (validation log loss {min(val_curve):.4f})")

    # ---- MLP over seeds ----
    seed_rows, hists, models = [], [], []
    for i in range(n_seeds):
        model, hist, best = train_mlp(X["train"], Y["train"], X["val"], Y["val"], SEED + i)
        hist["seed"] = SEED + i
        hists.append(hist)
        models.append((best["loss"], model))
        row = {"seed": SEED + i, "best_epoch": best["epoch"], "val_log_loss": best["loss"]}
        for split in ("test", "ext"):
            for k, v in scores(Y[split], predict(model, X[split])).items():
                row[f"{split}_{k}"] = v
        seed_rows.append(row)
        print(f"  MLP seed {SEED + i}: best epoch {best['epoch']}, val loss {best['loss']:.4f}, "
              f"test AUC {row['test_roc_auc']:.4f}, external AUC {row['ext_roc_auc']:.4f}")
    seed_df = pd.DataFrame(seed_rows)
    deployed = min(models, key=lambda t: t[0])[1]  # chosen by VALIDATION loss

    def all_preds(split):
        return {
            "logreg_distance_angle": lr_base.predict_proba(X[split][:, base_idx])[:, 1],
            "logreg_all_features": lr_full.predict_proba(X[split])[:, 1],
            "gradient_boosting": gbm.predict_proba(X[split])[:, 1],
            "gradient_boosting_isotonic": iso.predict(gbm.predict_proba(X[split])[:, 1]),
            "mlp": predict(deployed, X[split]),
            "statsbomb_xg_reference": {"test": test, "ext": ext, "val": val}[split]["statsbomb_xg"].to_numpy(),
        }

    results = {}
    for split in ("val", "test", "ext"):
        preds = all_preds(split)
        results[split] = {k: scores(Y[split], p) for k, p in preds.items()}
    results["mlp_seed_summary"] = {
        m: {"mean": float(seed_df[m].mean()), "std": float(seed_df[m].std(ddof=0))}
        for m in seed_df.columns if m.startswith(("test_", "ext_"))
    }
    ext_preds = all_preds("ext")
    results["ext_bootstrap_ci95"] = bootstrap_ci(Y["ext"], ext_preds, ext["match_id"].to_numpy())
    results["ext_paired_diff_vs_logreg_ci95"] = paired_diff_ci(Y["ext"], ext_preds, ext["match_id"].to_numpy(),
                                                               reference="logreg_all_features")

    # ---- calibration curves & importance ----
    calib = {}
    for split in ("test", "ext"):
        calib[split] = {}
        for k, p in all_preds(split).items():
            frac, mean = calibration_curve(Y[split], p, n_bins=10, strategy="quantile")
            calib[split][k] = {"mean_predicted": mean.tolist(), "fraction_goals": frac.tolist()}
    importance = permutation_importance(deployed, X["test"], Y["test"], pre.feature_names)

    # ---- save artifacts ----
    torch.save({"state_dict": deployed.state_dict(), "config": deployed.config}, XG_DIR / "xg_mlp.pt")
    joblib.dump({"logreg_distance_angle": lr_base, "logreg_all_features": lr_full,
                 "baseline_feature_idx": base_idx}, XG_DIR / "xg_logreg.joblib")
    joblib.dump({"gradient_boosting": gbm, "isotonic": iso, "n_trees": gbm_iters}, XG_DIR / "xg_gbm.joblib")
    cfg = pre.to_dict()
    cfg["penalty_conversion_rate"] = penalty_rate
    with open(XG_DIR / "preprocessing.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    pd.concat(hists).to_csv(XG_DIR / "training_history.csv", index=False)
    seed_df.to_csv(XG_DIR / "mlp_seed_results.csv", index=False)
    importance.to_csv(XG_DIR / "permutation_importance.csv", index=False)

    # predictions for every primary-dataset shot (penalties = penalty rate)
    prim = primary.copy()
    is_pen = (prim["shot_type"] == "Penalty").to_numpy()
    xp = pre.transform(prim[~is_pen])
    prim.loc[~is_pen, "xg_mlp"] = predict(deployed, xp)
    prim.loc[~is_pen, "xg_logreg"] = lr_full.predict_proba(xp)[:, 1]
    prim.loc[~is_pen, "xg_logreg_distance_angle"] = lr_base.predict_proba(xp[:, base_idx])[:, 1]
    prim.loc[~is_pen, "xg_gbm"] = gbm.predict_proba(xp)[:, 1]
    prim.loc[~is_pen, "xg_gbm_isotonic"] = iso.predict(gbm.predict_proba(xp)[:, 1])
    prim.loc[is_pen, ["xg_mlp", "xg_logreg", "xg_logreg_distance_angle", "xg_gbm", "xg_gbm_isotonic"]] = penalty_rate
    prim.to_csv(XG_DIR / "primary_shot_predictions.csv", index=False)

    report = {
        "data": {"pool_competitions": sorted(pool["competition"].unique().tolist()),
                 "train_shots": int(len(train)), "val_shots": int(len(val)), "test_shots": int(len(test)),
                 "external_shots": int(len(ext)), "train_matches": int(train.match_id.nunique()),
                 "external": PRIMARY_LABEL + " - both teams, non-penalty",
                 "penalty_conversion_rate": penalty_rate},
        "features": pre.feature_names,
        "deployed_seed_selected_by": "lowest validation log loss",
        "gradient_boosting": {"trees": gbm_iters, **{k: v for k, v in gbm_params.items() if k != "random_state"},
                              "calibration": "isotonic regression fitted on validation shots"},
        "results": results,
        "calibration": calib,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(XG_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    save_figures(pd.concat(hists), calib, ext_preds, Y["ext"])

    print(f"\n{'model':<26}{'split':<6}{'AUC':>8}{'LogLoss':>9}{'Brier':>8}{'ECE':>7}")
    for split in ("test", "ext"):
        for k, r in results[split].items():
            print(f"{k:<26}{split:<6}{r['roc_auc']:>8.4f}{r['log_loss']:>9.4f}{r['brier']:>8.4f}{r['ece']:>7.4f}")
    print("\nTop permutation importances:\n", importance.head(8).to_string(index=False))
    print(f"Saved artifacts to {XG_DIR} ({report['runtime_seconds']} s)")
    return report


def load_path(name):
    from src.config import PROCESSED_DIR
    path = PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m src.data.build_event_tables`.")
    return path


def save_figures(hist, calib, ext_preds, y_ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for seed, h in hist.groupby("seed"):
        axes[0].plot(h["epoch"], h["train_loss"], color="tab:blue", alpha=0.5)
        axes[0].plot(h["epoch"], h["val_loss"], color="tab:orange", alpha=0.5)
    axes[0].set(title="MLP loss (blue = train, orange = validation)", xlabel="epoch", ylabel="BCE")
    for k, c in calib["ext"].items():
        axes[1].plot(c["mean_predicted"], c["fraction_goals"], marker="o", label=k)
    axes[1].plot([0, 1], [0, 1], "k:")
    axes[1].set(title=f"Calibration - {EXTERNAL_NAME} (external)", xlabel="predicted", ylabel="observed goal rate")
    axes[1].legend(fontsize=8)
    p = ext_preds["mlp"]
    axes[2].hist(p[y_ext == 0], bins=40, alpha=0.6, label="no goal", density=True)
    axes[2].hist(p[y_ext == 1], bins=40, alpha=0.6, label="goal", density=True)
    axes[2].set(title="MLP predicted probability by outcome", xlabel="xG")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "xg_evaluation.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    run(args.seeds)
