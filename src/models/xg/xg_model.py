"""
Neural expected-goals (xG) model: preprocessing, MLP and inference.

Model: input -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(1) = logit
       probability = sigmoid(logit); trained with BCEWithLogitsLoss.

Only pre-shot information is used (see src/features/shot_features.py).
StatsBomb's own xG is never an input; it is used only as an external
reference benchmark. Penalties are excluded from the model and assigned the
empirical penalty conversion rate of the training set.
"""

import json

import joblib

import numpy as np
import pandas as pd
import torch
from torch import nn

NUMERIC = [
    "distance", "log_distance", "angle", "y_offset",
    "first_time", "one_on_one", "open_goal", "aerial_won", "follows_dribble", "under_pressure",
    "assisted", "assist_cross", "assist_through_ball", "assist_cut_back", "assist_high", "assist_set_piece",
    "ff_available", "n_def_in_cone", "n_att_in_cone", "gk_in_cone", "gk_dist_to_goal",
    "gk_dist_to_shooter", "nearest_def_dist", "n_def_within_5", "gk_missing",
]
CATEGORICAL = {
    "body_part": ["Foot", "Head", "Other"],
    "technique": ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick", "Diving Header", "Backheel"],
    "shot_type": ["Open Play", "Free Kick", "Corner"],
    "play_pattern": ["Regular Play", "From Free Kick", "From Throw In", "From Corner", "From Counter",
                     "From Goal Kick", "From Keeper", "Other", "From Kick Off"],
}
BASELINE_FEATURES = ["distance", "log_distance", "angle"]
FF_COLUMNS = ["n_def_in_cone", "n_att_in_cone", "gk_in_cone", "gk_dist_to_goal",
              "gk_dist_to_shooter", "nearest_def_dist", "n_def_within_5"]


def add_engineered(df):
    df = df.copy()
    df["log_distance"] = np.log1p(df["distance"])
    df["y_offset"] = (df["y"] - 40.0).abs()
    df["gk_missing"] = df["gk_dist_to_goal"].isna().astype(int)
    df["body_part"] = df["body_part"].replace({"Right Foot": "Foot", "Left Foot": "Foot"})
    return df


class XGPreprocessor:
    """Imputation + one-hot + standardisation, fitted on TRAINING shots only."""

    def fit(self, df):
        df = add_engineered(df)
        self.medians = {c: float(df[c].median()) for c in FF_COLUMNS}
        x = self._raw(df)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def _raw(self, df):
        num = df[NUMERIC].copy()
        for c in FF_COLUMNS:
            num[c] = num[c].fillna(self.medians[c])
        parts = [num.to_numpy(dtype=np.float64)]
        for col, cats in CATEGORICAL.items():
            vals = df[col].fillna("Other").to_numpy()
            parts.append(np.stack([(vals == c).astype(float) for c in cats], axis=1))
        return np.hstack(parts)

    def transform(self, df):
        df = add_engineered(df)
        return ((self._raw(df) - self.mean) / self.std).astype(np.float32)

    @property
    def feature_names(self):
        return NUMERIC + [f"{col}={c}" for col, cats in CATEGORICAL.items() for c in cats]

    def to_dict(self):
        return {"numeric": NUMERIC, "categorical": CATEGORICAL, "ff_medians": self.medians,
                "mean": self.mean.tolist(), "std": self.std.tolist(),
                "feature_names": self.feature_names}

    @classmethod
    def from_dict(cls, d):
        p = cls()
        p.medians = d["ff_medians"]
        p.mean = np.array(d["mean"])
        p.std = np.array(d["std"])
        return p


class XGMLP(nn.Module):
    def __init__(self, in_dim, hidden1=64, hidden2=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )
        self.config = dict(in_dim=in_dim, hidden1=hidden1, hidden2=hidden2, dropout=dropout)

    def forward(self, x):
        return self.net(x).squeeze(-1)  # logits; sigmoid applied at inference


class XGPredictor:
    """Reproducible inference from saved artifacts (artifacts/xg/)."""

    def __init__(self, artifact_dir):
        with open(artifact_dir / "preprocessing.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.pre = XGPreprocessor.from_dict(cfg)
        self.penalty_rate = cfg["penalty_conversion_rate"]
        ckpt = torch.load(artifact_dir / "xg_mlp.pt", map_location="cpu", weights_only=False)
        self.model = XGMLP(**ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        gbm_path = artifact_dir / "xg_gbm.joblib"
        self.gbm = joblib.load(gbm_path) if gbm_path.exists() else None

    def predict(self, shots: pd.DataFrame) -> np.ndarray:
        out = np.full(len(shots), np.nan)
        is_pen = (shots["shot_type"] == "Penalty").to_numpy()
        if (~is_pen).any():
            x = torch.as_tensor(self.pre.transform(shots[~is_pen]))
            with torch.no_grad():
                out[~is_pen] = torch.sigmoid(self.model(x)).numpy()
        out[is_pen] = self.penalty_rate
        return out

    def predict_gbm(self, shots: pd.DataFrame, calibrated=False):
        """Gradient-boosting baseline (xg_gbm.joblib, same preprocessing); None if it was not trained."""
        if self.gbm is None:
            return None
        out = np.full(len(shots), np.nan)
        is_pen = (shots["shot_type"] == "Penalty").to_numpy()
        if (~is_pen).any():
            p = self.gbm["gradient_boosting"].predict_proba(self.pre.transform(shots[~is_pen]))[:, 1]
            out[~is_pen] = self.gbm["isotonic"].predict(p) if calibrated else p
        out[is_pen] = self.penalty_rate
        return out
