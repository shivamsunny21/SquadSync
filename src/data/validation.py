"""
Lightweight data validation used by every loader / training script.
Fails loudly with an actionable message instead of silently producing
wrong models.
"""

import pandas as pd

from src.config import PROCESSED_DIR

SCHEMAS = {
    "passes.csv": ["match_id", "team", "player_id", "player", "recipient_id",
                   "pass_recipient", "x", "y", "end_x", "end_y", "pass_outcome",
                   "elapsed", "period"],
    "shots.csv": ["match_id", "shot_id", "team", "player", "x", "y", "distance",
                  "angle", "body_part", "technique", "shot_type", "play_pattern",
                  "goal", "statsbomb_xg", "dataset"],
    "appearances.csv": ["match_id", "team", "player_id", "player", "position",
                        "position_group", "start", "end", "minutes"],
    "formations.csv": ["match_id", "team", "formation", "start", "end", "minutes"],
    "team_match_stats.csv": ["match_id", "team", "opponent", "xg", "xg_against",
                             "pass_share", "ppda", "high_press_share"],
    "matches.csv": ["match_id", "competition", "season", "home_team", "away_team",
                    "home_score", "away_score", "match_date"],
    "player_multi_match.csv": ["match_id", "player_id", "player", "team", "minutes",
                               "passes", "completed_passes", "shots", "goals", "xg",
                               "carries", "pressures", "duels", "interceptions",
                               "ball_recoveries"],
    "player_features.csv": ["player_id", "player", "minutes", "matches",
                            "passes_per90", "pass_accuracy", "shots_per90",
                            "xg_per90", "carries_per90", "pressures_per90",
                            "interceptions_per90"],
}


class DataValidationError(RuntimeError):
    pass


def validate_frame(df, name, required=None, min_rows=1):
    required = required if required is not None else SCHEMAS.get(name, [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"{name}: missing required columns {missing}. "
            f"Re-run `python -m src.data.build_event_tables`."
        )
    if len(df) < min_rows:
        raise DataValidationError(f"{name}: expected at least {min_rows} rows, got {len(df)}.")
    for col in ("x", "end_x"):
        if col in df.columns:
            bad = df[col].dropna()
            bad = bad[(bad < -1) | (bad > 121)]
            if len(bad):
                raise DataValidationError(f"{name}: {len(bad)} values of {col} outside the 120x80 pitch.")
    if "goal" in df.columns and not set(df["goal"].dropna().unique()) <= {0, 1}:
        raise DataValidationError(f"{name}: goal must be binary 0/1.")
    return df


def load_table(name, **read_kwargs):
    path = PROCESSED_DIR / name
    if not path.exists():
        raise DataValidationError(
            f"{path} not found. Build it with `python -m src.data.build_event_tables`."
        )
    df = pd.read_csv(path, **read_kwargs)
    return validate_frame(df, name)
