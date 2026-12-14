"""
Read one processed table from several datasets at once (Phase A, added 2026-12-14).

    from src.data.multi_league import load
    passes = load("passes.csv")                       # the four 2015/16 leagues that are built
    shots = load("shots.csv", ["epl_2015_16", "seriea_2015_16"])

Each dataset keeps its own folder (src/config.py: dataset_dirs); this module only stacks the
tables and adds two columns:
    league_key  dataset key, e.g. "laliga_2015_16"  (not "dataset": shots.csv already has one)
    league      competition name, e.g. "La Liga"
StatsBomb match IDs are global, so a match can belong to one dataset only; this is checked.
"""

import pandas as pd

from src.config import BIG_LEAGUES_2015_16, DATASETS, dataset_dirs
from src.data.validation import DataValidationError, validate_frame


def built(datasets=None, table="matches.csv"):
    """Datasets among `datasets` (default: the four 2015/16 leagues) whose `table` exists."""
    return [d for d in (datasets or BIG_LEAGUES_2015_16) if (dataset_dirs(d)[0] / table).exists()]


LEAGUE_NAMES = {"epl_2015_16": "Premier League", "laliga_2015_16": "La Liga",
                "seriea_2015_16": "Serie A", "ligue1_2015_16": "Ligue 1"}


def league_name(key):
    return LEAGUE_NAMES.get(key, DATASETS[key]["label"].split(" - ")[0])


def load(table, datasets=None, require_all=False, **read_kwargs):
    wanted = list(datasets or BIG_LEAGUES_2015_16)
    have = built(wanted, table)
    if require_all and set(have) != set(wanted):
        raise DataValidationError(f"{table} missing for {sorted(set(wanted) - set(have))}. "
                                  "Build them with build_event_tables (see docs/ROADMAP.md, Phase A).")
    if not have:
        raise DataValidationError(f"{table} is not built for any of {wanted}.")
    frames = []
    for key in have:
        df = validate_frame(pd.read_csv(dataset_dirs(key)[0] / table, low_memory=False, **read_kwargs), table)
        frames.append(df.assign(league_key=key, league=league_name(key)))
    out = pd.concat(frames, ignore_index=True)
    if "match_id" in out.columns:
        owners = out.groupby("match_id")["league_key"].nunique()
        if (owners > 1).any():
            raise DataValidationError(f"{int((owners > 1).sum())} match IDs appear in more than one dataset.")
    return out
