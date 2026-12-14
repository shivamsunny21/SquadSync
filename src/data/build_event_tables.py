"""
Build the event-level tables needed by the deep-learning modules.

    python -m src.data.build_event_tables                 # primary + full xG pool
    python -m src.data.build_event_tables --xg-pool compact
    python -m src.data.build_event_tables --xg-pool none  # primary competition only
    python -m src.data.build_event_tables --derive-pool   # only: xG pool for a non-default
                                                          # dataset, cut from the default pool

Which competition is built, and into which folder, follows the dataset switch
in src/config.py (environment variable SQUADSYNC_DATASET; default =
leverkusen_2023_24 in data/processed/). Example, full Premier League 2015/16:

    $env:SQUADSYNC_DATASET = "epl_2015_16"      # Windows PowerShell
    python -m src.data.build_event_tables --xg-pool none

Outputs (PROCESSED_DIR):
    matches.csv, passes.csv, shots.csv, shot_freeze_frames.csv,
    xg_pool_matches.csv, xg_pool_shots.csv (only when --xg-pool is not none),
    appearances.csv, formations.csv, team_match_stats.csv,
    team_match_summary.csv (via existing match_analysis.get_team_summary),
    data_manifest.json,
    player_multi_match.csv + player_features.csv (non-default datasets only;
    the original Leverkusen files from build_player_dataset.py are kept)

Primary competition raw JSON is cached under data/raw/statsbomb/. Raw JSON
for the (large) xG pool is streamed and not cached unless --cache-pool.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd

from src.config import (
    DATASET,
    DEFAULT_DATASET,
    PRIMARY_COMPETITION,
    PRIMARY_LABEL,
    PROCESSED_DIR,
    XG_POOL_COMPACT,
    XG_POOL_COMPETITIONS,
    ensure_dirs,
)
from src.data import statsbomb_open as sbo
from src.data.event_tables import (
    MatchClock,
    apply_player_names,
    canonical_player_names,
    extract_appearances,
    extract_formations,
    extract_passes,
    extract_player_match_stats,
    extract_shots,
    extract_team_stats,
    legacy_event_frame,
    match_meta_from_json,
)
from src.data.validation import validate_frame


def process_primary_match(m):
    meta = match_meta_from_json(m)
    events = sbo.get_events(meta["match_id"])
    lineups = sbo.get_lineups(meta["match_id"])
    sbo.canonical_team_names(m, events, lineups)
    clock = MatchClock(events)

    passes = extract_passes(events, meta["match_id"], clock)
    shots, ff = extract_shots(events, meta, clock, keep_freeze_frames=True)
    apps = extract_appearances(lineups, meta["match_id"], clock)
    player_stats = extract_player_match_stats(events, meta["match_id"], apps)
    forms = extract_formations(events, meta["match_id"], clock)
    team_stats = extract_team_stats(events, meta, clock)

    # Reuse the existing team-summary function unchanged.
    from src.analytics.match_analysis import get_team_summary
    summary = get_team_summary(legacy_event_frame(events))
    summary.insert(0, "match_id", meta["match_id"])

    return meta, passes, shots, ff, apps, forms, team_stats, summary, player_stats


def process_pool_match(m, use_cache):
    meta = match_meta_from_json(m)
    events = sbo.get_events(meta["match_id"], use_cache=use_cache)
    sbo.canonical_team_names(m, events)
    clock = MatchClock(events)
    shots, _ = extract_shots(events, meta, clock, keep_freeze_frames=False)
    return meta, shots


def build(xg_pool="full", workers=8, cache_pool=False):
    ensure_dirs()
    t0 = time.time()

    # ------------------------------------------------------------------ primary
    comp_id, season_id = PRIMARY_COMPETITION
    primary_matches = sbo.get_matches(comp_id, season_id)
    print(f"Primary competition {comp_id}/{season_id}: {len(primary_matches)} matches")

    metas, passes, shots, ffs, apps, forms, tstats, summaries, pstats = [], [], [], [], [], [], [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_primary_match, m): m["match_id"] for m in primary_matches}
        for i, fut in enumerate(as_completed(futures), 1):
            meta, p, s, ff, a, f, ts, summ, ps = fut.result()
            pstats += ps
            metas.append({**meta, "dataset": "primary"})
            passes += p
            shots += [{**r, "dataset": "primary"} for r in s]
            ffs += ff
            apps += a
            forms += f
            tstats += ts
            summaries.append(summ)
            if i % 10 == 0 or i == len(futures):
                print(f"  primary matches processed: {i}/{len(futures)}")

    # ------------------------------------------------------------------ xG pool
    pool_metas, pool_shots = [], []
    pool_list = {"full": XG_POOL_COMPETITIONS, "compact": XG_POOL_COMPACT, "none": []}[xg_pool]
    for comp_id, season_id in pool_list:
        try:
            matches = sbo.get_matches(comp_id, season_id)
        except RuntimeError as error:
            print(f"  WARNING: skipping competition {comp_id}/{season_id}: {error}")
            continue
        label = f"{matches[0]['competition']['competition_name']} {matches[0]['season']['season_name']}" if matches else ""
        print(f"xG pool {comp_id}/{season_id} {label}: {len(matches)} matches")
        n_ok = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(process_pool_match, m, cache_pool) for m in matches]
            for fut in as_completed(futures):
                try:
                    meta, s = fut.result()
                except RuntimeError as error:
                    print(f"    WARNING: {error}")
                    continue
                pool_metas.append({**meta, "dataset": "xg_pool"})
                pool_shots += [{**r, "dataset": "xg_pool"} for r in s]
                n_ok += 1
        print(f"    processed {n_ok}/{len(matches)}")

    # ------------------------------------------------------------------ save
    tables = {
        "matches.csv": pd.DataFrame(metas).sort_values(["match_date", "match_id"]),
        "passes.csv": pd.DataFrame(passes).sort_values(["match_id", "elapsed"]),
        "shots.csv": pd.DataFrame(shots).sort_values(["match_id", "elapsed"]),
        "shot_freeze_frames.csv": pd.DataFrame(ffs),
        "appearances.csv": pd.DataFrame(apps).sort_values(["match_id", "team", "start"]),
        "formations.csv": pd.DataFrame(forms).sort_values(["match_id", "team", "start"]),
        "team_match_stats.csv": pd.DataFrame(tstats).sort_values(["match_date", "match_id", "team"]),
        "team_match_summary.csv": pd.concat(summaries, ignore_index=True),
    }
    names = canonical_player_names([tables["appearances.csv"], pd.DataFrame(pstats)])
    for df in tables.values():
        apply_player_names(df, names)
    if DATASET != DEFAULT_DATASET:
        import contextlib
        import io

        from src.features.build_player_features import add_per90_features, aggregate_players, filter_players
        pmm = apply_player_names(pd.DataFrame(pstats), names).sort_values(["match_id", "team", "player_id"])
        with contextlib.redirect_stdout(io.StringIO()):
            feats = add_per90_features(filter_players(aggregate_players(pmm)))
        tables["player_multi_match.csv"] = pmm
        tables["player_features.csv"] = feats.sort_values("minutes", ascending=False)
    # The xG pool is written to separate files so that a primary-only rebuild
    # (--xg-pool none) never deletes a previously downloaded pool.
    if pool_list:
        tables["xg_pool_matches.csv"] = pd.DataFrame(pool_metas).sort_values(["competition", "match_date", "match_id"])
        tables["xg_pool_shots.csv"] = pd.DataFrame(pool_shots).sort_values(["match_id", "elapsed"])

    schema_alias = {"xg_pool_matches.csv": "matches.csv", "xg_pool_shots.csv": "shots.csv"}
    for name, df in tables.items():
        if name in ("shot_freeze_frames.csv", "team_match_summary.csv"):
            validate_frame(df, name, required=[])
        else:
            from src.data.validation import SCHEMAS
            validate_frame(df, name, required=SCHEMAS[schema_alias.get(name, name)])
        df.to_csv(PROCESSED_DIR / name, index=False)
        print(f"Saved {name:<26} {len(df):>7} rows")

    previous = {}
    manifest_path = PROCESSED_DIR / "data_manifest.json"
    if not pool_list and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            previous = json.load(f)

    manifest = {
        "source": "StatsBomb Open Data (https://github.com/statsbomb/open-data)",
        "dataset": DATASET,
        "label": PRIMARY_LABEL,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "primary_competition": list(PRIMARY_COMPETITION),
        "xg_pool": xg_pool if pool_list else previous.get("xg_pool", "none"),
        "xg_pool_competitions": [list(c) for c in pool_list] if pool_list else previous.get("xg_pool_competitions", []),
        "rows": {**previous.get("rows", {}), **{k: int(len(v)) for k, v in tables.items()}},
        "primary_matches": int(len(tables["matches.csv"])),
        "xg_pool_matches": int(len(tables["xg_pool_matches.csv"])) if "xg_pool_matches.csv" in tables else previous.get("xg_pool_matches", 0),
        "build_seconds": round(time.time() - t0, 1),
    }
    with open(PROCESSED_DIR / "data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done in {manifest['build_seconds']} s")
    return manifest


def derive_pool_from_default():
    """
    Build this dataset's xG pool from the DEFAULT dataset's pool tables
    (data/processed/xg_pool_*.csv, same extraction code) by dropping the
    primary competition, instead of downloading ~1,500 matches again.
    The primary competition's shots are this dataset's external xG test set,
    so they must never be in its training pool.
    """
    from src.config import DATA_DIR

    if DATASET == DEFAULT_DATASET:
        raise SystemExit("--derive-pool is for non-default datasets (the default pool is the source).")
    src_dir = DATA_DIR / "processed"
    pm = pd.read_csv(src_dir / "xg_pool_matches.csv")
    ps = pd.read_csv(src_dir / "xg_pool_shots.csv", low_memory=False)
    keep = ~((pm["competition_id"] == PRIMARY_COMPETITION[0]) & (pm["season_id"] == PRIMARY_COMPETITION[1]))
    allowed = {tuple(c) for c in XG_POOL_COMPETITIONS}
    keep &= pd.Series([(c, s_) in allowed for c, s_ in zip(pm["competition_id"], pm["season_id"])], index=pm.index)
    pm = pm[keep]
    ps = ps[ps["match_id"].isin(pm["match_id"])]
    primary_ids = set(pd.read_csv(PROCESSED_DIR / "matches.csv")["match_id"])
    assert not primary_ids & set(pm["match_id"]), "primary matches leaked into the xG pool"
    pm.to_csv(PROCESSED_DIR / "xg_pool_matches.csv", index=False)
    ps.to_csv(PROCESSED_DIR / "xg_pool_shots.csv", index=False)

    manifest_path = PROCESSED_DIR / "data_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest.update({
        "xg_pool": "derived from the default dataset's pool, primary competition removed",
        "xg_pool_competitions": sorted({(int(c), int(s_)) for c, s_ in zip(pm["competition_id"], pm["season_id"])}),
        "xg_pool_matches": int(len(pm)),
        "rows": {**manifest.get("rows", {}), "xg_pool_matches.csv": int(len(pm)), "xg_pool_shots.csv": int(len(ps))},
    })
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"xG pool: {len(pm)} matches, {len(ps)} shots (primary competition {PRIMARY_COMPETITION} excluded)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xg-pool", choices=["full", "compact", "none"], default="full")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-pool", action="store_true", help="Also cache raw JSON of xG pool matches (~7 GB).")
    parser.add_argument("--derive-pool", action="store_true",
                        help="Only build this dataset's xG pool from the default dataset's pool (no download).")
    args = parser.parse_args()
    if args.derive_pool:
        derive_pool_from_default()
    else:
        build(args.xg_pool, args.workers, args.cache_pool)
