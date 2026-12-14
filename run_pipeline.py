"""
Run the complete SquadSync deep-learning pipeline in order.

    python run_pipeline.py                  # everything (downloads ~1,900 matches the first time)
    python run_pipeline.py --skip-data      # reuse data/processed, retrain all models
    python run_pipeline.py --xg-pool compact --seeds 3   # faster laptop run
    python run_pipeline.py --four-leagues   # Phase A analysis of the four 2015/16 leagues only
    python run_pipeline.py --four-leagues --dry-run      # print the steps without running them

Steps
  1. Event tables from StatsBomb Open Data          src.data.build_event_tables
  2. Role / interaction tables                      src.features.interaction_features
  3. GCN passing-link baseline (thresholds 3 and 1) src.models.gnn.train_compatibility
  4. GCN season inference (embeddings, scores)      src.models.gnn.inference
  5. Role-aware compatibility (R-GCN + score)       src.models.compatibility.train_role_compat
  6. Bootstrap confidence intervals                 src.models.compatibility.bootstrap
  6b. Within-team compatibility evaluation          src.models.compatibility.stratified_eval
  6c. Pair synergy (credibility-shrunk)             src.models.compatibility.synergy
  7. Neural xG                                      src.models.xg.train_xg
  8. Tests                                          pytest

--four-leagues (Phase A; needs the four league datasets built as in docs/DATA.md): data quality, actions,
xT, pair threat, fingerprints, roles, player map, match timelines, game state, expected points, regains and
set pieces, season replays, tests (FOUR_LEAGUE_STEPS below).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRY_RUN = False

# Phase A, in dependency order (each module's docstring names what it needs)
FOUR_LEAGUE_STEPS = [
    ("A1. Data-quality report", "src.data.data_quality"),
    ("A2. On-ball actions", "src.features.actions"),
    ("A3. Expected threat (xT) and validation", "src.models.value.xt"),
    ("A4. Pair threat (passing links)", "src.features.pair_threat"),
    ("A5. Style fingerprints and re-identification", "src.models.scouting.fingerprint"),
    ("A6. Role classifier", "src.models.scouting.roles"),
    ("A7. Player universe map", "src.models.scouting.embedding"),
    ("A8. Match timelines", "src.features.match_timeline"),
    ("A9. Game state (score effects)", "src.features.game_state"),
    ("A10. Expected points", "src.models.value.expected_points"),
    ("A11. Ball regains and set pieces", "src.features.regains"),
    ("A12. Season replays", "src.models.value.season_sim"),
]


def step(name, args):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
    if DRY_RUN:
        print("python " + " ".join(args))
        return
    t = time.time()
    result = subprocess.run([sys.executable, *args], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"Step failed: {name}")
    print(f"-- done in {time.time() - t:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-data", action="store_true", help="Skip StatsBomb download / table building.")
    parser.add_argument("--xg-pool", choices=["full", "compact", "none"], default="full")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--four-leagues", action="store_true",
                        help="Run only the Phase A analysis of the four 2015/16 leagues.")
    parser.add_argument("--dry-run", action="store_true", help="Print the steps without running them.")
    args = parser.parse_args()
    global DRY_RUN
    DRY_RUN = args.dry_run
    seeds = ["--seeds", str(args.seeds)]

    if args.four_leagues:
        for name, module in FOUR_LEAGUE_STEPS:
            step(name, ["-m", module])
        step("A13. Tests", ["-m", "pytest", "-q", "tests"])
        print("\nDry run: nothing was executed." if DRY_RUN else
              "\nFour-league analysis done. Launch the dashboard with:  streamlit run app/streamlit_app.py")
        return

    if not args.skip_data:
        step("1. Build event tables", ["-m", "src.data.build_event_tables", "--xg-pool", args.xg_pool])
    step("2. Interaction / role tables", ["-m", "src.features.interaction_features"])
    step("3a. GCN passing-link model (>= 3 passes, variant selection)", ["-m", "src.models.gnn.train_compatibility", *seeds])
    step("3b. GCN passing-link model (>= 1 pass)",
         ["-m", "src.models.gnn.train_compatibility", "--threshold", "1", "--variant", "gcn_residual_struct", *seeds])
    step("4a. GCN season inference (t3)", ["-m", "src.models.gnn.inference", "--threshold", "3"])
    step("4b. GCN season inference (t1)", ["-m", "src.models.gnn.inference", "--threshold", "1"])
    step("5. Role-aware compatibility", ["-m", "src.models.compatibility.train_role_compat", *seeds])
    step("6. Bootstrap confidence intervals", ["-m", "src.models.compatibility.bootstrap"])
    step("6b. Within-team (stratified) compatibility evaluation", ["-m", "src.models.compatibility.stratified_eval"])
    step("6c. Pair synergy", ["-m", "src.models.compatibility.synergy"])
    step("7. Neural xG", ["-m", "src.models.xg.train_xg", *seeds])
    step("8. Tests", ["-m", "pytest", "-q", "tests"])
    print("\nDry run: nothing was executed." if DRY_RUN else
          "\nAll done. Launch the dashboard with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
