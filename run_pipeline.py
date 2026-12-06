"""
Run the complete SquadSync deep-learning pipeline in order.

    python run_pipeline.py                  # everything (downloads ~1,900 matches the first time)
    python run_pipeline.py --skip-data      # reuse data/processed, retrain all models
    python run_pipeline.py --xg-pool compact --seeds 3   # faster laptop run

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
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(name, args):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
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
    args = parser.parse_args()
    seeds = ["--seeds", str(args.seeds)]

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
    print("\nAll done. Launch the dashboard with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
