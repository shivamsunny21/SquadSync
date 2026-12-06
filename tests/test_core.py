"""
Tests for SquadSync's deep-learning extension.

    python -m pytest -q

Geometry and model-invariant tests are self-contained. Data-integrity and
leakage tests run on the real processed StatsBomb tables and are skipped if
they have not been built yet.
"""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import GNN_DIR, PROCESSED_DIR, XG_DIR
from src.features.shot_features import freeze_frame_features, shot_angle, shot_distance

HAS_DATA = (PROCESSED_DIR / "appearances.csv").exists() and (PROCESSED_DIR / "passes.csv").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="processed tables not built")


# ---------------------------------------------------------------- geometry
def test_penalty_spot_geometry():
    assert shot_distance(108, 40) == pytest.approx(12.0)
    # goal is 8 yards wide: visible angle from the penalty spot = 2 * atan(4 / 12)
    assert math.degrees(shot_angle(108, 40)) == pytest.approx(math.degrees(2 * math.atan(4 / 12)), rel=1e-6)


def test_angle_shrinks_towards_byline():
    assert shot_angle(118, 5) < shot_angle(110, 40)


def test_freeze_frame_counts_cone_and_keeper():
    frame = [
        {"location": [115, 40], "teammate": False, "position": {"name": "Center Back"}},       # in cone
        {"location": [119, 40], "teammate": False, "position": {"name": "Goalkeeper"}},        # keeper
        {"location": [100, 10], "teammate": False, "position": {"name": "Left Back"}},         # outside
        {"location": [112, 41], "teammate": True, "position": {"name": "Center Forward"}},     # attacker in cone
    ]
    f = freeze_frame_features(108, 40, frame)
    assert f["n_def_in_cone"] == 1
    assert f["n_att_in_cone"] == 1
    assert f["gk_in_cone"] == 1
    assert f["gk_dist_to_goal"] == pytest.approx(1.0)
    assert freeze_frame_features(108, 40, None)["ff_available"] == 0


# ---------------------------------------------------------------- GCN invariants
def test_normalized_adjacency_is_symmetric_and_bounded():
    from src.models.gnn.gcn import normalized_adjacency
    a = normalized_adjacency(4, np.array([[0, 1], [1, 2], [2, 3]]), np.array([5.0, 1.0, 2.0]))
    assert torch.allclose(a, a.T)
    assert float(a.max()) <= 1.0 + 1e-6


def test_link_decoder_is_symmetric():
    from src.models.gnn.gcn import GCNLinkPredictor, normalized_adjacency
    torch.manual_seed(0)
    model = GCNLinkPredictor(in_dim=5, residual=True).eval()
    x = torch.randn(4, 5)
    a = normalized_adjacency(4, np.array([[0, 1], [2, 3]]), np.array([3.0, 4.0]))
    pf = torch.tensor([[0.5], [0.5]])
    s1, _ = model(x, a, torch.tensor([[0, 2]]), pf[:1])
    s2, _ = model(x, a, torch.tensor([[2, 0]]), pf[:1])
    assert torch.allclose(s1, s2, atol=1e-6)


def test_rgcn_forward_shapes():
    from src.models.compatibility.rgcn import RGCNCompatibility
    m = RGCNCompatibility(in_dim=6, n_relations=12, n_edge_feats=12, n_pair_feats=3)
    out, h = m(torch.randn(5, 6), torch.rand(12, 5, 5), torch.tensor([[0, 1], [2, 4]]),
               torch.zeros(2, 12), torch.zeros(2, 3))
    assert out.shape == (2, 2) and h.shape == (5, 32)


# ---------------------------------------------------------------- data integrity (real data)
@needs_data
def test_no_player_exceeds_match_length():
    app = pd.read_csv(PROCESSED_DIR / "appearances.csv")
    per_player = app.groupby(["match_id", "player_id"]).agg(m=("minutes", "sum"), total=("match_minutes", "first"))
    assert (per_player["m"] <= per_player["total"] + 1e-6).all()


@needs_data
def test_substituted_player_cannot_return():
    """Real StatsBomb quirk (match 3895292): Vertessen off at half-time, bogus 'Player On' stint after."""
    app = pd.read_csv(PROCESSED_DIR / "appearances.csv")
    v = app[(app["match_id"] == 3895292) & (app["player"] == "Yorbe Vertessen")]
    assert len(v) and v["minutes"].sum() < 60


@needs_data
def test_shot_tables_are_binary_and_on_pitch():
    shots = pd.read_csv(PROCESSED_DIR / "shots.csv")
    assert set(shots["goal"].unique()) <= {0, 1}
    assert shots["x"].between(0, 120).all() and shots["y"].between(0, 80).all()
    assert (shots["period"] <= 4).all(), "penalty shoot-outs must be excluded"


# ---------------------------------------------------------------- leakage guards (real data)
@needs_data
def test_gnn_profiles_never_use_target_or_eval_matches():
    from src.models.gnn.graph_data import ProfileProvider, load_inputs
    from src.models.gnn.train_compatibility import chronological_match_split
    _, _, matches, player_match = load_inputs()
    train_ids, val_ids, test_ids = chronological_match_split(matches)
    assert not set(train_ids) & set(val_ids) and not set(train_ids) & set(test_ids)
    provider = ProfileProvider(player_match, train_ids)
    m0 = train_ids[0]
    lomo = provider.for_match(m0)
    used = player_match[player_match["match_id"].isin([m for m in train_ids if m != m0])]
    assert lomo["minutes"].sum() == pytest.approx(used.groupby("player_id")["minutes"].sum().loc[lomo.index].sum())
    full = provider.for_match(test_ids[0])
    expected = player_match[player_match["match_id"].isin(train_ids)].groupby("player_id")["minutes"].sum()
    assert full["minutes"].sum() == pytest.approx(expected.loc[full.index].sum())


@needs_data
def test_eval_pairs_are_removed_from_message_passing():
    from src.models.gnn.graph_data import NodeFeatureScaler, ProfileProvider, build_team_match_graphs, load_inputs
    from src.models.gnn.train_compatibility import (chronological_match_split, make_eval_items,
                                                     make_fold_assignment)
    app, passes, matches, pm = load_inputs()
    train_ids, val_ids, _ = chronological_match_split(matches)
    graphs = [g for g in build_team_match_graphs(ProfileProvider(pm, train_ids), app, passes, matches)
              if g.match_id == val_ids[0]]
    scaler = NodeFeatureScaler().fit(graphs)
    items = make_eval_items(graphs, [scaler.transform(g) for g in graphs], make_fold_assignment(graphs), 3,
                            "gcn_residual_struct")
    for it in items:
        eval_set = {tuple(p) for p in graphs[it["graph"]].pairs[it["eval_idx"]]}
        mp_set = {tuple(p) for p in it["mp_pairs"]}
        assert not eval_set & mp_set
        a = it["a_hat"].numpy()
        for u, v in eval_set:
            assert a[u, v] == 0 and a[v, u] == 0


@needs_data
def test_role_compat_history_is_strictly_before_target():
    from src.models.compatibility.data import InteractionData
    d = InteractionData()
    team = "Bayer Leverkusen"
    target = d.team_matches[team][10]
    hist = d.history(team, target)
    assert target not in hist
    assert all(d.order[m] < d.order[target] for m in hist)


# ---------------------------------------------------------------- artifacts
@pytest.mark.skipif(not (XG_DIR / "xg_mlp.pt").exists(), reason="xG model not trained")
def test_xg_predictor_outputs_probabilities():
    from src.models.xg.xg_model import XGPredictor
    shots = pd.read_csv(PROCESSED_DIR / "shots.csv").head(50)
    p = XGPredictor(XG_DIR).predict(shots)
    assert np.isfinite(p).all() and (p > 0).all() and (p < 1).all()
    pens = shots["shot_type"] == "Penalty"
    if pens.any():
        assert np.allclose(p[pens.to_numpy()], XGPredictor(XG_DIR).penalty_rate)


def test_formations_have_eleven_slots_and_one_keeper():
    from src.models.formation.engine import FORMATIONS
    for name, slots in FORMATIONS.items():
        assert len(slots) == 11, name
        assert sum(r == "GK" for _, r, _, _ in slots) == 1, name


@needs_data
def test_formation_assignment_uses_distinct_players():
    from src.models.compatibility.data import InteractionData
    from src.models.formation.engine import assign, build_squad
    d = InteractionData()
    squad = build_squad(d.appearances, d.profiles(d.matches["match_id"].tolist()), "Bayer Leverkusen")
    xi = assign(squad, "4-3-3")
    assert len({r["player_id"] for r in xi}) == 11


@pytest.mark.skipif(not (GNN_DIR / "t3" / "metrics.json").exists(), reason="GNN not trained")
def test_stratified_eval_reports_confound_and_volume_baseline():
    import json
    from src.models.compatibility.stratified_eval import evaluate
    from src.models.compatibility.train_role_compat import OUT_DIR
    if not (OUT_DIR / "test_predictions.csv").exists():
        pytest.skip("compatibility artifacts not built")
    df = pd.read_csv(OUT_DIR / "test_predictions.csv")
    thr = json.load(open(OUT_DIR / "metrics.json", encoding="utf-8"))["thresholds_training_median"]
    out = evaluate(df, thr, n_boot=50)
    for target, volume in [("attack", "individual_volume_attack"), ("defence", "individual_volume_defence")]:
        res = out["targets"][target]
        assert 0.0 <= res["team_indicator_auc"] <= 1.0
        assert volume in res["methods"]
        for r in res["methods"].values():
            lo, hi = r["within_graph_auc_ci95"]
            assert 0.0 <= lo <= r["within_graph_auc"] + 1e-9 and r["within_graph_auc"] - 1e-9 <= hi <= 1.0


def test_gnn_metrics_report_baselines():
    import json
    m = json.load(open(GNN_DIR / "t3" / "metrics.json", encoding="utf-8"))
    for k in ["gcn", "mlp_no_message_passing", "feature_cosine", "historical_pair_rate"]:
        assert k in m["results"]


# ---------------------------------------------------------------- datasets (2026-12-06)
def _config_in_subprocess(dataset):
    """src.config resolves the dataset at import time, so check it in a fresh interpreter."""
    import json, os, subprocess, sys
    from src.config import PROJECT_ROOT
    env = {k: v for k, v in os.environ.items() if k != "SQUADSYNC_DATASET"}
    if dataset is not None:
        env["SQUADSYNC_DATASET"] = dataset
    code = ("import json; from src import config as c; print(json.dumps({"
            "'processed': str(c.PROCESSED_DIR.relative_to(c.PROJECT_ROOT)),"
            "'artifacts': str(c.ARTIFACTS_DIR.relative_to(c.PROJECT_ROOT)),"
            "'primary': list(c.PRIMARY_COMPETITION),"
            "'pool': [list(x) for x in c.XG_POOL_COMPETITIONS]}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env,
                         capture_output=True, text=True)
    return out.returncode, (json.loads(out.stdout) if out.returncode == 0 else out.stderr)


def test_default_dataset_keeps_original_flat_folders():
    code, cfg = _config_in_subprocess(None)
    assert code == 0, cfg
    assert cfg["processed"].replace("\\", "/") == "data/processed"
    assert cfg["artifacts"] == "artifacts"
    assert cfg["primary"] == [9, 281]


def test_other_dataset_is_isolated_and_never_in_its_own_xg_pool():
    code, cfg = _config_in_subprocess("epl_2015_16")
    assert code == 0, cfg
    assert cfg["processed"].replace("\\", "/") == "data/processed/datasets/epl_2015_16"
    assert cfg["artifacts"].replace("\\", "/") == "artifacts/datasets/epl_2015_16"
    assert cfg["primary"] == [2, 27]
    assert [2, 27] not in cfg["pool"]          # its shots are the xG test set
    code, _ = _config_in_subprocess("not_a_dataset")
    assert code != 0


def test_player_match_stats_counts_and_skips_shootout():
    from src.data.event_tables import extract_player_match_stats
    p = {"id": 7, "name": "A"}
    t = {"id": 1, "name": "Team"}
    ev = [
        {"period": 1, "player": p, "team": t, "type": {"name": "Pass"}, "pass": {}},
        {"period": 1, "player": p, "team": t, "type": {"name": "Pass"}, "pass": {"outcome": {"name": "Incomplete"}}},
        {"period": 2, "player": p, "team": t, "type": {"name": "Shot"},
         "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.3}},
        {"period": 2, "player": p, "team": t, "type": {"name": "Pressure"}},
        {"period": 5, "player": p, "team": t, "type": {"name": "Shot"},           # shoot-out: ignored
         "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.76}},
    ]
    apps = [{"player_id": 7, "player": "A", "team": "Team", "minutes": 60.5}]
    (r,) = extract_player_match_stats(ev, 99, apps)
    assert (r["passes"], r["completed_passes"], r["shots"], r["goals"], r["pressures"]) == (2, 1, 1, 1, 1)
    assert r["xg"] == pytest.approx(0.3) and r["minutes"] == pytest.approx(60.5)


def test_football_data_parsing_and_team_table():
    from datetime import date
    from src.data import football_data_uk as fd
    assert fd.season_code(2026) == "2627" and fd.season_label(2026) == "2026/27"
    assert fd.current_season_start(date(2026, 12, 6)) == 2026
    assert fd.current_season_start(date(2026, 6, 1)) == 2025
    # tiny hand-written CSV in the site's format (two date styles, short team names)
    text = ("Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgH,AvgD,AvgA\n"
            "08/08/2015,Man United,Tottenham,1,0,H,1.8,3.6,5.0\n"
            "09/08/15,Arsenal,West Ham,0,0,D,1.3,5.5,11.0\n")
    m = fd.tidy_season(text, 2015)
    assert m["date"].tolist() == ["2015-08-08", "2015-08-09"]
    assert m["home_team"].tolist() == ["Manchester United", "Arsenal"]
    m.insert(1, "match_key", m["date"] + "|" + m["home_team"] + "|" + m["away_team"])
    tm = fd.team_match_table(m)
    assert len(tm) == 4 and tm["points"].sum() == 3 + 0 + 1 + 1
    probs = tm[["market_p_win", "market_p_draw", "market_p_loss"]].sum(axis=1)
    assert np.allclose(probs, 1.0)


from src.config import RESULTS_DIR  # noqa: E402
RESULTS_FILE = RESULTS_DIR / "epl_matches.csv"


@pytest.mark.skipif(not RESULTS_FILE.exists(), reason="football-data.co.uk tables not built")
def test_match_results_are_complete_seasons():
    m = pd.read_csv(RESULTS_FILE)
    per_season = m.groupby("season").size()
    finished = per_season.drop(per_season.index.max())          # the current season is partial
    assert (finished == 380).all(), finished[finished != 380]
    assert not m.duplicated("match_key").any()
    assert m.groupby("season")["home_team"].nunique().eq(20).all()


def test_chronological_split_keeps_22_6_6_and_never_splits_a_date():
    from src.models.splits import chronological_match_split
    one_per_day = pd.DataFrame({"match_id": range(34),
                                "match_date": pd.date_range("2023-08-01", periods=34, freq="7D").astype(str)})
    tr, va, te = chronological_match_split(one_per_day)
    assert (len(tr), len(va), len(te)) == (22, 6, 6) and tr == list(range(22))
    # a league: 38 rounds x 10 matches, each round on two dates
    rows = [{"match_id": r * 10 + k, "match_date": str(pd.Timestamp("2015-08-08") + pd.Timedelta(days=7 * r + k % 2))}
            for r in range(38) for k in range(10)]
    league = pd.DataFrame(rows)
    parts = chronological_match_split(league)
    dates = [set(league.set_index("match_id").loc[p, "match_date"]) for p in parts]
    assert not (dates[0] & dates[1] or dates[1] & dates[2] or dates[0] & dates[2])
    assert sum(map(len, parts)) == 380 and max(dates[0]) < min(dates[1]) <= max(dates[1]) < min(dates[2])


def test_one_spelling_per_player():
    from src.data.event_tables import apply_player_names, canonical_player_names
    a = pd.DataFrame({"player_id": [1, 1, 1, 2, 2, 2], "player": ["N''Golo Kanté", "N'Golo Kanté", "N'Golo Kanté",
                                                                    "Fernando Luiz Rosa", "Fernando Luiz Rosa", "Fernando Luiz Roza"]})
    names = canonical_player_names([a])
    assert names == {1: "N'Golo Kanté", 2: "Fernando Luiz Rosa"}
    p = apply_player_names(pd.DataFrame({"player_id": [2], "player": ["Fernando Luiz Roza"],
                                         "recipient_id": [1], "pass_recipient": ["N''Golo Kanté"]}), names)
    assert p.loc[0, "player"] == "Fernando Luiz Rosa" and p.loc[0, "pass_recipient"] == "N'Golo Kanté"
