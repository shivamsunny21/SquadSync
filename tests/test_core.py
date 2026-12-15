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


def test_chemistry_star_is_fully_centralised_and_removal_never_helps():
    import networkx as nx
    from src.analytics.team_chemistry import removal_ranking, team_metrics
    star = nx.DiGraph()
    for i in range(10):
        star.add_edge("hub", f"p{i}", weight=10, distance=0.1)
        star.add_edge(f"p{i}", "hub", weight=10, distance=0.1)
    assert team_metrics(star)["strength_centralization"] == pytest.approx(1.0)
    g = nx.DiGraph()
    for a, b, w in [("A", "B", 20), ("B", "A", 20), ("B", "C", 20), ("C", "B", 20), ("A", "C", 20), ("C", "A", 20),
                    ("C", "D", 1)]:
        g.add_edge(a, b, weight=w, distance=1 / w)
    rank = removal_ranking(g).set_index("player")["efficiency_drop_pct"]
    assert (rank >= -1e-9).all()               # removing the weak player D is not an "improvement"
    assert rank["D"] == pytest.approx(0.0)     # nobody's paths ran through D


def test_dixon_coles_probabilities_and_gradient():
    from src.models.match_outcome.dixon_coles import _design, objective, outcome_probs, score_matrix
    grid = score_matrix(np.array([0.4, 1.5, 3.0]), np.array([0.6, 1.1, 0.3]), rho=-0.15, max_goals=15)
    assert np.allclose(grid.sum((1, 2)), 1) and (grid >= 0).all()
    assert np.allclose(outcome_probs(grid).sum(1), 1)
    # tau re-weights only the four low scores and keeps the total mass exactly 1 before renormalising
    raw = score_matrix(np.array([1.3]), np.array([0.9]), rho=0.0, max_goals=25)
    assert np.isclose(raw.sum(), 1)
    # analytic gradient == numerical gradient on a small synthetic league
    rng = np.random.default_rng(0)
    teams = ["A", "B", "C", "D"]
    df = pd.DataFrame([(h, a) for h in teams for a in teams if h != a] * 3, columns=["home_team", "away_team"])
    df["home_goals"], df["away_goals"] = rng.poisson(1.4, len(df)), rng.poisson(1.1, len(df))
    df["home_promoted"], df["away_promoted"] = df["home_team"].eq("D"), df["away_team"].eq("D")
    df["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(len(df)), unit="D")
    d = _design(df, {t: i for i, t in enumerate(teams)}, pd.Timestamp("2020-03-01"), xi=0.01)
    theta = rng.normal(0, 0.2, 5 + 2 * len(teams))
    theta[2] = 0.08
    f, g = objective(theta, d, ridge=2.0)
    eps = 1e-6
    num = np.array([(objective(theta + eps * e, d, 2.0)[0] - objective(theta - eps * e, d, 2.0)[0]) / (2 * eps)
                    for e in np.eye(len(theta))])
    assert np.allclose(g, num, rtol=1e-4, atol=1e-5)


def test_match_scores_and_remaining_round_robin():
    from src.models.match_outcome.dixon_coles import per_match_scores, remaining_fixtures
    s = per_match_scores(np.array([[1.0, 0, 0], [1 / 3, 1 / 3, 1 / 3]]), np.array([0, 0]))
    assert s["rps"][0] == pytest.approx(0.0) and s["rps"][1] == pytest.approx(5 / 18)
    m = pd.DataFrame({"season": "X", "home_team": ["A", "B", "C"], "away_team": ["B", "C", "A"]})
    fx, teams = remaining_fixtures(m, "X", promoted=["C"])
    assert len(fx) == 3 * 2 - 3 and not set(zip(fx.home_team, fx.away_team)) & {("A", "B"), ("B", "C"), ("C", "A")}
    assert fx.loc[fx.home_team == "C", "home_promoted"].all()


def test_season_simulation_relegation_and_playoff_places():
    from src.models.match_outcome.dixon_coles import LEAGUES, out_dir, OUT_DIR, remaining_fixtures, simulate_season
    teams = ["A", "B", "C", "D", "E", "F"]
    params = {"base": 0.2, "home": 0.25, "rho": -0.05, "prom_att": 0.0, "prom_def": 0.0,
              "att": {t: 0.1 * i for i, t in enumerate(teams)}, "dfn": {t: 0.05 * i for i, t in enumerate(teams)}}
    m = pd.DataFrame({"season": "X", "home_team": ["A"], "away_team": ["B"], "home_goals": [2], "away_goals": [0]})
    fx, _ = remaining_fixtures(m, "X", promoted=[])
    table = pd.DataFrame({"team": teams, "played": [1, 1, 0, 0, 0, 0], "points": [3, 0, 0, 0, 0, 0],
                          "goal_diff": [2, -2, 0, 0, 0, 0], "goals_for": [2, 0, 0, 0, 0, 0]})
    sim, pos = simulate_season(params, table, fx, teams, n_sims=500, relegated=2, playoff=1)
    assert sim["p_title"].sum() == pytest.approx(1) and sim["p_top4"].sum() == pytest.approx(4)
    assert sim["p_relegation"].sum() == pytest.approx(2) and sim["p_playoff"].sum() == pytest.approx(1)
    assert ((sim["p_relegation"] + sim["p_playoff"]) <= 1 + 1e-12).all()   # one place per simulated season
    assert np.allclose(pos.sum(axis=1), 1) and np.allclose(pos.sum(axis=0), 1)
    assert (sim["remaining"] == 2 * (len(teams) - 1) - sim.set_index("team").loc[sim["team"], "played"].values).all()
    no_po, _ = simulate_season(params, table, fx, teams, n_sims=200, relegated=3)
    assert (no_po["p_playoff"] == 0).all() and no_po["p_relegation"].sum() == pytest.approx(3)
    # Premier League keeps its original folder; the 18-club leagues relegate two and send one to a play-off
    assert out_dir("epl") == OUT_DIR and out_dir("ligue1") == OUT_DIR / "ligue1"
    assert LEAGUES["bundesliga"][1:] == (2, 1) and LEAGUES["seriea"][1:] == (3, 0)


def test_title_race_history_uses_only_earlier_results_and_scores_correctly():
    from src.models.match_outcome.title_race_history import (brier_by_season, champion_story, equal_strength,
                                                             fixtures_left, table_at)
    teams = ["A", "B", "C", "D"]
    m = pd.DataFrame({"season": "X", "date": pd.to_datetime(["2020-01-01", "2020-01-08"]),
                      "home_team": ["A", "C"], "away_team": ["B", "D"], "home_goals": [1, 0], "away_goals": [0, 0]})
    before = m[m["date"] < "2020-01-05"]                      # the second match is after the snapshot
    t = table_at(before, "X", teams)
    assert len(t) == 4 and t.iloc[0]["team"] == "A" and t["points"].sum() == 3 and t["played"].sum() == 2
    t0 = table_at(m.iloc[:0], "X", teams)                     # before kick-off: every club listed on 0
    assert len(t0) == 4 and (t0["points"] == 0).all()
    fx = fixtures_left(before, teams, promoted=["D"])
    assert len(fx) == 4 * 3 - 1 and ("A", "B") not in set(zip(fx.home_team, fx.away_team))
    assert fx.loc[fx.home_team == "D", "home_promoted"].all()
    eq = equal_strength({"base": 0.1, "home": 0.2, "rho": 0.0, "prom_att": 0.3, "prom_def": 0.2,
                         "att": {"A": 1.0}, "dfn": {"A": 1.0}})
    assert eq["att"] == {} and eq["dfn"] == {} and eq["prom_att"] == 0 and eq["base"] == 0.1
    # two snapshots of a two-club toy season: A ends first
    h = pd.DataFrame({"league": "epl", "season": "X", "team": ["A", "B"] * 2, "final_pos": [1, 2] * 2,
                      "snapshot": pd.to_datetime(["2020-01-01"] * 2 + ["2020-01-08"] * 2),
                      "p_title": [0.4, 0.6, 0.9, 0.1], "eq_p_title": [0.5] * 4, "matches_played": [0, 0, 1, 1],
                      **{c: [0.0] * 4 for c in ("p_top4", "eq_p_top4", "p_relegation", "eq_p_relegation")}})
    b = brier_by_season(h).set_index("event").loc["title"]
    assert b["model"] == pytest.approx((0.36 + 0.36 + 0.01 + 0.01) / 4) and b["equal"] == pytest.approx(0.25)
    c = champion_story(h)[0]
    assert c["champion"] == "A" and c["preseason_favourite"] == "B" and c["favourite_from_snapshot"] == 2
    assert c["preseason_p_title"] == pytest.approx(0.4) and c["favourite_from_matches_played"] == 1


def test_synergy_shrinks_to_expectation_without_history():
    from src.models.compatibility.synergy import credibility_rate, synergy_lift, team_scale
    assert credibility_rate(j=5.0, m=0.0, e=2.0) == pytest.approx(2.0)          # no history -> expectation
    assert credibility_rate(j=5.0, m=1e9, e=2.0) == pytest.approx(5.0, rel=1e-6)  # long history -> own rate
    assert np.isnan(synergy_lift(np.array([1.0]), np.array([90.0]), np.array([0.0]))[0])
    assert team_scale([(2.0, 1.0, 1.0, 90.0), (2.0, 1.0, 1.0, 90.0)]) == pytest.approx(2.0)


# ---------------------------------------------------------------- Phase A: data quality, leagues
def test_goals_from_events_counts_own_goals_and_skips_shootout():
    from src.data.data_quality import goals_from_events
    events = [
        {"period": 1, "type": {"name": "Shot"}, "team": {"name": "A"}, "shot": {"outcome": {"name": "Goal"}}},
        {"period": 2, "type": {"name": "Shot"}, "team": {"name": "A"}, "shot": {"outcome": {"name": "Saved"}}},
        {"period": 2, "type": {"name": "Own Goal For"}, "team": {"name": "B"}},
        {"period": 2, "type": {"name": "Own Goal Against"}, "team": {"name": "A"}},
        {"period": 5, "type": {"name": "Shot"}, "team": {"name": "B"}, "shot": {"outcome": {"name": "Goal"}}},
    ]
    assert goals_from_events(events) == {"A": 1, "B": 1}


def test_max_on_pitch_treats_substitution_as_a_swap():
    from src.data.data_quality import max_on_pitch
    starters = [(0.0, 90.0)] * 10 + [(0.0, 60.0)]
    assert max_on_pitch(starters + [(60.0, 90.0)]) == 11
    assert max_on_pitch(starters + [(59.0, 90.0)]) == 12


def test_missing_fixtures_of_a_double_round_robin():
    from src.data.data_quality import missing_fixtures
    m = pd.DataFrame({"home_team": ["A", "B", "A", "C", "B"], "away_team": ["B", "A", "C", "A", "C"]})
    teams, missing, duplicated = missing_fixtures(m)
    assert teams == ["A", "B", "C"] and missing == [("C", "B")] and duplicated == []


def test_multi_league_loader_keeps_leagues_apart():
    from src.data.multi_league import built, load
    if len(built()) < 2:
        pytest.skip("fewer than two 2015/16 leagues built")
    m = load("matches.csv")
    assert m["match_id"].is_unique
    assert set(m["league_key"]) == set(built())
    assert (m.groupby("league_key")["home_team"].nunique() == 20).all()


# ---------------------------------------------------------------- Phase A: expected threat, fingerprints
def _toy_actions(rows):
    cols = ["type", "x", "y", "end_x", "end_y", "success", "set_piece", "penalty", "xg"]
    return pd.DataFrame(rows, columns=cols)


def test_xt_value_iteration_on_a_two_cell_pitch():
    """Left cell always passes right; right cell shoots half the time (xG 0.2), else passes back left."""
    from src.models.value.xt import fit_xt
    rows = ([("pass", 10, 40, 100, 40, True, False, False, 0.0)] * 4 +
            [("shot", 100, 40, np.nan, np.nan, False, False, False, 0.2)] * 2 +
            [("pass", 100, 40, 10, 40, True, False, False, 0.0)] * 2)
    g = fit_xt(_toy_actions(rows), nx=2, ny=1, tol=1e-12, max_iter=1000)
    # right: v = 0.5 * 0.2 + 0.5 * left;  left: v = right  ->  v = 0.2
    assert g["xt"][1] == pytest.approx(0.2, abs=1e-6)
    assert g["xt"][0] == pytest.approx(0.2, abs=1e-6)
    assert g["s"][1] == pytest.approx(0.5) and g["m"][0] == pytest.approx(1.0)


def test_xt_ignores_set_pieces_and_penalties_and_values_only_completed_moves():
    from src.models.value.xt import fit_xt, value_actions
    rows = [("pass", 10, 40, 100, 40, True, False, False, 0.0),
            ("shot", 100, 40, np.nan, np.nan, False, False, False, 0.3),
            ("shot", 100, 40, np.nan, np.nan, False, False, True, 0.76),     # penalty: ignored
            ("pass", 10, 40, 100, 40, True, True, False, 0.0)]                # corner/free kick: ignored
    g = fit_xt(_toy_actions(rows), nx=2, ny=1)
    assert g["n_shot"][1] == 1 and g["n_move"][0] == 1
    moves = _toy_actions([("pass", 10, 40, 100, 40, True, False, False, 0.0),
                          ("pass", 10, 40, 100, 40, False, False, False, 0.0),
                          ("carry", 100, 40, 10, 40, True, False, False, 0.0)])
    v = np.asarray(value_actions(moves, g["xt"], nx=2, ny=1), float)
    assert v[0] == pytest.approx(g["xt"][1] - g["xt"][0])
    assert v[1] == 0 or np.isnan(v[1])            # a failed pass adds nothing
    assert v[2] == pytest.approx(-v[0])            # moving the ball back loses the same threat


def test_reid_ranks_find_the_same_player_and_respect_groups():
    from src.models.scouting.fingerprint import reid_ranks
    rng = np.random.default_rng(0)
    cand = rng.normal(size=(6, 4))
    query = cand[[2, 4]] + rng.normal(scale=1e-3, size=(2, 4))
    ranks = reid_ranks(query, cand, ["c", "e"], list("abcdef"))
    assert list(ranks) == [1, 1]
    swapped = reid_ranks(cand[[4]], cand, ["c"], list("abcdef"))          # 'c' queried with e's profile
    assert swapped[0] > 1
    twin = cand.copy()
    twin[4] = cand[2] * 1.0 + 1e-2                     # 'e' (group Y) looks almost exactly like 'c' (group X)
    q = twin[[4]]                                      # so the query lands closest to 'e', then 'c'
    assert reid_ranks(q, twin, ["c"], list("abcdef"))[0] == 2
    assert reid_ranks(q, twin, ["c"], list("abcdef"), ["X"], list("XXXYYY"))[0] == 1   # 'e' is not a rival


def test_four_league_artifacts_are_consistent():
    from src.config import PROJECT_ROOT
    value = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
    scout = PROJECT_ROOT / "artifacts" / "cross_league" / "scouting"
    if not (scout / "profiles.parquet").exists():
        pytest.skip("four-league artifacts not built")
    import json
    grids = json.load(open(value / "xt_grids.json", encoding="utf-8"))
    xt = np.array(grids["pooled"]["xt"])
    assert xt.shape == (16 * 12,) and (xt >= 0).all() and xt.max() < 1
    assert xt.reshape(12, 16)[:, -1].mean() > xt.reshape(12, 16)[:, 0].mean()   # danger rises towards goal
    prof = pd.read_parquet(scout / "profiles.parquet")
    assert (prof["minutes"] >= 900).all() and not prof.duplicated(["league_key", "player_id"]).any()
    reid = json.load(open(scout / "reid.json", encoding="utf-8"))
    full = reid["feature_sets"]["full"]["all_candidates"]
    assert full["top1_ci95"][0] <= full["top1"] <= full["top1_ci95"][1]
    assert full["top1"] > full["chance_top1"]


def test_clock_label_formats_stoppage_time():
    from src.features.match_timeline import clock_label
    assert clock_label(1, 22) == "23'" and clock_label(1, 46) == "45+2'"
    assert clock_label(2, 89) == "90'" and clock_label(2, 92) == "90+3'"


def test_match_timeline_goals_reconcile_with_official_scores():
    from src.config import PROJECT_ROOT
    d = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"
    if not (d / "meta.parquet").exists():
        pytest.skip("match timelines not built")
    meta, goals = pd.read_parquet(d / "meta.parquet"), pd.read_parquet(d / "goals.parquet")
    n = goals.groupby(["match_id", "team"]).size()
    home = [n.get((m, t), 0) for m, t in zip(meta["match_id"], meta["home_team"])]
    away = [n.get((m, t), 0) for m, t in zip(meta["match_id"], meta["away_team"])]
    assert home == meta["home_score"].tolist() and away == meta["away_score"].tolist()
    assert (meta["half_time"] > 40).all() and (meta["total"] > meta["half_time"] + 40).all()


def test_pair_threat_keeps_only_completed_open_play_passes_with_a_receiver():
    from src.features.pair_threat import match_passes

    def ev(i, **kw):
        base = {"type": {"name": "Pass"}, "period": 1, "location": [50.0, 40.0], "team": {"name": "A"},
                "player": {"id": 1, "name": "P1"}}
        base["pass"] = {"recipient": {"id": 2, "name": "P2"}, "end_location": [80.0, 40.0], **kw.pop("p", {})}
        return {**base, **kw}
    events = [ev(0),                                                        # kept
              ev(1, p={"outcome": {"name": "Incomplete"}}),                 # failed
              ev(2, p={"type": {"name": "Corner"}}),                        # set piece
              ev(3, p={"recipient": None}),                                 # no receiver
              ev(4, period=5)]                                              # shoot-out period
    rows = match_passes(events)
    assert rows == [("A", 1, "P1", 2, "P2", 50.0, 40.0, 80.0, 40.0)]


def test_team_style_test_recovers_a_monotone_relation():
    from src.models.scouting.fingerprint import TEAM_FEATURES, team_style_test
    rng = np.random.default_rng(1)
    feats = list(TEAM_FEATURES)
    base = rng.normal(size=len(feats))
    teams = pd.DataFrame([{"league_key": "L1", "team": "T0", **dict(zip(feats, base))}] +
                         [{"league_key": "L2", "team": f"T{k}", **dict(zip(feats, base + k * rng.normal(size=len(feats))))}
                          for k in range(1, 7)])
    # player k moves from T0 to Tk; his fingerprint turns further the more different Tk is
    idx, rows = [], []
    for k in range(1, 7):
        idx += [("L1", k), ("L2", k)]
        rows += [[1.0, 0.0], [np.cos(k / 4), np.sin(k / 4)]]
    zall = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["league_key", "player_id"]))
    team_of = {**{("L1", k): "T0" for k in range(1, 7)}, **{("L2", k): f"T{k}" for k in range(1, 7)}}
    movers = [(k, "L1", "L2") for k in range(1, 7)]
    res = team_style_test(movers, zall, teams, team_of, np.random.default_rng(0))
    assert res["n_players"] == 6
    dist = [r["team_style_distance"] for r in res["players"]]
    change = [r["fingerprint_change"] for r in res["players"]]
    assert change == sorted(change)
    from scipy.stats import spearmanr
    assert res["spearman"] == pytest.approx(spearmanr(dist, change)[0])


def test_role_scores_use_the_role_order_of_the_probability_columns():
    from src.models.scouting.roles import ROLES, scores
    y = np.array(["ST", "CB", "W"])
    probs = np.zeros((3, len(ROLES)))
    for i, r in enumerate(y):
        probs[i, ROLES.index(r)] = 0.9
        probs[i, (ROLES.index(r) + 1) % len(ROLES)] = 0.1
    s = scores(y, probs)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == pytest.approx(3 / len(ROLES))
    assert s["log_loss"] == pytest.approx(-np.log(0.9), rel=1e-3)


def test_game_state_minutes_and_shot_states():
    from src.features.game_state import build_table, shot_states, team_minutes
    meta = pd.DataFrame([{"match_id": 1, "league_key": "L", "home_team": "H", "away_team": "A", "total": 90.0,
                          "half_time": 45.0}])
    goals = pd.DataFrame([{"match_id": 1, "team": "H", "elapsed": 30.5}, {"match_id": 1, "team": "A", "elapsed": 60.2}])
    tm = team_minutes(meta, goals)
    h = tm[tm["team"] == "H"].set_index("minute")["state"]
    assert h[30] == "level" and h[31] == "leading" and h[60] == "leading" and h[61] == "level"
    a = tm[tm["team"] == "A"].set_index("minute")["state"]
    assert a[31] == "trailing" and a[61] == "level"
    shots = pd.DataFrame([{"match_id": 1, "team": "H", "elapsed": 30.5, "xg": 0.4},    # the goal itself: level
                          {"match_id": 1, "team": "H", "elapsed": 30.9, "xg": 0.1},    # just after: leading
                          {"match_id": 1, "team": "A", "elapsed": 50.0, "xg": 0.2}])   # A behind: trailing
    ss = shot_states(shots, goals, meta).sort_values("elapsed")
    assert ss["state"].tolist() == ["level", "leading", "trailing"]
    threat = pd.DataFrame([{"match_id": 1, "team": "H", "minute": 10, "xt_pos": 0.3},
                           {"match_id": 1, "team": "A", "minute": 40, "xt_pos": 0.2}])
    t = build_table(meta, goals, threat, shots)
    assert t.groupby("team")["minutes"].sum().tolist() == [90, 90]
    assert t["shots_for"].sum() == 3 == t["shots_against"].sum()
    # A's shot while trailing counts against H while H is leading
    hl = t[(t["team"] == "H") & (t["state"] == "leading")]
    assert hl["shots_against"].sum() == 1 and hl["xg_against"].sum() == pytest.approx(0.2)
    assert t.loc[(t["team"] == "A") & (t["state"] == "trailing"), "xt_for"].sum() == pytest.approx(0.2)


def _app_path():
    """Dashboard modules import each other as top-level modules (as `streamlit run app/...` does)."""
    import sys
    from src.config import PROJECT_ROOT
    app = str(PROJECT_ROOT / "app")
    if app not in sys.path:
        sys.path.insert(0, app)


def test_opposition_league_table_and_shot_origin():
    _app_path()
    from views.opponent import league_table, origin
    meta = pd.DataFrame([
        {"match_id": 1, "league_key": "L", "home_team": "A", "away_team": "B", "home_score": 2, "away_score": 0},
        {"match_id": 2, "league_key": "L", "home_team": "B", "away_team": "C", "home_score": 1, "away_score": 1},
        {"match_id": 3, "league_key": "L", "home_team": "C", "away_team": "A", "home_score": 3, "away_score": 1},
        {"match_id": 4, "league_key": "X", "home_team": "A", "away_team": "Z", "home_score": 9, "away_score": 0}])
    t = league_table(meta, "L")
    assert t.loc["A", ["played", "w", "l", "pts", "gf", "ga"]].tolist() == [2, 1, 1, 3, 3, 3]
    assert t.loc["C", "pts"] == 4 and t.loc["C", "pos"] == 1 and t.loc["B", "pos"] == 3
    s = pd.DataFrame({"play_pattern": ["Regular Play", "From Corner", "From Counter", "From Throw In", "Regular Play",
                                       "From Free Kick"],
                      "penalty": [False, False, False, False, True, False],
                      "set_piece": [False, False, False, False, True, True]})
    assert list(origin(s)) == ["Open play", "Corner / free kick", "Counter-attack", "Open play", "Penalty",
                               "Corner / free kick"]


def test_expected_points_goal_distribution_and_outcomes():
    from src.models.value.expected_points import goal_distribution, outcome_probs
    d = goal_distribution([0.5, 0.5])
    assert d.tolist() == pytest.approx([0.25, 0.5, 0.25])
    assert goal_distribution([]).tolist() == [1.0]
    # one sure goal against nothing: a certain win
    assert outcome_probs([1.0], []) == pytest.approx((1.0, 0.0, 0.0))
    w, dr, l = outcome_probs([0.3], [0.3])
    assert w == pytest.approx(0.3 * 0.7) and l == pytest.approx(0.3 * 0.7) and dr == pytest.approx(0.49 + 0.09)
    assert w + dr + l == pytest.approx(1.0)


def test_map_recall_at_k_is_one_for_an_identical_map():
    from src.models.scouting.embedding import recall_at_k
    X = np.random.default_rng(0).normal(size=(40, 2))
    U = X / np.linalg.norm(X, axis=1, keepdims=True)   # on the unit circle cosine and euclidean neighbours coincide
    assert recall_at_k(U, U, k=5) == pytest.approx(1.0)


def test_regains_use_the_first_open_play_action_and_count_set_pieces_both_ways():
    from src.features.regains import possession_starts, set_pieces, zone
    a = pd.DataFrame({
        "match_id": [1] * 7, "index": [1, 2, 3, 4, 5, 6, 7], "possession": [1, 1, 2, 3, 3, 4, 5],
        "team": ["A", "A", "B", "A", "A", "B", "A"],
        "x": [30.0, 50.0, 90.0, 119.0, 100.0, 60.0, 110.0], "y": [40.0] * 7,
        "play_pattern": ["Regular Play", "Regular Play", "From Counter", "From Corner", "From Corner",
                         "From Goal Kick", "From Free Kick"],
        "possession_xg": [0.0, 0.0, 0.2, 0.1, 0.1, 0.0, 0.05]})
    st = possession_starts(a)
    assert st["x"].tolist() == [30.0, 90.0]          # first action only; corner, goal kick, free kick dropped
    assert len(possession_starts(a, open_play=False)) == 5
    assert zone([0, 119.9, 10], [0, 79.9, 10]).tolist() == [0, 95, 13]
    sp = set_pieces(a, pd.Series({"A": 1, "B": 1})).set_index("team")
    assert sp.loc["A", "corners_pm"] == 1 and sp.loc["A", "corner_xg_per"] == pytest.approx(0.1)
    assert sp.loc["A", "free_kick_xg_per"] == pytest.approx(0.05)
    assert "B" not in sp.index or np.isnan(sp.loc["B"].get("corners_pm", np.nan))


def test_season_sim_ranks_by_points_then_goal_difference_and_matches_xpts():
    from src.models.value.season_sim import draw_goals, rank, simulate_league
    pts = np.array([[3, 6], [3, 6], [9, 0]])
    gd = np.array([[1, 0], [2, 5], [0, -9]])
    gf = np.array([[1, 1], [1, 1], [1, 1]])
    assert rank(pts, gd, gf).tolist() == [[3, 2], [2, 1], [1, 3]]
    rng = np.random.default_rng(0)
    assert draw_goals([], rng, 5).tolist() == [0] * 5
    assert draw_goals([1.0, 1.0], rng, 5).tolist() == [2] * 5
    meta = pd.DataFrame({"match_id": [1, 2], "home_team": ["A", "B"], "away_team": ["B", "A"]})
    shots = pd.DataFrame({"match_id": [1, 1, 2], "team": ["A", "B", "B"], "xg": [0.6, 0.2, 0.3]})
    teams, p, f, a, pos = simulate_league(meta, shots, rng, n=20000)
    # mean points = xPts: match 1, A wins 0.48, draws 0.44; match 2, A loses 0.3, draws 0.7
    assert p[teams.index("A")].mean() == pytest.approx(3 * 0.48 + 0.44 + 0.7, abs=0.05)
    assert (f[0] - a[0] == -(f[1] - a[1])).all()


def test_club_seasons_aggregates_shares_positions_and_halves():
    from src.models.match_outcome.club_seasons import aggregate, games_per_season, halves, season_table
    rows = []
    for k in range(38):          # A beats B at home, B beats A away... alternating results, fixed shot counts
        a_win = k % 2 == 0
        for team, opp, gf, ga in (("A", "B", 2 if a_win else 0, 0 if a_win else 1),
                                  ("B", "A", 0 if a_win else 1, 2 if a_win else 0)):
            rows.append({"season": "2020/21", "date": f"2020-{1 + k // 28:02d}-{1 + k % 28:02d}", "match_key": k,
                         "team": team, "opponent": opp, "goals_for": gf, "goals_against": ga,
                         "points": 3 if gf > ga else 0 if gf < ga else 1,
                         "shots_for": 12 if team == "A" else 8, "shots_against": 8 if team == "A" else 12,
                         "shots_on_target_for": 6 if team == "A" else 2, "shots_on_target_against": 2 if team == "A" else 6,
                         "corners_for": 5, "corners_against": 5, "yellows_for": 1, "reds_for": 0,
                         "market_p_win": 0.5, "market_p_draw": 0.25, "xg_for": np.nan, "xg_against": np.nan})
    tm = pd.DataFrame(rows)
    assert games_per_season(tm).tolist() == [2]                     # two clubs: a full season is 2 games
    t = season_table(tm, full=38).set_index("team")
    assert t.loc["A", "Pts"] == 19 * 3 and t.loc["B", "Pts"] == 19 * 3
    assert t.loc["A", "pos"] == 1 and t.loc["B", "pos"] == 2       # equal points, A has the better goal difference
    assert t.loc["A", "tsr"] == pytest.approx(0.6) and t.loc["A", "sotr"] == pytest.approx(0.75)
    assert t.loc["A", "conversion"] == pytest.approx(38 / (6 * 38))
    assert t.loc["A", "mkt_xpts"] == pytest.approx(38 * 1.75) and np.isnan(t.loc["A", "xg_for"])
    assert t.loc["A", "pdo"] + t.loc["B", "pdo"] == pytest.approx(200)   # two-team league: luck sums to average
    assert t["complete"].all() and not t["curtailed"].any()
    h = halves(tm, full=38)
    assert h[("P", 1)].tolist() == [19, 19] and h[("P", 2)].tolist() == [19, 19]
    assert aggregate(tm, ["team"])["P"].tolist() == [38, 38]


def test_club_seasons_full_season_length_and_curtailed_ranking():
    """18 clubs -> 34 games; a past season nobody finished is flagged curtailed and ranked on points per game."""
    from src.models.match_outcome.club_seasons import games_per_season, season_table
    clubs = [f"C{i}" for i in range(18)]
    tm = pd.DataFrame({"season": ["2019/20"] * 18 + ["2020/21"] * 18, "team": clubs * 2,
                       "date": "2020-01-01", "match_key": range(36), "opponent": "x", "points": 0,
                       "goals_for": 0, "goals_against": 0, "shots_for": 1, "shots_against": 1,
                       "shots_on_target_for": 1, "shots_on_target_against": 1, "corners_for": 0,
                       "corners_against": 0, "yellows_for": 0, "reds_for": 0, "market_p_win": 0.3,
                       "market_p_draw": 0.3, "xg_for": np.nan, "xg_against": np.nan})
    assert games_per_season(tm).tolist() == [34, 34]
    # 2019/20 stopped early: C0 ends on 12 pts from 4 games (3.0 per game), C1 on 13 pts from 5 (2.6 per game)
    extra = []
    for team, n, pts in (("C0", 3, 3), ("C1", 4, 3)):
        for k in range(n):
            extra.append({**tm.iloc[0].to_dict(), "team": team, "match_key": 100 + len(extra), "points": pts,
                          "goals_for": 1})
    tm = pd.concat([tm, pd.DataFrame(extra)], ignore_index=True)
    tm.loc[(tm["season"] == "2019/20") & tm["team"].isin(["C0", "C1"]), "points"] = 3
    tm.loc[(tm["season"] == "2019/20") & (tm["team"] == "C1") & (tm["match_key"] == 1), "points"] = 1
    st = season_table(tm)
    old = st[st["season"] == "2019/20"].set_index("team")
    assert old["curtailed"].all() and not st[st["season"] == "2020/21"]["curtailed"].any()  # latest = in progress
    assert old.loc["C0", "ppg"] > old.loc["C1", "ppg"] and old.loc["C0", "Pts"] < old.loc["C1", "Pts"]
    assert old.loc["C0", "pos"] == 1 and old.loc["C1", "pos"] == 2       # ranked on points per game, not points



def test_fan_player_pizza_says_top_share_and_draws_every_measure():
    import sys
    from pathlib import Path
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from views import players

    assert players.top_share(99.6) == "top 1 %"         # never "better than 100 %"
    assert players.top_share(100.0) == "top 1 %"
    assert players.top_share(50.0) == "top 50 %"
    assert players.top_share(90.4) == "top 10 %"
    me = pd.Series({p: 10.0 * i for i, (p, _, _) in enumerate(players.PIZZA)} | {"group": "MID"})
    rows = players.pizza_rows(me)
    assert len(rows) == len(players.PIZZA) == 11
    fig = players.pizza(me)
    bars = [t for t in fig.data if t.type == "barpolar"]
    assert sorted(t.name for t in bars) == sorted(players.GROUP_COLOR)
    assert sum(len(t.r) for t in bars) == 11
    assert players._plain("Getting into<br>the box") == "Getting into the box"
