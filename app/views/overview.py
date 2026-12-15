import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import data_access as da
import ui
from src.viz.pitch import BLUE, ORANGE, style_figure

MODULES = [
    # url, icon, title, one-line purpose, tags
    ("player", "person", "Player profile",
     "Role radar, per-90 percentiles against same-position peers, similar players and best observed partners.",
     ("desc", "proxy")),
    ("compatibility", "handshake", "Player compatibility",
     "Role-aware pair score, relational GNN and pair synergy, tested on later matches within each team.",
     ("gnn", "rule")),
    ("chemistry", "hub", "Team chemistry",
     "Weighted passing networks: centrality, strong / weak / underused links and player-removal scenarios.",
     ("graph",)),
    ("formation", "grid_view", "Formation engine",
     "Transparent ranking of five formations for a squad, objective and opponent, with weight sensitivity.",
     ("rule",)),
    ("team-style", "compare_arrows", "Team style comparison",
     "Possession, pressing, width and chance quality of any two teams, ranked against the whole dataset.",
     ("desc",)),
    ("xg", "sports_soccer", "Expected goals",
     "Neural and gradient-boosted xG from pre-shot features and freeze frames, against a logistic baseline.",
     ("nn", "ml")),
    ("league", "leaderboard", "Title race 2026/27",
     "Big five leagues: Dixon-Coles team ratings, a rolling forecast scored against bookmaker odds and a season "
     "simulation.",
     ("stat", "fd")),
    ("seasons", "timeline", "Club seasons 2015–2027",
     "Any club of the big five leagues, twelve seasons: points, shot shares, finishing and saves, points vs the "
     "market — and what repeats.",
     ("stat", "fd")),
    ("replication", "science", "Replication study",
     "The same pipeline on Leverkusen 2023/24 and the full Premier League 2015/16: which findings survive?",
     ("sb",)),
    ("scout", "person_search", "Scout · four leagues",
     "Threat-based ratings and style look-alikes for 1,366 players across the Premier League, La Liga, Serie A "
     "and Ligue 1 2015/16.", ("stat", "desc")),
    ("recruit", "swap_horiz", "Replace a player",
     "Shortlist for a departing player across four leagues: style look-alikes, same-role filter, team-style lens.",
     ("desc", "hyp")),
    ("player-map", "bubble_chart", "Player universe",
     "All 1,366 style fingerprints on one map, coloured by role, league or threat, with any player's look-alikes.",
     ("desc",)),
    ("threat", "bolt", "Expected threat (xT)",
     "Where the ball is dangerous, which teams create and concede threat, and the momentum of any match.",
     ("stat",)),
    ("match", "stadium", "Match centre",
     "Any of 1,517 matches: score vs chances, result probabilities from the shots, momentum, xG race, every shot.",
     ("stat",)),
    ("opponent", "assignment", "Opposition report",
     "One page per team: season story, shots for and against, how chances start, behaviour when behind, "
     "threat network and key players.", ("stat",)),
    ("xpts", "casino", "Expected points",
     "Points vs the points each team's chances deserved, and whether xG predicts the rest of a season.",
     ("stat",)),
    ("league-dna", "scatter_plot", "League DNA",
     "80 teams of four leagues on one style map: how the leagues differ and which teams play alike.",
     ("desc",)),
    ("data-quality", "fact_check", "Data quality",
     "Every check run on the four-league data: goals vs official scores, missing fixtures, lineups.",
     ("sb",)),
]
WORD = {"better": "better", "tied": "tied", "worse": "worse"}


def _within(strat, target, method):
    return strat["targets"][target]["methods"].get(method) if strat else None


def _headlines(team_count):
    """Headline number per module, read from the artifacts (missing artifacts are skipped)."""
    out = {}
    prof = da.compat("season_role_profiles.csv")
    if prof is not None:
        out["player"] = (f"{int((prof['season_minutes'] >= 900).sum()):,}", "players with 900+ minutes")
    r = _within(da.compat("stratified_metrics.json"), "defence", "rgcn_defence")
    if r:
        out["compatibility"] = (f"{r['within_graph_auc']:.3f}", "R-GCN within-team AUC · defence")
    rows = da.manifest().get("rows", {})
    if rows.get("passes.csv"):
        out["chemistry"] = (f"{rows['passes.csv']:,}", "completed passes analysed")
    out["formation"] = ("1,000", "weight draws per ranking")
    out["team-style"] = (f"{team_count}", "teams on one percentile scale")
    xm = da.xg("metrics.json")
    if xm:
        ext = xm["results"]["ext"]
        best = max((k for k in ext if k != "statsbomb_xg_reference"), key=lambda k: ext[k]["roc_auc"])
        out["xg"] = (f"{ext[best]['roc_auc']:.3f}", "best AUC on the unseen season")
    dc = da.match_outcome("metrics.json")
    if dc:
        o = dc["test"]["overall"]
        out["league"] = (f"{o['dixon_coles']['rps']:.3f}", f"RPS · market {o['market_average_odds']['rps']:.3f}")
    cs = da.match_outcome("club_seasons/club_seasons.json")
    if cs:
        n_lg = len(cs.get("leagues") or {"epl": 1})
        out["seasons"] = (f"{len(cs['seasons'])}", f"seasons × {n_lg} league{'s' if n_lg > 1 else ''}, "
                                                   f"{cs['seasons'][0]} → {cs['seasons'][-1]}")
    graphs = [da.other_dataset(d, "compatibility/metrics.json") for d in ("leverkusen_2023_24", "epl_2015_16")]
    if all(graphs):
        out["replication"] = (f"{graphs[0]['split']['test']['graphs']} → {graphs[1]['split']['test']['graphs']}",
                              "test graphs, Leverkusen → Premier League")
    if cl.ready():
        rid = cl.reid()["feature_sets"]["full"]["all_candidates"]
        out["scout"] = (f"{rid['top1'] * 100:.0f} %", f"of players re-identified among {rid['n_candidates']:,}")
        out["threat"] = (f"{cl.validation()['n_valued_moves'] / 1e6:.1f} M", "passes and carries valued")
        out["league-dna"] = (f"{len(cl.team_style())}", "teams on one style map")
        out["recruit"] = (f"{len(cl.players()):,}", "candidates in four leagues")
        out["match"] = (f"{len(cl.timeline('meta')):,}" if cl.timeline_ready() else "—", "matches to explore")
        pm, pmj = cl.player_map()
        if pmj:
            out["player-map"] = (f"{pmj['trustworthiness_k10']:.3f}", "map trustworthiness (1 = no false neighbours)")
        gs = cl.game_state()
        if gs:
            out["opponent"] = (f"{gs['within_match']['trailing_vs_level']['share_diff'] * 100:+.0f} pts",
                               "threat share when a team falls behind")
        ep = cl.expected_points()
        if ep:
            lei = [x for x in ep["luckiest"] if x[1] == "Leicester City"]
            out["xpts"] = (f"{lei[0][2]:+.1f}" if lei else f"{ep['season_points_vs_xpts_r']:.2f}",
                           "Leicester's points above xPts" if lei else "r, points vs xPts")
    q = cl.quality()
    if q:
        checks = [c for d in q["datasets"] for c in d["checks"]]
        out["data-quality"] = (f"{sum(c['status'] == 'pass' for c in checks)} / {len(checks)}", "data checks pass")
    return out


def _model_findings():
    """'What the models found': one verdict per model family, computed from the saved metrics."""
    items = []
    strat = da.compat("stratified_metrics.json")
    if strat:
        v, nums = {}, []
        for t in ("attack", "defence"):
            rg, vol = _within(strat, t, f"rgcn_{t}"), _within(strat, t, f"individual_volume_{t}")
            if rg and vol:
                v[t] = ui.verdict(rg["within_graph_diff_vs_individual_volume_ci95"])
                nums.append(f"{t} {rg['within_graph_auc']:.3f} vs {vol['within_graph_auc']:.3f}")
        if len(v) == 2:
            head = ("R-GCN beats individual volume" if set(v.values()) == {"better"}
                    else f"R-GCN: {WORD[v['attack']]} on attack, {WORD[v['defence']]} on defence")
            items.append(("Pair model · within team", head,
                          "Within-team AUC on later matches, " + " · ".join(nums) + " (individual volume)."))
        mp = [(_within(strat, t, f"rgcn_{t}"), _within(strat, t, f"mlp_no_message_passing_{t}")) for t in
              ("attack", "defence")]
        if all(a and b for a, b in mp):
            gain = any(a["within_graph_auc"] > b["within_graph_auc"] + 0.01 for a, b in mp)
            items.append(("Message passing", "A small gain — check the intervals" if gain else
                          "No gain over the same network without it",
                          " · ".join(f"{t} {a['within_graph_auc']:.3f} vs {b['within_graph_auc']:.3f}"
                                     for t, (a, b) in zip(("attack", "defence"), mp)) + " (R-GCN vs MLP)."))
    xm = da.xg("metrics.json")
    if xm:
        ext, diffs = xm["results"]["ext"], xm["results"].get("ext_paired_diff_vs_logreg_ci95", {})
        best = max((k for k in ext if k not in ("statsbomb_xg_reference", "logreg_all_features")),
                   key=lambda k: ext[k]["roc_auc"])
        name = {"gradient_boosting": "Gradient boosting", "gradient_boosting_isotonic": "Gradient boosting",
                "mlp": "Neural MLP", "logreg_distance_angle": "Distance + angle"}.get(best, best)
        vs = (f" — {ui.verdict_html(ui.verdict(diffs[best]['roc_auc']))} vs logistic regression"
              if best in diffs else "")
        items.append(("Expected goals", f"{name} {ext[best]['roc_auc']:.3f} AUC",
                      f"On the season the models never saw{vs}. StatsBomb's own model: "
                      f"{ext['statsbomb_xg_reference']['roc_auc']:.3f}."))
    dc = da.match_outcome("metrics.json")
    if dc:
        o = dc["test"]["overall"]
        base_v = ui.verdict(o["base_rate"]["diff_vs_dixon_coles_ci95"]["rps"], higher_is_better=False)
        mkt_v = ui.verdict(o["market_average_odds"]["diff_vs_dixon_coles_ci95"]["rps"], higher_is_better=False)
        head = ("Beats the base rate, not the market" if base_v == "worse" and mkt_v == "better"
                else f"RPS {o['dixon_coles']['rps']:.4f}")
        items.append(("Match model · league", head,
                      f"Dixon-Coles RPS {o['dixon_coles']['rps']:.4f} · market {o['market_average_odds']['rps']:.4f}"
                      f" · base rate {o['base_rate']['rps']:.4f} on {dc['test']['n_matches']:,} test matches."))
    return items


def _league_findings():
    """'What the four-league analysis found', computed from the cross-league artifacts."""
    if not cl.ready():
        return []
    items = []
    loo = cl.validation().get("leave_one_league_out", {})
    cis = [v["shot"]["diff_xt_other_vs_distance_ci95"] for v in loo.values() if "shot" in v]
    if cis:
        better = sum(lo > 0 for lo, hi in cis)
        aucs = [v["shot"]["auc_xt_other_leagues"] for v in loo.values()]
        dist = [v["shot"]["auc_distance_to_goal"] for v in loo.values()]
        items.append(("Expected threat (xT)", "No better than distance to goal" if better == 0 else
                      f"Beats distance to goal in {better} of {len(cis)} leagues",
                      f"Ranking whether a possession produces a shot (grid fitted on the other three leagues): AUC "
                      f"{min(aucs):.3f}–{max(aucs):.3f} vs {min(dist):.3f}–{max(dist):.3f} for distance alone."))
    rid = cl.reid()["feature_sets"]["full"]["all_candidates"]
    items.append(("Style fingerprints", f"{rid['top1'] * 100:.0f} % re-identified",
                  f"A player's first half of the season finds his own second half among {rid['n_candidates']:,} "
                  f"candidates (chance {rid['chance_top1'] * 100:.2f} %)."))
    gs = cl.game_state()
    if gs:
        w = gs["within_match"]["trailing_vs_level"]
        items.append(("Score effects", f"Trailing teams: {w['share_diff'] * 100:+.1f} pts of threat share",
                      f"Same team, same match, behind vs level [{w['share_diff_ci95'][0] * 100:.1f}, "
                      f"{w['share_diff_ci95'][1] * 100:.1f}]; observational, not causal."))
    _, tt, sj = cl.season_sim()
    if sj:
        e = sj["leagues"]["epl_2015_16"]
        items.append(("Season replays", f"{ui.esc(e['champion'])} win {e['champion_p_title'] * 100:.0f} % of titles",
                      f"Premier League replayed {sj['n_sim']:,} times from its shots' xG; "
                      f"{ui.esc(e['most_likely_champion'])} {e['its_p_title'] * 100:.0f} %. Chances, not a forecast."))
    return items


def _module_card(ctx, url, icon, title, text, tag_keys, headline):
    with st.container(border=True, key=f"mod_{url.replace('-', '_')}", height="stretch"):
        st.markdown(f":material/{icon}: **{title}**")
        num = (f'<div class="ss-mod-num">{headline[0]}<span>{ui.esc(headline[1])}</span></div>'
               if headline else "")
        st.markdown(f'<p class="ss-mod-text">{ui.esc(text)}</p>{num}'
                    f'<div>{"".join(ui.tag_html(k) for k in tag_keys)}</div>', unsafe_allow_html=True)
        st.space("stretch")
        ui.page_link(ctx, url, "Open")


def _kpis(ts, team, full):
    t = ts[ts["team"] == team].sort_values("match_date")
    n = len(t)
    w, d, lo = (int((t["points"] == p).sum()) for p in (3, 1, 0))
    gf, ga = int(t["goals_for"].sum()), int(t["goals_against"].sum())
    roll = 5 if n >= 10 else 3

    def vs(value, col, fmt="+.2f"):
        return dict(delta=f"{value - ts[col].mean():{fmt}}", delta_description="vs league avg") if full else {}

    ppm, xgf, xga = t["points"].mean(), t["xg"].mean(), t["xg_against"].mean()
    ui.kpis([
        dict(label="Points per match", value=f"{ppm:.2f}", **vs(ppm, "points"),
             chart_data=t["points"].rolling(roll, min_periods=1).mean().round(2).tolist(), chart_type="area",
             help=f"Sparkline: {roll}-match rolling average over the season."),
        dict(label="Record (W-D-L)", value=f"{w}-{d}-{lo}", help=f"{n} matches"),
        dict(label="Goals for – against", value=f"{gf}–{ga}", delta=f"{gf - ga:+d}", delta_description="goal difference",
             chart_data=(t["goals_for"] - t["goals_against"]).cumsum().tolist(), chart_type="line",
             help="Sparkline: cumulative goal difference."),
        dict(label="xG for per match", value=f"{xgf:.2f}", **vs(xgf, "xg"),
             chart_data=t["xg"].rolling(roll, min_periods=1).mean().round(2).tolist(), chart_type="line",
             help=f"StatsBomb xG (reference model). Sparkline: {roll}-match rolling average."),
        dict(label="xG against per match", value=f"{xga:.2f}", **vs(xga, "xg_against"),
             **({"delta_color": "inverse"} if full else {}),
             chart_data=t["xg_against"].rolling(roll, min_periods=1).mean().round(2).tolist(), chart_type="line",
             help=f"StatsBomb xG conceded. Lower is better. Sparkline: {roll}-match rolling average."),
    ])
    return t


# ---------------------------------------------------------------------------
# Fan home: what is happening now, where to start, and a few true surprises
# ---------------------------------------------------------------------------

FAN_START = [
    # url, icon, question, what you get
    ("league", "leaderboard", "How is the season going?",
     "The 2026/27 table of any big-five league, each team's chance of the title, top four or relegation, and any "
     "matchup."),
    ("seasons", "timeline", "How has my club changed?",
     "Twelve seasons of any club in the big five leagues: points, how much of the game it had, and whether it beat "
     "expectations."),
    ("match", "stadium", "What really happened in that match?",
     "Pick any of 1,517 matches: who had the better chances, the momentum, every shot."),
    ("players", "person_search", "Who plays like him?",
     "Any of 1,366 players of 2015/16: what he was good at, who plays like him and who could replace him."),
    ("xpts", "casino", "Lucky or good?",
     "Which teams got more points than their chances deserved — Leicester 2015/16 included."),
    ("learn", "school", "What do xG and xT mean?",
     "Every number in the app in one sentence, plus how far you can trust it."),
]


def _form_html(tr, team, season, n=5):
    m = tr[(tr["team"] == team) & (tr["season"] == season)].sort_values("date").tail(n)
    col = {"W": "#0aac23", "D": "#8a93a3", "L": "#e24d4d"}
    chips = "".join(
        f'<span title="{ui.esc(r.opponent)} ({r.venue}) {int(r.goals_for)}–{int(r.goals_against)}" '
        f'style="display:inline-block;min-width:1.7rem;text-align:center;padding:.15rem .3rem;margin-right:.25rem;'
        f'border-radius:5px;background:{col[r.result]};color:#0e1117;font-weight:700;font-size:.8rem">{r.result}</span>'
        for r in m.itertuples())
    detail = " · ".join(f"{ui.esc(r.opponent)} {int(r.goals_for)}–{int(r.goals_against)}" for r in m.itertuples())
    return chips, detail


LEAGUE_NAMES = da.LEAGUE_NAMES


def _open_club_history(ctx, league, team):
    """Open Club seasons on this league and club (the page reads these widget keys)."""
    page = ctx.get("pages", {}).get("seasons")
    if page is not None:
        st.session_state["cs_league"] = league
        st.session_state[f"cs_team_{league}"] = team
        st.switch_page(page)


def _open_title_race(ctx, league, team):
    """Open Table & title race on this league with this club highlighted (the page reads these widget keys)."""
    page = ctx.get("pages", {}).get("league")
    if page is not None:
        st.session_state["lg_league"] = league
        st.session_state[f"lg_focus_{league}"] = team
        st.switch_page(page)


def _season_now(ctx):
    """This season for any club of the five leagues: standing and form from football-data.co.uk results; title and
    top-four chances where that league's season simulation has been built."""
    cs, res = da.match_outcome("club_seasons/season_table.csv"), da.match_outcome("club_seasons/club_seasons.json")
    if cs is None or res is None:
        return
    if "league" not in cs:
        cs = cs.assign(league="epl")
    season = cs["season"].max()
    now = cs[cs["season"] == season]
    options = [(lg, t) for lg in LEAGUE_NAMES for t in sorted(now[now["league"] == lg]["team"])]
    want = ctx.get("team")
    default = next((o for o in options if o[1] == want), None) or next((o for o in options if o[1] == "Arsenal"),
                                                                       options[0])
    head_l, head_r = st.columns([2, 1.2])
    with head_r:
        lg, team = st.selectbox("Club", options, index=options.index(default), key="fh_club",
                                format_func=lambda o: f"{o[1]} · {LEAGUE_NAMES[o[0]]}", label_visibility="collapsed",
                                help="Any club in the big five leagues this season.")
    latest = (res.get("leagues") or {}).get(lg, res).get("latest_match_date", res["latest_match_date"])
    with head_l:
        ui.section(f"This season · {LEAGUE_NAMES[lg]} {season}", f"results through {latest}")
    r = now[(now["league"] == lg) & (now["team"] == team)].iloc[0]
    n_clubs = int((now["league"] == lg).sum())
    cards = [
        dict(label="Position", value=ui.ordinal(int(r["pos"])), help=f"of {n_clubs}; points, then goal difference, "
                                                                    "then goals"),
        dict(label="Points", value=f"{int(r['Pts'])}", help=f"from {int(r['P'])} matches"),
        dict(label="Won-drawn-lost", value=f"{int(r['W'])}-{int(r['D'])}-{int(r['L'])}",
             help=f"goals {int(r['GF'])}–{int(r['GA'])}"),
    ]
    sim = da.match_outcome("season_simulation.csv", lg)
    in_sim = sim is not None and team in set(sim["team"])
    if in_sim:
        sm = sim.set_index("team").loc[team]
        cards += [dict(label="Title chance", value=ui.chance(sm['p_title']),
                       help="Share of simulated finishes of the season in which the team ends first (Dixon-Coles "
                            "ratings)."),
                  dict(label="Top-four chance", value=ui.chance(sm['p_top4']),
                       help="Share of simulated finishes in the top four.")]
    else:
        cards.append(dict(label="Shots-on-target share", value=f"{r['sotr'] * 100:.0f} %",
                          help="Share of the shots on target in this club's matches so far; 50 % = even. It repeats "
                               "within a season, so it says more about the team than a few results."))
    ui.kpis(cards)
    tr = da.team_results(lg)
    if tr is not None:
        chips, detail = _form_html(tr, team, season)
        st.markdown(f'<div style="margin:.4rem 0 .2rem 0"><span style="color:var(--ss-ink-2);font-size:.8rem;'
                    f'margin-right:.5rem">Last five (oldest → newest)</span>{chips}<span style="color:var(--ss-ink-3);'
                    f'font-size:.78rem;margin-left:.4rem">{detail}</span></div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        if in_sim:
            if st.button(f"{LEAGUE_NAMES[lg]} table and title race", icon=":material/leaderboard:", key="fh_race",
                         type="tertiary"):
                _open_title_race(ctx, lg, team)
        else:
            st.caption(f"Title-race simulation not built for {LEAGUE_NAMES[lg]} yet.")
    with b:
        if st.button(f"{team}, season by season", icon=":material/timeline:", key="fh_hist", type="tertiary"):
            _open_club_history(ctx, lg, team)


def _did_you_know():
    items = []
    try:
        _, _, j = cl.season_sim()
        e = j["leagues"]["epl_2015_16"]
        items.append(("Leicester 2015/16", f"Won the title in {e['champion_p_title'] * 100:.0f} % of replays",
                      f"Play that season {j['n_sim']:,} times with the same chances: {ui.esc(e['most_likely_champion'])} "
                      f"win it {e['its_p_title'] * 100:.0f} % of the time."))
    except Exception:  # noqa: BLE001
        pass
    try:
        v = da.match_outcome("title_race_validation.json")
        c = min(v["champions"], key=lambda c: c["preseason_p_title"])
        items.append((f"{c['champion']} {c['season']}", f"{ui.chance(c['preseason_p_title'])} title chance in August",
                      f"Champions of {LEAGUE_NAMES[c['league']]} all the same. Replaying that season week by week, "
                      f"the model only made them favourites for good on "
                      f"{pd.Timestamp(c['favourite_from_date']):%d %b %Y}."
                      if c["favourite_from_date"] else
                      f"Champions of {LEAGUE_NAMES[c['league']]} all the same."))
    except Exception:  # noqa: BLE001
        pass
    try:
        s = cl.timeline("shots")
        pen = s[s["penalty"].astype(bool)]["xg"].mean()
        far = s[(~s["penalty"].astype(bool)) & (s["x"] < 102)]["xg"].median()
        items.append(("A penalty vs a long shot", f"{pen:.2f} vs {far:.2f} goals",
                      f"Average xG of a penalty and of the typical shot from outside the box ({len(s):,} shots, four "
                      "leagues)."))
    except Exception:  # noqa: BLE001
        pass
    try:
        j = da.match_outcome("club_seasons/club_seasons.json")
        j = j.get("pooled") or j
        items.append(("Hot finishing fades", "It rarely lasts",
                      "A club that scores with an unusual share of its shots on target in the first half of a season "
                      "mostly does not keep it up (correlation with the second half "
                      f"{j['repeatability']['conversion']['r']:.2f}); its share of the shots on target does carry on "
                      f"({j['repeatability']['sotr']['r']:.2f}). {j['n_club_seasons_in_halves_test']:,} club-seasons, "
                      "five leagues."))
    except Exception:  # noqa: BLE001
        pass
    try:
        w = cl.game_state()["within_match"]["trailing_vs_level"]
        items.append(("Falling behind", f"{w['share_diff'] * 100:+.0f} % more of the attacking",
                      "In the same match, a team that is losing has a bigger share of the dangerous attacking than "
                      "while the score was level (percentage points of the match's threat, 2015/16)."))
    except Exception:  # noqa: BLE001
        pass
    try:
        r = cl.reid()["feature_sets"]["full"]["all_candidates"]
        items.append(("Style is personal", f"{r['top1'] * 100:.0f} % recognised",
                      f"From half a season of play, a player's style picks out his own other half among "
                      f"{r['n_candidates']:,} players."))
    except Exception:  # noqa: BLE001
        pass
    return items


def fan_home(ctx):
    met = da.match_outcome("club_seasons/club_seasons.json")
    meta = ([f"Big five league results to {met['latest_match_date']}"] if met else []) + [
        "1,517 matches with every pass and shot (2015/16)", "Real data only — nothing invented"]
    ui.hero("Football, explained with real data",
            "See how your team is doing right now, relive any of 1,517 matches pass by pass, find players who play "
            "alike — and learn what xG and the other numbers really mean.", eyebrow="SquadSync", meta=meta)
    _season_now(ctx)
    ui.section("Start here", "pick a question")
    for start in range(0, len(FAN_START), 3):
        row = FAN_START[start:start + 3]
        for col, (url, icon, title, text) in zip(st.columns(3), row):
            with col:
                _module_card(ctx, url, icon, title, text, (), None)
    ui.takeaways(_did_you_know(), title="Did you know?")
    st.caption("Want the models, methods and validation behind every number? Switch the sidebar to Analyst view. "
               "Data: StatsBomb Open Data (2015/16 events) and football-data.co.uk (results, local use).")


def render(ctx):
    if not ctx.get("coach"):
        return fan_home(ctx)
    full = da.is_full_season()
    team = ui.focus_team(ctx)
    label = da.SHORT_LABEL.get(da.DATASET, da.DATASET)
    ts = da.csv("team_match_stats.csv")
    rows = da.manifest().get("rows", {})
    n_teams, n_matches = ts["team"].nunique(), ts["match_id"].nunique()

    meta = [f"{n_matches:,} matches · {n_teams} teams", f"{rows.get('passes.csv', 0):,} passes",
            f"xG trained on {rows.get('xg_pool_shots.csv', 0):,} shots from other competitions"]
    dc_meta = da.match_outcome("metrics.json")
    if dc_meta:
        meta.append(f"League results to {dc_meta['data']['last']}")
    ui.hero("Football tactical intelligence",
            "Graph models, neural and gradient-boosted xG, pair synergy and transparent decision support on real event "
            "data. Every number here is computed from the project's files, and every model is scored on matches it "
            "never saw.", eyebrow=f"SquadSync · {label}", meta=meta)
    ui.plain(ctx, "SquadSync turns raw match events (every pass, shot and tackle) into explainable insights: who fits "
                  "with whom, how a team's passing depends on key players, how likely a shot was to be scored, which "
                  "formation suits the squad, and how the current season of the big five leagues may end.")

    ui.section(f"{ui.esc(team)} at a glance", f"{label} · change the team in the sidebar")
    t = _kpis(ts, team, full)
    if not full and team != da.PRIMARY_TEAM:
        ui.limitation(f"Single-team release: {ui.esc(team)} appears in {len(t)} match(es), all against "
                      f"{ui.esc(da.PRIMARY_TEAM)}.")

    ui.takeaways(_model_findings(), title="What the models found")
    ui.takeaways(_league_findings(), title="What the four-league analysis found")

    ui.section("Explore the modules")
    heads = _headlines(n_teams)
    for start in range(0, len(MODULES), 4):
        for col, (url, icon, title, text, tag_keys) in zip(st.columns(4), MODULES[start:start + 4]):
            with col:
                _module_card(ctx, url, icon, title, text, tag_keys, heads.get(url))

    ahead = int((t["xg"] > t["xg_against"]).sum())
    with ui.panel(f"{ui.esc(da.short(team))} created the better chances (higher xG) in {ahead} of {len(t)} matches",
                  "StatsBomb xG per match: for above zero, against below. Hover a bar for opponent, venue and score.",
                  key="timeline"):
        fig = go.Figure()
        res = t["points"].map({3: "W", 1: "D", 0: "L"})
        custom = t[["opponent", "goals_for", "goals_against", "venue"]].assign(res=res, xga=t["xg_against"]).to_numpy()
        hover = "%{x}<br>%{customdata[4]} vs %{customdata[0]} (%{customdata[3]}) %{customdata[1]}–%{customdata[2]}"
        fig.add_bar(x=t["match_date"], y=t["xg"], name="xG for", marker_color=BLUE, customdata=custom,
                    hovertemplate=hover + "<br>xG for %{y:.2f}<extra></extra>")
        fig.add_bar(x=t["match_date"], y=-t["xg_against"], name="xG against", marker_color=ORANGE, customdata=custom,
                    hovertemplate=hover + "<br>xG against %{customdata[5]:.2f}<extra></extra>")
        fig.update_layout(barmode="relative", bargap=0.25, yaxis_title="xG", hovermode="closest")
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(style_figure(fig, 320))
        with ui.details("Match-by-match table"):
            view = t[["match_date", "opponent", "venue", "goals_for", "goals_against", "xg", "xg_against",
                      "pass_share", "ppda", "high_press_share"]].rename(columns={
                "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "goals_for": "GF",
                "goals_against": "GA", "xg": "xG", "xg_against": "xGA", "pass_share": "Pass share %", "ppda": "PPDA",
                "high_press_share": "High press %"})
            st.dataframe(view, hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.2f")
                for c in ["xG", "xGA", "Pass share %", "PPDA", "High press %"]})

    ui.section("Scope and limits")
    a, b = st.columns(2)
    with a:
        ui.evidence([
            f"<b>Event data:</b> {ui.esc(da.PRIMARY_LABEL)}. Raw JSON cached locally under data/raw/.",
            "<b>Why 2015/16 for the Premier League?</b> It is the only full Premier League season in free event "
            "data. Current-season analysis on the League page uses match results (football-data.co.uk), which "
            "contain goals, shots and odds but no passes.",
            "<b>Splits:</b> every model is scored on matches it never saw — chronological for the graph models, "
            "grouped by match plus an unseen season for xG, and a week-by-week rolling forecast for Dixon-Coles.",
        ])
    with b:
        if full:
            ui.limitation("One season (2015/16) of one league. Player and team findings describe that season, not "
                          "current squads.")
        else:
            ui.limitation("A single-team release: the focus team is complete, but every opponent appears in only one "
                          "or two matches, so opponent profiles and pooled evaluations are biased. Switch to the "
                          "Premier League dataset for a full league.")
        ui.limitation("Event data records on-ball actions only. Off-ball runs are never measured; where needed they "
                      "are approximated by clearly labelled event-derived proxies.")
    st.caption("Treat every model output as experimental decision support. Status labels and full methods are in "
               "docs/METHODOLOGY.md.")
