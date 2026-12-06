import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, INK2, ORANGE, style_figure


def _within(strat, target, method):
    return strat["targets"][target]["methods"].get(method) if strat else None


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
    ("league", "leaderboard", "Premier League 2026/27",
     "Dixon-Coles team ratings, a rolling forecast scored against bookmaker odds and a season simulation.",
     ("stat", "fd")),
    ("replication", "science", "Replication study",
     "The same pipeline on Leverkusen 2023/24 and the full Premier League 2015/16: which findings survive?",
     ("sb",)),
]


def _headlines(team_count):
    """Headline number per module, read from the artifacts (None when the artifact is missing)."""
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
    graphs = [da.other_dataset(d, "compatibility/metrics.json") for d in ("leverkusen_2023_24", "epl_2015_16")]
    if all(graphs):
        out["replication"] = (f"{graphs[0]['split']['test']['graphs']} → {graphs[1]['split']['test']['graphs']}",
                              "test graphs, Leverkusen → Premier League")
    return out


def _module_card(ctx, url, icon, title, text, tag_keys, headline):
    with st.container(border=True, key=f"mod_{url.replace('-', '_')}"):
        st.markdown(f":material/{icon}: **{title}**")
        num = (f'<div class="ss-mod-num">{headline[0]}<span>{ui.esc(headline[1])}</span></div>'
               if headline else "")
        st.markdown(f'<p class="ss-mod-text">{ui.esc(text)}</p>{num}'
                    f'<div>{"".join(ui.tag_html(k) for k in tag_keys)}</div>', unsafe_allow_html=True)
        page = ctx.get("pages", {}).get(url)
        if page is not None:
            st.page_link(page, label="Open", icon=":material/arrow_forward:", icon_position="right")


def render(ctx):
    full = da.is_full_season()
    focus = da.PRIMARY_TEAM
    label = da.SHORT_LABEL.get(da.DATASET, da.DATASET)

    ts = da.csv("team_match_stats.csv")
    team = ts[ts["team"] == focus].sort_values("match_date")
    man = da.manifest()
    rows = man.get("rows", {})
    w, d, lo = (int((team["points"] == p).sum()) for p in (3, 1, 0))
    n_teams = ts["team"].nunique()
    n_matches = ts["match_id"].nunique()

    meta = [f"{n_matches:,} matches · {n_teams} teams", "StatsBomb Open Data", f"Focus team: {ui.esc(focus)}"]
    dc_meta = da.match_outcome("metrics.json")
    if dc_meta:
        meta.append(f"League results to {dc_meta['data']['last']}")
    ui.header("Football tactical intelligence",
              "Graph models, neural and gradient-boosted xG, pair synergy and transparent decision support on real "
              "event data. Every number on these pages is computed from the files listed in the sidebar, and every "
              "model is scored on matches it never saw.",
              eyebrow=f"SquadSync · {label}", meta=meta)

    c = st.columns(6)
    c[0].metric("Matches", f"{n_matches:,}",
                help="Full league season" if full else "Single-team release: every match of the focus team")
    c[1].metric(f"{da.short(focus)} record", f"{w}-{d}-{lo}", help=f"{focus}: wins-draws-losses")
    c[2].metric("Goals for / against", f"{int(team['goals_for'].sum())} / {int(team['goals_against'].sum())}",
                help=focus)
    c[3].metric("xG for / against", f"{team['xg'].sum():.1f} / {team['xg_against'].sum():.1f}",
                help=f"{focus}: StatsBomb xG (reference model) summed over the season.")
    c[4].metric("Passes analysed", f"{rows.get('passes.csv', 0):,}")
    c[5].metric("xG training shots", f"{rows.get('xg_pool_shots.csv', 0):,}",
                help="Open men's competitions in StatsBomb data, excluding the competition being analysed.")

    ui.plain(ctx, "SquadSync turns raw match events (every pass, shot and tackle) into explainable insights: who "
                  "fits with whom, how a team's passing structure depends on key players, how likely a shot was to be "
                  "scored, which formation suits the squad, and how the current Premier League season may end.")

    st.markdown("#### Explore the modules")
    heads = _headlines(n_teams)
    for start_i in range(0, len(MODULES), 4):
        cols = st.columns(4)
        for col, (url, icon, title, text, tag_keys) in zip(cols, MODULES[start_i:start_i + 4]):
            with col:
                _module_card(ctx, url, icon, title, text, tag_keys, heads.get(url))

    st.markdown(f"#### {focus}: season timeline")
    fig = go.Figure()
    res = team["points"].map({3: "W", 1: "D", 0: "L"})
    custom = team[["opponent", "goals_for", "goals_against", "venue"]].assign(res=res, xga=team["xg_against"]).to_numpy()
    fig.add_bar(x=team["match_date"], y=team["xg"], name="xG for", marker_color=BLUE, customdata=custom,
                hovertemplate="%{x}<br>%{customdata[4]} vs %{customdata[0]} (%{customdata[3]}) "
                              "%{customdata[1]}–%{customdata[2]}<br>xG for %{y:.2f}<extra></extra>")
    fig.add_bar(x=team["match_date"], y=-team["xg_against"], name="xG against", marker_color=ORANGE,
                customdata=custom,
                hovertemplate="%{x}<br>%{customdata[4]} vs %{customdata[0]} (%{customdata[3]}) "
                              "%{customdata[1]}–%{customdata[2]}<br>xG against %{customdata[5]:.2f}<extra></extra>")
    fig.update_layout(barmode="relative", bargap=0.25, yaxis_title="xG (against drawn below zero)",
                      hovermode="closest")
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(style_figure(fig, 330))
    st.caption("Bars: StatsBomb xG for (up) and against (down) per match. Hover shows result and score.")

    with st.expander("Match-by-match table", expanded=False):
        view = team[["match_date", "opponent", "venue", "goals_for", "goals_against", "xg", "xg_against",
                     "pass_share", "ppda", "high_press_share"]].rename(columns={
            "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "goals_for": "GF", "goals_against": "GA",
            "xg": "xG", "xg_against": "xGA", "pass_share": "Pass share %", "ppda": "PPDA",
            "high_press_share": "High press %"})
        st.dataframe(view, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                           for c in ["xG", "xGA", "Pass share %", "PPDA", "High press %"]})

    st.markdown("#### Scope, evidence and limitations")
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
    st.markdown(f'<p style="color:{INK2};font-size:.8rem">Treat every model output as experimental decision '
                'support. Status labels and full methods are in docs/METHODOLOGY.md.</p>', unsafe_allow_html=True)
