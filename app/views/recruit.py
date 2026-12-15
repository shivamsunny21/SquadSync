"""Replace a player: style look-alikes for a departing player across four leagues, with the style of each
candidate's current team next to the style of the buying team (2015/16)."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import BLUE, GRID, INK, INK2, MUTED, RED, rgba, style_figure
from views.scout import PCT_METRICS, ZX, ZY, zone_map

N_SHORTLIST = 15


def fit_map(c, leaving, team):
    fig = go.Figure()
    for lg in cl.LEAGUES:
        d = c[c["league"] == lg]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["similarity"], y=d["team_sim"], mode="markers", name=lg,
            marker=dict(size=8 + d["minutes"] / 160, color=rgba(cl.LEAGUE_COLOR[lg], 0.8),
                        line=dict(color="#0e1117", width=1)),
            customdata=np.stack([d["display_name"], d["team"], d["minutes"], d["xt_p90"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>plays like " + ui.esc(leaving) +
                          ": %{x:.2f}<br>team plays like " + ui.esc(team) + ": %{y:.2f}<br>%{customdata[2]:.0f} min · "
                          "xT %{customdata[3]:.3f}/90<extra></extra>"))
    for _, r in c.head(8).iterrows():
        fig.add_annotation(x=r["similarity"], y=r["team_sim"], text=ui.esc(r["display_name"].split()[-1]),
                           showarrow=False, yshift=13, font=dict(size=11, color=INK2))
    fig.add_hline(0, line=dict(color=GRID, dash="dot"))
    fig.update_layout(xaxis_title=f"style similarity to {ui.esc(leaving)} (player fingerprint)",
                      yaxis_title=f"candidate's team plays like {ui.esc(team)}")
    return style_figure(fig, 440)


def gap_bars(cand, leaving):
    rows = [(lab, float(cand.get(p, np.nan)) - float(leaving.get(p, np.nan))) for p, _, lab in PCT_METRICS]
    rows = [r for r in rows if not np.isnan(r[1])]
    fig = go.Figure(go.Bar(
        x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h", marker_line_width=0, width=0.62,
        marker_color=[BLUE if r[1] >= 0 else RED for r in rows],
        text=[f"{r[1]:+.0f}" for r in rows], textposition="outside", textfont=dict(color=INK2, size=11),
        cliponaxis=False, hovertemplate="%{y}: %{x:+.0f} percentile points<extra></extra>"))
    lim = max(10.0, max(abs(r[1]) for r in rows) * 1.25)
    fig.add_vline(0, line_color=INK2, line_width=1)
    fig.update_layout(xaxis=dict(range=[-lim, lim], title="candidate minus departing player, percentile points"),
                      yaxis=dict(autorange="reversed"), bargap=0.3)
    return style_figure(fig, 420), sum(r[1] > 0 for r in rows), len(rows)



def _role(position):
    """Listed position as a role of the role classifier (wing-backs merged into full-backs)."""
    return "FB" if position == "WB" else position

def render(ctx):
    title, q = "Replace a player", "Who could replace a departing player — and who comes from a team that plays like yours?"
    if not cl.ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    ui.page_header(title, q, context=[cl.CONTEXT, "style fingerprints · team style"], tag_keys=("sb", "stat", "hyp"))
    ui.plain(ctx, "Pick a team and a player who is leaving. SquadSync lists players from four leagues who play the most "
                  "like him (where they get the ball, how they pass, carry, shoot and defend). It can also favour "
                  "players whose current team plays like the buying team — that part is a reasonable guess, not "
                  "something the data has proven.")
    body(ctx)


def body(ctx):
    """The page below its header; also the 'Replace a player' tab of the fans' Players page. Fans get the tested
    part only (ranked by how alike the players play, all four leagues, >= 1,200 minutes); the team-style term, the
    filters and the candidate comparison sit behind 'More'."""
    fan = ui.is_fan()
    allp = cl.players().reset_index(drop=True)
    ts = cl.team_style()
    teams = sorted(ts["team"])
    default_team = ctx.get("team") if ctx.get("team") in teams else "Arsenal"
    with ui.toolbar("recruit"):
        c1, c2 = st.columns([1, 1.3])
        team = c1.selectbox("Buying team", teams, index=teams.index(default_team), key="rc_team",
                            format_func=lambda t: f"{t} ({cl.LEAGUE_SHORT[ts.set_index('team').loc[t, 'league']]})")
        squad = allp[allp["team"] == team].sort_values("xt_p90", ascending=False)
        squad = squad[squad["group"].isin(["ATT", "MID", "DEF"])]
        if squad.empty:
            st.info("No outfield player of this team has 900 minutes.")
            return
        names = squad["label"].tolist()
        leaving_label = c2.selectbox("Player leaving", names, key=f"rc_leaving_{team}",
                                     help="Outfield players with ≥ 900 minutes, ranked by xT added per 90.")
        if fan:
            leagues, min_min, weight = cl.LEAGUES, 1200, 0.0
            same_role = st.toggle("Same role only", key="rc_role",
                                  help="Only players listed in the same role as the leaving player (e.g. defensive "
                                       "midfielder rather than any midfielder).")
        else:
            c3, c4, c5, c6 = st.columns([2.0, 1.1, 1.1, 0.9])
            leagues = c3.multiselect("Search in", cl.LEAGUES, default=cl.LEAGUES, key="rc_leagues")
            min_min = c4.slider("Minimum minutes", 900, 3000, 1200, 100, key="rc_min")
            weight = c5.slider("Weight on team style", 0.0, 0.5, 0.25, 0.05, key="rc_w",
                               help="0 = rank purely by player similarity. Team style is a hypothesis about easier "
                                    "adaptation, not a tested predictor.")
            same_role = c6.toggle("Same role only", key="rc_role",
                                  help="Only players listed in the same role as the departing player (e.g. defensive "
                                       "midfielder rather than any midfielder). Wing-backs count as full-backs.")
    leaving = allp[allp["label"] == leaving_label].iloc[0]
    idx = int(allp.index[allp["label"] == leaving_label][0])
    sims = cl.similar(allp, idx, n=len(allp), same_group=True, exclude_team=True)
    tsim = cl.team_similarity(leaving["league_key"], team)
    c = sims.merge(tsim, on=["league_key", "team"], how="left")
    c = c[c["league"].isin(leagues or cl.LEAGUES) & (c["minutes"] >= min_min)]
    role = _role(leaving["position"])
    rj = cl.roles()
    role_name = rj["role_labels"].get(role, role) if rj else role
    if same_role:
        c = c[c["position"].map(_role) == role]
    if c.empty:
        st.info("No candidates match these filters.")
        return
    c["fit"] = (1 - weight) * c["similarity"] + weight * c["team_sim"]
    c = c.sort_values("fit", ascending=False).reset_index(drop=True)
    short = c.head(N_SHORTLIST)
    by_sim = c.sort_values("similarity", ascending=False)
    pure = by_sim.iloc[0]
    home_lg = by_sim[by_sim["league"] == leaving["league"]]
    style_pick = by_sim.head(N_SHORTLIST).sort_values("team_sim", ascending=False).iloc[0]
    better = short[short["xt_p90"] > leaving["xt_p90"]]
    if fan:
        ui.takeaways([
            ("Plays most like him", f"{ui.esc(pure['display_name'])} · {ui.esc(pure['team'])}",
             f"style match {pure['similarity']:.2f} (1 = identical), {pure['league']}"),
            (f"Closest in the {leaving['league']}",
             f"{ui.esc(home_lg.iloc[0]['display_name'])} · {ui.esc(home_lg.iloc[0]['team'])}" if len(home_lg) else "—",
             f"style match {home_lg.iloc[0]['similarity']:.2f}, no change of league" if len(home_lg) else ""),
            ("Moves the ball into danger more", f"{len(better)} of {len(short)}",
             f"players on the list do it more often than {ui.esc(leaving['display_name'])}"),
        ], title=f"Replacing {leaving['display_name']}")
        _fan_list(short, leaving, same_role, role_name)
        box = ui.more("More: team style and a side-by-side comparison with any candidate", "rc_more")
        if box is not None:
            with box:
                _detail(c, short, leaving, team)
        _limits()
        return
    ui.takeaways([
        ("Closest like-for-like", f"{ui.esc(pure['display_name'])} · {ui.esc(pure['team'])}",
         f"style similarity {pure['similarity']:.2f} ({cl.LEAGUE_SHORT[pure['league']]})"),
        (f"Closest in the {leaving['league']}",
         f"{ui.esc(home_lg.iloc[0]['display_name'])} · {ui.esc(home_lg.iloc[0]['team'])}" if len(home_lg) else "—",
         f"similarity {home_lg.iloc[0]['similarity']:.2f}, no change of league" if len(home_lg)
         else "league not in the search"),
        (f"Team plays most like {team}", f"{ui.esc(style_pick['display_name'])} · {ui.esc(style_pick['team'])}",
         f"among the {N_SHORTLIST} closest players: team style {style_pick['team_sim']:+.2f}, "
         f"player {style_pick['similarity']:.2f}"),
        ("Adds more threat", f"{len(better)} of {len(short)}",
         f"shortlisted players have a higher xT per 90 than {ui.esc(leaving['display_name'])} "
         f"({leaving['xt_p90']:.3f})"),
    ])
    a, b = st.columns([1.3, 1])
    with a:
        with ui.panel(f"Shortlist to replace {ui.esc(leaving['display_name'])}",
                      f"Ranked by {1 - weight:.2f} × player similarity + {weight:.2f} × team-style similarity "
                      f"({'same role: ' + role_name if same_role else 'same position group'}, other teams, "
                      f"≥ {min_min:,} minutes).", key="rc_list"):
            view = short[["display_name", "team", "league", "position", "minutes", "similarity", "team_sim",
                          "xt_p90", "end_product_p90"]].rename(columns={
                "display_name": "Player", "team": "Team", "league": "League", "position": "Pos", "minutes": "Min",
                "similarity": "Plays like", "team_sim": "Team style", "xt_p90": "xT/90",
                "end_product_p90": "npxG+xA/90"})
            st.dataframe(view, hide_index=True, height=440, column_config={
                "Plays like": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Team style": st.column_config.NumberColumn(format="%+.2f"),
                "Min": st.column_config.NumberColumn(format="%.0f"),
                "xT/90": st.column_config.NumberColumn(format="%.3f"),
                "npxG+xA/90": st.column_config.NumberColumn(format="%.2f")})
            st.download_button("Download shortlist (CSV)", view.round(4).to_csv(index=False).encode("utf-8"),
                               file_name=f"squadsync_replace_{leaving['display_name'].replace(' ', '_')}.csv",
                               mime="text/csv", icon=":material/download:", key="rc_dl")
    with b:
        _fit_panel(c, leaving, team)
    _inspect(short, leaving)
    _limits()


def _fan_list(short, leaving, same_role, role_name):
    with ui.panel(f"Players who could replace {ui.esc(leaving['display_name'])}",
                  f"Ranked by how alike they play ({'same role: ' + role_name if same_role else 'same position group'},"
                  " other teams, four leagues, at least 1,200 minutes). 1 = identical style.", key="rc_list"):
        view = short[["display_name", "team", "league", "position", "minutes", "similarity"]].rename(columns={
            "display_name": "Player", "team": "Team", "league": "League", "position": "Pos", "minutes": "Minutes",
            "similarity": "Style match"})
        st.dataframe(view, hide_index=True, height=440, column_config={
            "Style match": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "Minutes": st.column_config.NumberColumn(format="%.0f")})


def _detail(c, short, leaving, team):
    """Fans' 'More': the team-style map (a hypothesis) and the candidate comparison."""
    _fit_panel(c, leaving, team)
    _inspect(short, leaving)


def _fit_panel(c, leaving, team):
    with ui.panel("Plays like him, and from a team that plays like yours?",
                  "Top 40 candidates. Right = closer in style to the departing player; up = their current team's "
                  "season style is closer to the buying team's (cosine of 17 team measures). Size = minutes. The "
                  "team-style idea is a hypothesis, not tested.", key="rc_map"):
        st.plotly_chart(fit_map(c.head(40), leaving["display_name"], team), key="rc_map_fig")


def _inspect(short, leaving):
    opts = short["label"].tolist()
    pick = st.selectbox("Inspect a candidate", opts, key=f"rc_pick_{leaving['league_key']}_{leaving['player_id']}")
    cand = short[short["label"] == pick].iloc[0]
    fig, up, n = gap_bars(cand, leaving)
    l2, r2 = st.columns([1, 1.2])
    with l2:
        with ui.panel(f"{ui.esc(cand['display_name'])} is higher on {up} of {n} measures",
                      f"Percentile of {ui.esc(cand['display_name'])} minus percentile of "
                      f"{ui.esc(leaving['display_name'])}, both within the {cl.GROUP_LABEL[leaving['group']]} of four "
                      "leagues. Blue = candidate higher.", key="rc_gap"):
            st.plotly_chart(fig, key="rc_gap_fig")
    with r2:
        overlap = sum(min(float(cand[f"zone_{i}"]), float(leaving[f"zone_{i}"])) for i in range(ZX * ZY))
        zmax = max(max(float(cand[f"zone_{i}"]), float(leaving[f"zone_{i}"])) for i in range(ZX * ZY))
        with ui.panel(f"They have the ball in the same places {overlap * 100:.0f} % of the time",
                      "Share of passes, carries and shots starting in each 20 × 20-yard zone; attacking left → right.",
                      key="rc_zone"):
            for r, nm in [(leaving, "departing"), (cand, "candidate")]:
                st.markdown(f"<div class='ss-note'><b>{ui.esc(r['display_name'])}</b> ({nm}) · "
                            f"{ui.esc(r['team'])} · {r['minutes']:,.0f} min</div>", unsafe_allow_html=True)
                st.plotly_chart(zone_map(r, zmax), key=f"rc_zone_{nm}")


def _limits():
    h = cl.reid().get("team_style_hypothesis")
    test = (f" An exploratory check on the {h['n_players']} players who changed league mid-season: how much their "
            f"fingerprint changed barely tracks how different the new team's style was (Spearman {h['spearman']:.2f}, "
            f"95 % CI [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]) — <b>inconclusive</b>, far too few players."
            if h else "")
    ui.limitation("Style similarity is validated (the fingerprint re-identifies 39 % of players among 1,198 — see "
                  "Scout); the team-style axis is a <b>hypothesis</b> that players adapt more easily to a team that "
                  f"plays like their old one, and is not established by this data.{test} Age, fee, wages, contract, "
                  "injuries and character are not in the data. 2015/16 only.")
