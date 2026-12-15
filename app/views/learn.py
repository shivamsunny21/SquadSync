"""Learn the numbers: every measure used in SquadSync, in one line for fans and in full for analysts — how it is
computed here, how well it worked on these data (read from the saved results, never typed in), and what to watch
out for."""

import numpy as np
import streamlit as st

import cross_league as cl
import data_access as da
import ui

GROUPS = ["Chances & goals", "Moving the ball", "Results, luck & prediction", "Team style", "Players",
          "Models & statistics"]


def _safe(fn):
    """A validation sentence from the artifacts, or None when they are not built (the page must never fail)."""
    try:
        return fn()
    except Exception:  # noqa: BLE001 - any missing or older artifact just hides the sentence
        return None


def _shots_fact():
    s = cl.timeline("shots")
    pen = s[s["penalty"].astype(bool)]["xg"].mean()
    out = s[(~s["penalty"].astype(bool)) & (s["x"] < 102)]["xg"].median()
    box = s[(~s["penalty"].astype(bool)) & (s["x"] >= 102)]["xg"].median()
    return (f"In the four 2015/16 leagues ({len(s):,} shots) a penalty was worth {pen:.2f} xG on average; the typical "
            f"(median) shot was {box:.2f} inside the box and {out:.2f} from outside it.")


def _xg_check():
    ext = da.xg("metrics.json")["results"]["ext"]
    best = max((k for k in ext if k != "statsbomb_xg_reference"), key=lambda k: ext[k]["roc_auc"])
    return (f"{da.SHORT_LABEL.get(da.DATASET, da.DATASET)}: SquadSync's own xG models, tested on a season they never "
            f"saw: best AUC {ext[best]['roc_auc']:.3f} "
            f"({best.replace('_', ' ')}); StatsBomb's model on the same shots {ext['statsbomb_xg_reference']['roc_auc']:.3f}.")


def _xt_check():
    loo = cl.validation()["leave_one_league_out"]
    a = [v["shot"]["auc_xt_other_leagues"] for v in loo.values()]
    d = [v["shot"]["auc_distance_to_goal"] for v in loo.values()]
    r = cl.validation()["split_half_reliability"]["metrics"]["xt"]["spearman"]
    return (f"As a score for 'will this possession end in a shot', xT (AUC {min(a):.3f}–{max(a):.3f}) is no better than "
            f"plain distance to goal ({min(d):.3f}–{max(d):.3f}). Its real use is crediting players: a player's xT per 90 "
            f"in one half of the season matches the other half closely (Spearman {r:.2f}).")


def _cs(metric, kind="repeatability"):
    """Five-league pooled result when built, else the Premier League one."""
    j = da.match_outcome("club_seasons/club_seasons.json")
    j = j.get("pooled") or j
    return j[kind][metric], j


def _cs_scope(j):
    return "big-five-league" if "leagues" in j else "Premier League"


def _share_check():
    v, j = _cs("sotr")
    t, _ = _cs("tsr")
    p = j["predict_second_half_ppg"]
    return (f"Over {j['n_club_seasons_in_halves_test']:,} {_cs_scope(j)} club-seasons since 2015/16 it repeats from the "
            f"first half of a season to the second (shots-on-target share r {v['r']:.2f}, shot share r {t['r']:.2f}), "
            f"and shots-on-target share predicts the second half's points better than the points table does "
            f"(r {p['sotr']['r']:.2f} vs {p['ppg']['r']:.2f}, gap {p['sotr']['minus_ppg_r']:+.3f} "
            f"[{p['sotr']['minus_ppg_ci95'][0]:+.3f}, {p['sotr']['minus_ppg_ci95'][1]:+.3f}]).")


def _pdo_check():
    v, _ = _cs("pdo")
    c, _ = _cs("conversion")
    s, _ = _cs("save")
    _, j = _cs("pdo")
    return (f"Over {j['n_club_seasons_in_halves_test']:,} {_cs_scope(j)} club-seasons it barely repeats between the "
            f"two halves of a season (r {v['r']:.2f}; goals per shot on target {c['r']:.2f}, save rate {s['r']:.2f}), "
            "so a high PDO is weak evidence of skill.")


def _xpts_check():
    e = cl.expected_points()
    return (f"Across the four 2015/16 leagues, season points and xPts correlate at r {e['season_points_vs_xpts_r']:.2f}; "
            f"a typical team finished {e['mean_abs_points_minus_xpts']:.1f} points away from its xPts.")


def _sim_check():
    _, _, j = cl.season_sim()
    e = j["leagues"]["epl_2015_16"]
    return (f"Replaying the 2015/16 Premier League {j['n_sim']:,} times from its shots, {e['champion']} win the title "
            f"in {e['champion_p_title'] * 100:.1f} % of replays and {e['most_likely_champion']} in "
            f"{e['its_p_title'] * 100:.0f} %.")


def _market_check():
    v, j = _cs("mkt_ppg", "predict_second_half_ppg")
    return (f"From the first half of a club's season, the bookmakers' expectation predicts the second half better "
            f"than its points do ({j['n_club_seasons_in_halves_test']:,} {_cs_scope(j)} club-seasons): "
            f"r {v['r']:.2f} vs {j['predict_second_half_ppg']['ppg']['r']:.2f}, gap {v['minus_ppg_r']:+.3f} "
            f"[{v['minus_ppg_ci95'][0]:+.3f}, {v['minus_ppg_ci95'][1]:+.3f}].")


def _state_check():
    w = cl.game_state()["within_match"]["trailing_vs_level"]
    return (f"Same team, same match: when behind it takes {w['share_diff'] * 100:+.1f} points more of the match's threat "
            f"than when level [{w['share_diff_ci95'][0] * 100:.1f}, {w['share_diff_ci95'][1] * 100:.1f}].")


def _regain_check():
    _, _, j = cl.regains()
    c = j["construct_check"]
    return (f"Teams that press more (lower PPDA) win the ball higher up the pitch: r {c['mean_regain_height_vs_ppda_r']:.2f} "
            f"[{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}] over {j['n_teams']} teams.")


def _reid_check():
    r = cl.reid()["feature_sets"]["full"]["all_candidates"]
    return (f"A player's fingerprint from the first half of the season picks out his own second half among "
            f"{r['n_candidates']:,} candidates {r['top1'] * 100:.0f} % of the time (chance: {r['chance_top1'] * 100:.2f} %).")


def _map_check():
    _, j = cl.player_map()
    return (f"Trustworthiness {j['trustworthiness_k10']:.3f} (1 = no false neighbours on the map), but only "
            f"{j['recall_at_10'] * 100:.0f} % of a player's 10 true nearest fingerprints are also among his 10 nearest "
            f"points: use the map to browse, the look-alike lists to decide.")


def _role_check():
    m = cl.roles()["models"]
    return (f"From the style fingerprint alone it names the listed role {m['fingerprint_logistic']['accuracy'] * 100:.1f} % "
            f"of the time for players it never saw, vs {m['location_only']['accuracy'] * 100:.1f} % from where they "
            f"touch the ball and {m['majority']['accuracy'] * 100:.1f} % by always guessing the commonest role.")


def _dc_check():
    mets = {k: da.match_outcome("metrics.json", k) for k in da.leagues_with_model()}
    o, n = mets["epl"]["test"]["overall"], mets["epl"]["test"]["n_matches"]
    text = (f"Premier League, week-by-week forecasts on {n:,} later matches: RPS {o['dixon_coles']['rps']:.4f}, "
            f"bookmakers {o['market_average_odds']['rps']:.4f}, base rate {o['base_rate']['rps']:.4f} (lower is "
            "better).")
    if len(mets) > 1:
        def ci_sign(m, k):
            lo, hi = m["test"]["overall"][k]["diff_vs_dixon_coles_ci95"]["rps"]
            return 1 if lo > 0 else -1 if hi < 0 else 0
        beat_base = sum(ci_sign(m, "base_rate") > 0 for m in mets.values())
        behind = sum(ci_sign(m, "market_average_odds") < 0 for m in mets.values())
        total = sum(m["test"]["n_matches"] for m in mets.values())
        text += (f" Tuned and tested separately in each of {len(mets)} leagues ({total:,} test matches): it beats the "
                 f"base rate in {beat_base} and trails the bookmakers in {behind}.")
    return text


def _race_val():
    return da.match_outcome("title_race_validation.json")


def _race_check():
    v = _race_val()
    rel = [b for b in v["events"]["title"]["reliability"] if 0.7 <= b["mean_predicted"] < 0.9][0]
    weak = min(v["champions"], key=lambda c: c["preseason_p_title"])
    return (f"Replayed on {v['league_seasons']} finished seasons with only the results known at the time: clubs given "
            f"about {rel['mean_predicted']:.0%} for the title won it {rel['observed']:.0%} of the time "
            f"({rel['n']:,} club-weeks). Biggest surprise: {weak['champion']} {weak['season']}, "
            f"{weak['preseason_p_title']:.0%} before the season.")


def _brier_check():
    e = _race_val()["events"]
    return (f"Title-race odds, finished seasons: Brier {e['top4']['brier_model']:.4f} for top 4 with the ratings vs "
            f"{e['top4']['brier_equal_strength']:.4f} with the table alone; relegation "
            f"{e['relegation']['brier_model']:.4f} vs {e['relegation']['brier_equal_strength']:.4f}.")


def _gnn_check():
    from views.overview import _within
    strat = da.compat("stratified_metrics.json")
    a, b = _within(strat, "defence", "rgcn_defence"), _within(strat, "defence", "individual_volume_defence")
    return (f"{da.SHORT_LABEL.get(da.DATASET, da.DATASET)}, within a team, on later matches: AUC "
            f"{a['within_graph_auc']:.3f} vs {b['within_graph_auc']:.3f} for a "
            "simple 'how much does each player do' baseline (defence links).")


# key, term, group, fan line, how SquadSync computes it, check (function), watch out, pages (url, label)
TERMS = [
    ("xg", "xG · expected goals", "Chances & goals",
     "How likely a shot was to go in, from 0 to 1. Add a team's xG up and you get how many goals its chances were "
     "worth.",
     "StatsBomb's xG for every shot in the event data (it knows distance, angle, body part, the play before and the "
     "defenders' positions). SquadSync also trains its own xG models (logistic regression, gradient boosting, a "
     "neural network) on other competitions and tests them on a season they never saw.",
     _shots_fact, "xG rates the chance, not the finisher. One match's xG is noisy; a season's is informative.",
     [("xg", "Expected goals"), ("match", "Match centre")]),
    ("xg-model", "How good is an xG model?", "Models & statistics",
     "A model that sorts shots that went in above shots that did not is a good one.",
     "Measured by AUC (how often a random goal gets a higher xG than a random miss), log loss and calibration on "
     "shots from a season the model never saw.", _xg_check,
     "A few tenths of a percent of AUC are not worth much; calibration (do 0.2 xG chances go in 20 % of the time?) "
     "matters as much.", [("xg", "Expected goals")]),
    ("xa", "xA · expected assists", "Chances & goals",
     "The xG of the shot a pass set up: credit for the pass, whether or not the shot went in.",
     "For each completed pass that led directly to a shot, the StatsBomb xG of that shot.", None,
     "Passes that set up a shot that never came (the striker did not shoot) get nothing.",
     [("scout", "Scout"), ("match", "Match centre")]),
    ("sot-share", "Shot share and shots-on-target share", "Results, luck & prediction",
     "Out of all the shots in a team's matches, how many did it take? Above 50 % means it usually had more of the "
     "game.",
     "Shot share (TSR) = shots for / (for + against); shots-on-target share = the same with shots on target. "
     "football-data.co.uk results, every season of the big five leagues since 2015/16.", _share_check,
     "It ignores shot quality: ten long shots count as much as ten tap-ins.",
     [("seasons", "Club history"), ("league", "Title race")]),
    ("pdo", "PDO · finishing + saving 'luck'", "Results, luck & prediction",
     "Goals scored per shot on target plus the share of the opponents' shots on target that were kept out. 100 is "
     "average; far above usually comes back down.",
     "100 × (goals for / shots on target for + 1 − goals against / shots on target against), per club and season.",
     _pdo_check, "Great finishers and goalkeepers do exist; PDO cannot tell them apart from luck over a few games.",
     [("seasons", "Club history")]),
    ("xpts", "xPts · expected points", "Results, luck & prediction",
     "The points a team's chances deserved. Far more points than xPts: clinical, a great goalkeeper — or lucky.",
     "Each shot scores with probability = its xG, independently; the exact chance of every scoreline gives "
     "P(win), P(draw), P(loss) and xPts = 3 P(win) + P(draw).", _xpts_check,
     "Shots in one attack are not independent (a rebound only exists because the first shot was saved).",
     [("xpts", "Lucky or good?"), ("match", "Match centre")]),
    ("replays", "Season replays", "Results, luck & prediction",
     "Play the whole season again thousands of times with the same chances and see how often each team wins it.",
     "Every match replayed 10,000 times, each team's goals drawn from its shots' xG; tables ranked by points, goal "
     "difference, goals.", _sim_check,
     "It describes the chances that happened; it is not a prediction and knows nothing about squads.",
     [("xpts", "Lucky or good?")]),
    ("race", "Title odds, week by week", "Results, luck & prediction",
     "How a club's chance of the title, top four or relegation moved during a season, as the model saw it at the "
     "time.",
     "Before every week: refit Dixon-Coles on earlier results only, take the table, simulate the rest of the season "
     "4,000 times. Finished seasons are replayed the same way and checked against the final table.", _race_check,
     "It knows only results: a new manager or a long injury shows up only once the results change.",
     [("league", "Title race")]),
    ("market", "Market expectation", "Results, luck & prediction",
     "What the bookmakers expected before each match, turned into expected points.",
     "Average pre-match odds → probabilities (the bookmakers' margin removed by normalising) → 3 P(win) + P(draw).",
     _market_check, "The market already knows about injuries and form; beating it is very hard.",
     [("seasons", "Club history"), ("league", "Title race")]),
    ("dc", "Dixon-Coles team ratings", "Models & statistics",
     "An attack and a defence rating for every team, learned from recent scores, used to play out the rest of the "
     "season.",
     "Poisson goals with a correction for low scores (Dixon & Coles 1997), recent matches weighted more, refitted "
     "before every week of a rolling forecast and scored on matches it had not seen.", _dc_check,
     "It only sees goals: not shots, injuries or transfers.", [("league", "Title race")]),
    ("xt", "xT · expected threat", "Moving the ball",
     "How much a pass or carry raised the chance of a goal soon after. Moving the ball from midfield into the box "
     "earns a lot.",
     "The pitch is split into a 16 × 12 grid. For each zone: how often players shoot from there, how good those "
     "shots are (mean StatsBomb xG), and where passes and carries from there end up; each zone's value is then "
     "solved by iteration (Singh 2018) on open play in the four leagues. A completed open-play pass or carry earns "
     "value(end) − value(start); failed moves and set pieces earn 0.", _xt_check,
     "Only completed passes and carries count; a brilliant pass that is misplaced by a centimetre earns nothing.",
     [("threat", "Expected threat"), ("scout", "Scout")]),
    ("state", "Game state (score effects)", "Team style",
     "Teams play differently when they are losing: they push forward and take more of the game.",
     "Every minute labelled leading / level / trailing; a team's share of the threat compared in different states "
     "within the same match.", _state_check,
     "Observational: the trailing team is pushing and the leading team may be sitting back; both change.",
     [("opponent", "Opposition report")]),
    ("ppda", "PPDA · pressing", "Team style",
     "Passes the opponent is allowed per defensive action. Lower means a team presses harder.",
     "Opponent passes in their own 60 % of the pitch divided by the team's duels, interceptions and fouls in that "
     "area (StatsBomb events).", _regain_check,
     "It counts actions, not their quality, and a team that rarely loses the ball has fewer chances to press.",
     [("team-style", "Team style"), ("opponent", "Opposition report")]),
    ("regain", "Where the ball is won (proxy)", "Team style",
     "Where a team usually gets the ball back.",
     "PROXY: the first on-ball action of every open-play possession (restarts excluded). It can come a few metres "
     "after the actual tackle or interception.", _regain_check,
     "Event data has no off-ball tracking, so the press itself is never measured directly.",
     [("opponent", "Opposition report")]),
    ("fingerprint", "Style fingerprint and look-alikes", "Players",
     "A summary of how a player plays — where he touches the ball, how he passes, how he defends — so we can find "
     "others who play the same way.",
     "52 per-90 and location features from the event data, standardised within position group; look-alikes by cosine "
     "similarity. Tested by re-identification: split each player's season in two and see whether the first half "
     "finds the second.", _reid_check,
     "Style, not quality or fit: a look-alike in a weaker team may not cope in a stronger one; age, fee and injuries "
     "are not in the data.", [("scout", "Find a player"), ("recruit", "Replace a player")]),
    ("roles", "Role from style", "Players",
     "Does the way a player plays tell us his position?",
     "A logistic regression on the fingerprint, scored with player-held-out cross-validation (5 folds).", _role_check,
     "The labels are listed positions, which are themselves rough.", [("scout", "Find a player")]),
    ("map", "Player universe map", "Players",
     "Every player as a dot; players who play alike sit close together.",
     "t-SNE (cosine, perplexity 30) of the 52-dimensional fingerprints into two dimensions.", _map_check,
     "Distances between far-apart groups mean little on a t-SNE map.", [("player-map", "Player universe")]),
    ("per90", "Per 90 minutes", "Players",
     "Numbers scaled to a full match, so a substitute and a starter can be compared.",
     "Count × 90 / minutes played; players below a minutes threshold (often 900) are left out because small samples "
     "swing wildly.", None, "Per-90 numbers of players with few minutes are unreliable.",
     [("scout", "Find a player"), ("player", "Player profile")]),
    ("network", "Passing network and chemistry", "Players",
     "Who passes to whom, and which links carry a team.",
     "Weighted directed graph of completed passes between team-mates; centrality, strong / weak / underused links "
     "and what happens to the network when a player is removed.", None,
     "A link can be strong because two players stand near each other, not because they combine well.",
     [("chemistry", "Team chemistry"), ("threat", "Expected threat")]),
    ("gnn", "Graph neural network (R-GCN) compatibility", "Models & statistics",
     "A neural network that reads the passing network to judge which pairs of players work well together.",
     "Relational graph convolution over role-aware player graphs; tested on later matches and, crucially, within each "
     "team against an 'individual volume' baseline.", _gnn_check,
     "Message passing did not beat the same network without it; the honest results are on the Compatibility page.",
     [("compatibility", "Player compatibility")]),
    ("auc", "AUC", "Models & statistics",
     "How well a score sorts yes-cases above no-cases: 0.5 is a coin toss, 1 is perfect.",
     "Area under the ROC curve; reported with 95 % bootstrap intervals.", None,
     "It says nothing about calibration (are the probabilities right?).", [("xg", "Expected goals")]),
    ("rps", "RPS · ranked probability score", "Models & statistics",
     "A grade for match forecasts (home / draw / away) that punishes being far wrong more than nearly right. Lower is "
     "better.",
     "Epstein's (1969) score for ordered outcomes: mean squared difference of the cumulative forecast and outcome.",
     None, "Differences look tiny (0.19 vs 0.20) but are meaningful over thousands of matches.",
     [("league", "Title race")]),
    ("brier", "Brier score", "Models & statistics",
     "A grade for yes/no chances (will they win the title?): the squared gap between the chance given and what "
     "happened. 0 is perfect; lower is better.",
     "Mean of (p − outcome)² over every club and week, outcome 1 or 0. Compared on the same club-weeks with a "
     "version that uses the table alone (every club equally strong).", _brier_check,
     "Rare events give small Brier scores almost automatically; compare two forecasts of the same events, never "
     "scores of different events.", [("league", "Title race")]),
    ("ci", "95 % interval (bootstrap)", "Models & statistics",
     "The range a number would probably fall in with different matches. If a difference's range includes 0, we do "
     "not claim it.",
     "Resample matches, teams or players with replacement 2,000 times, recompute, keep the middle 95 %. Paired "
     "differences resample both methods together.", None,
     "Intervals assume the resampled units are independent; seasons of the same club are not.",
     [("seasons", "Club history"), ("xpts", "Lucky or good?")]),
]
READING = [
    "Dixon, M. & Coles, S. (1997). Modelling association football scores and inefficiencies in the football betting "
    "market. Applied Statistics 46(2).",
    "Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories. Journal of Applied "
    "Meteorology 8(6).",
    "Singh, K. (2018). Introducing Expected Threat (xT). Blog post.",
    "van der Maaten, L. & Hinton, G. (2008). Visualizing data using t-SNE. JMLR 9.",
    "Schlichtkrull, M. et al. (2018). Modeling relational data with graph convolutional networks. ESWC.",
    "Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1).",
]


def term_card(ctx, t):
    key, term, group, fan, how, check, watch, links = t
    with st.container(border=True):
        st.markdown(f"**{term}**  \n<span style='color:var(--ss-ink-2);font-size:.78rem'>{group}</span>",
                    unsafe_allow_html=True)
        st.markdown(fan)
        fact = _safe(check) if check else None
        if ctx.get("coach"):
            st.markdown(f"**How SquadSync measures it.** {how}")
            if fact:
                st.markdown(f"**On these data.** {fact}")
            st.markdown(f"**Watch out.** {watch}")
        else:
            if fact:
                st.markdown(f"**On these data.** {fact}")
            st.markdown(f"**Watch out.** {watch}")
            with st.expander("How it is measured (analyst detail)"):
                st.markdown(how)
        for url, label in links:
            ui.page_link(ctx, url, f"See it: {label}")


def render(ctx):
    ui.page_header("Learn the numbers", "What do xG, xT, PDO and the rest mean — and how far can you trust them here?",
                   context=[f"<b>{len(TERMS)}</b> terms", "validation figures read from the saved results"])
    if not ctx.get("coach"):
        st.markdown("##### Three ideas behind every page")
        a, b, c = st.columns(3)
        a.info("**Chances, not just goals.** Goals are rare and swingy. The quality of the chances (xG) tells you more "
               "about how a team really played.", icon=":material/sports_soccer:")
        b.info("**Skill repeats, luck doesn't.** A number that stays the same from one half of a season to the next "
               "measures the team. One that jumps around is mostly luck.", icon=":material/casino:")
        c.info("**Real data, honest limits.** Every number comes from real matches. When a model does not work, the "
               "page says so.", icon=":material/verified:")
    with ui.toolbar("learn"):
        q = st.text_input("Search", placeholder="e.g. xG, pressing, luck", key="ln_q").strip().lower()
        group = st.pills("Topic", ["All"] + GROUPS, default="All", key="ln_group") or "All"
    sel = [t for t in TERMS if (group == "All" or t[2] == group) and
           (not q or q in " ".join(str(x) for x in t[1:5] + (t[6],)).lower())]
    if not sel:
        st.info("No term matches. Try another word, or pick 'All'.", icon=":material/search_off:")
    cols = st.columns(2)
    for i, t in enumerate(sel):
        with cols[i % 2]:
            term_card(ctx, t)
    if ctx.get("coach"):
        with ui.details("Further reading", icon=":material/menu_book:"):
            for r in READING:
                st.markdown(f"- {r}")
    ui.limitation("Definitions describe how SquadSync computes each number. Validation sentences are generated from "
                  "the project's saved results; when an artifact is missing, its sentence is left out rather than "
                  "guessed.")
