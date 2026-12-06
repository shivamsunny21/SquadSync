"""Shared UI helpers: page header, KPI tiles, tags, evidence / limitation notes and CI verdicts."""

import html

import streamlit as st

CSS = """
<style>
:root {
  --ss-bg: #0e1117; --ss-surface: #161b22; --ss-surface-2: #1c222b; --ss-border: #252b35; --ss-border-soft: #1f252e;
  --ss-ink: #e6e9ee; --ss-ink-2: #98a2b0; --ss-ink-3: #6b7584; --ss-primary: #338ced; --ss-radius: 12px;
}
/* ---------- layout ---------- */
.block-container {padding-top: 2.2rem; padding-bottom: 3.5rem; max-width: 1440px;}
[data-testid="stHeader"] {background: rgba(14, 17, 23, .72); backdrop-filter: blur(10px);}
h1, h2, h3, h4 {letter-spacing: -0.015em;}
[data-testid="stHeadingWithActionElements"] > h4 {font-size: 1.06rem; margin: 1.5rem 0 .55rem 0 !important; padding: 0;
  display: flex; align-items: center; gap: .55rem;}
[data-testid="stHeadingWithActionElements"] > h4::before {content: ""; width: 3px; height: 1.05em; border-radius: 2px;
  background: var(--ss-primary); flex: none;}
hr {border-color: var(--ss-border-soft) !important;}

/* ---------- page header ---------- */
.ss-head {position: relative; padding: 1.35rem 1.5rem 1.25rem 1.5rem; margin: 0 0 1.25rem 0; border-radius: 16px;
  border: 1px solid var(--ss-border); overflow: hidden;
  background: radial-gradient(120% 140% at 0% 0%, rgba(51,140,237,.16) 0%, rgba(51,140,237,0) 55%),
              linear-gradient(180deg, #151a22 0%, #12161d 100%);}
.ss-head::after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; border: 1px solid rgba(51,140,237,.10); box-shadow: 0 0 0 40px rgba(51,140,237,.03);}
.ss-eyebrow {display: inline-flex; align-items: center; gap: .45rem; font-size: .7rem; letter-spacing: .09em;
  text-transform: uppercase; color: #9cc6f5; font-weight: 650; padding: .2rem .6rem; border-radius: 999px;
  background: rgba(51,140,237,.10); border: 1px solid rgba(51,140,237,.25);}
.ss-eyebrow::before {content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--ss-primary);
  box-shadow: 0 0 0 3px rgba(51,140,237,.25);}
.ss-head h1 {margin: .65rem 0 .3rem 0; padding: 0; font-size: 1.9rem; line-height: 1.15; font-weight: 700;}
.ss-head p {margin: 0; color: var(--ss-ink-2); font-size: .97rem; line-height: 1.5; max-width: 980px;}
.ss-meta {display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .8rem;}
.ss-meta span {font-size: .74rem; color: var(--ss-ink-2); padding: .18rem .55rem; border-radius: 6px;
  background: rgba(255,255,255,.04); border: 1px solid var(--ss-border);}

/* ---------- cards, tags, notes ---------- */
.ss-card {border: 1px solid var(--ss-border); border-radius: var(--ss-radius); padding: 1rem 1.1rem;
  background: var(--ss-surface); height: 100%; transition: border-color .15s ease;}
.ss-card:hover {border-color: #34405080;}
.ss-card h4 {margin: .15rem 0 .35rem 0 !important; font-size: 1rem; display: block !important;}
.ss-card h4::before {display: none !important;}
.ss-card p {margin: 0; color: #a9b1bd; font-size: .88rem; line-height: 1.5;}
.ss-card .ss-num {font-size: 1.05rem; font-weight: 650; color: var(--ss-ink); margin-top: .5rem;}
.ss-tag {display: inline-block; font-size: .64rem; font-weight: 650; letter-spacing: .06em; padding: .14rem .5rem;
  border-radius: 999px; margin: 0 .3rem .35rem 0; text-transform: uppercase; border: 1px solid #2c3440;
  color: #b7bfca; background: #1a2029;}
.ss-tag.t-blue {border-color: rgba(51,140,237,.45); color: #9cc6f5; background: rgba(51,140,237,.08);}
.ss-tag.t-orange {border-color: rgba(231,102,36,.45); color: #f2a77f; background: rgba(231,102,36,.08);}
.ss-tag.t-aqua {border-color: rgba(0,168,136,.45); color: #6fd3be; background: rgba(0,168,136,.08);}
.ss-tag.t-violet {border-color: rgba(152,135,239,.45); color: #c2b7f6; background: rgba(152,135,239,.08);}
.ss-limit {border: 1px solid rgba(251,179,21,.22); border-left: 3px solid #fbb315; padding: .6rem .9rem;
  background: rgba(251,179,21,.05); border-radius: 0 10px 10px 0; color: #d9dde3; font-size: .88rem; margin: .6rem 0;
  line-height: 1.5;}
.ss-limit b.lbl {color: #fbb315; font-weight: 650; margin-right: .35rem;}
.ss-ev {border: 1px solid rgba(51,140,237,.18); border-left: 3px solid var(--ss-primary); padding: .55rem .9rem;
  background: rgba(51,140,237,.05); border-radius: 0 10px 10px 0; margin: .35rem 0; font-size: .9rem; color: #dce1e7;
  line-height: 1.5;}
.ss-verdict {display: inline-block; font-size: .76rem; font-weight: 650; padding: .06rem .5rem; border-radius: 999px;
  white-space: nowrap;}
.v-good {color: #53c556; background: rgba(10,172,35,.13);}
.v-tie {color: #b8c0cc; background: rgba(255,255,255,.07);}
.v-bad {color: #f08a8a; background: rgba(220,60,61,.14);}
.ss-foot {margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--ss-border-soft); color: var(--ss-ink-3);
  font-size: .78rem; display: flex; flex-wrap: wrap; justify-content: space-between; gap: .5rem;}

/* ---------- native elements ---------- */
[data-testid="stMetric"] {background: var(--ss-surface); border: 1px solid var(--ss-border); border-radius: var(--ss-radius);
  padding: .8rem 1rem .75rem 1rem;}
[data-testid="stMetricLabel"] p {color: var(--ss-ink-2); font-size: .8rem; font-weight: 600;}
[data-testid="stPlotlyChart"] {background: var(--ss-surface); border: 1px solid var(--ss-border);
  border-radius: var(--ss-radius); overflow: hidden;}
[data-testid="stDataFrame"] {border-radius: 10px; overflow: hidden;}
[data-testid="stExpander"] details {background: var(--ss-surface); border-color: var(--ss-border);
  border-radius: var(--ss-radius);}
[data-testid="stExpander"] summary:hover {color: var(--ss-ink);}
.stTabs [data-baseweb="tab-list"] {gap: .35rem; border-bottom: 1px solid var(--ss-border);}
.stTabs [data-baseweb="tab"] {padding: .5rem .85rem; color: var(--ss-ink-2); font-weight: 600;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {color: var(--ss-ink);}
.stTabs [data-baseweb="tab"]:hover {color: var(--ss-ink);}
[data-testid="stCaptionContainer"] {color: var(--ss-ink-3);}
[data-testid="stAlert"] {border-radius: var(--ss-radius);}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {padding-bottom: .4rem;}
[data-testid="stSidebarNav"] a {border-radius: 8px; margin: 1px 0;}
[data-testid="stSidebarNav"] a[aria-current="page"] {background: rgba(51,140,237,.13);}
[data-testid="stSidebarNav"] a[aria-current="page"] span {color: #cfe3fb;}
[data-testid="stNavSectionHeader"] {font-size: .68rem !important; letter-spacing: .09em; text-transform: uppercase;
  color: var(--ss-ink-3) !important; font-weight: 650;}
[data-testid="stSidebar"] .ss-side-label {font-size: .68rem; letter-spacing: .09em; text-transform: uppercase;
  color: var(--ss-ink-3); font-weight: 650; margin: .2rem 0 .1rem 0;}
[data-testid="stSidebar"] .ss-status {font-size: .78rem; color: var(--ss-ink-2); display: flex; gap: .45rem;
  align-items: flex-start; line-height: 1.4;}
[data-testid="stSidebar"] .ss-status i {width: 8px; height: 8px; border-radius: 50%; background: #0aac23; flex: none;
  margin-top: .35rem; box-shadow: 0 0 0 3px rgba(10,172,35,.2);}
[data-testid="stSidebar"] .ss-status.warn i {background: #fbb315; box-shadow: 0 0 0 3px rgba(251,179,21,.2);}
/* ---------- overview module cards (st.container(key="mod_*")) ---------- */
[data-testid="stHorizontalBlock"]:has([class*="st-key-mod_"]) {align-items: stretch;}
[data-testid="stHorizontalBlock"]:has([class*="st-key-mod_"]) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {height: 100%;}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-mod_"]) {flex: 1 1 auto;}
[class*="st-key-mod_"] {background: linear-gradient(180deg, #171c24 0%, #141920 100%); border-radius: 14px !important;
  flex: 1 1 auto; transition: border-color .15s ease, transform .15s ease;}
[class*="st-key-mod_"] > [data-testid="stElementContainer"]:last-child {margin-top: auto;}
[class*="st-key-mod_"]:hover {border-color: rgba(51,140,237,.45) !important; transform: translateY(-1px);}
[class*="st-key-mod_"] [data-testid="stMarkdownContainer"] p strong {font-size: 1.02rem; color: var(--ss-ink);}
[class*="st-key-mod_"] [data-testid="stIconMaterial"] {color: #5aa5f2;}
.ss-mod-text {color: #a9b1bd; font-size: .87rem; line-height: 1.5; margin: 0 0 .6rem 0 !important;}
.ss-mod-num {font-size: 1.35rem; font-weight: 700; color: var(--ss-ink); letter-spacing: -.01em; margin: .1rem 0 .55rem 0;
  display: flex; flex-direction: column; line-height: 1.15;}
.ss-mod-num span {font-size: .72rem; font-weight: 600; color: var(--ss-ink-3); letter-spacing: .03em;
  text-transform: uppercase; margin-top: .2rem;}
[class*="st-key-mod_"] [data-testid="stPageLink"] a {padding: .2rem 0; background: none;}
[class*="st-key-mod_"] [data-testid="stPageLink"] a span {color: #7ab3f5; font-weight: 600;}
[class*="st-key-mod_"] [data-testid="stPageLink"] a:hover span {color: #b5d5fa;}
</style>
"""

TAGS = {
    "graph": ("Graph theory", "t-blue"),
    "gnn": ("GNN · experimental", "t-violet"),
    "rule": ("Rule-based · transparent", "t-orange"),
    "obs": ("Observed", "t-aqua"),
    "hyp": ("Hypothetical", "t-orange"),
    "proxy": ("Event-derived proxy", ""),
    "nn": ("Neural network · trained", "t-violet"),
    "ml": ("Machine learning · trained", "t-violet"),
    "stat": ("Statistical model", "t-blue"),
    "desc": ("Descriptive", ""),
    "fd": ("football-data.co.uk · local only", ""),
    "sb": ("StatsBomb open data", ""),
}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title, subtitle="", eyebrow="", meta=()):
    """Page hero: eyebrow pill, title, one-line purpose and optional meta chips (source, scope, date)."""
    eb = f'<div class="ss-eyebrow">{eyebrow}</div>' if eyebrow else ""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    chips = "".join(f"<span>{m}</span>" for m in meta)
    chips = f'<div class="ss-meta">{chips}</div>' if chips else ""
    st.markdown(f'<div class="ss-head">{eb}<h1>{title}</h1>{sub}{chips}</div>', unsafe_allow_html=True)


def footer(left, right=""):
    st.markdown(f'<div class="ss-foot"><span>{left}</span><span>{right}</span></div>', unsafe_allow_html=True)


def side_label(text):
    st.markdown(f'<p class="ss-side-label">{text}</p>', unsafe_allow_html=True)


def side_status(text, ok=True):
    st.markdown(f'<div class="ss-status{"" if ok else " warn"}"><i></i><span>{text}</span></div>',
                unsafe_allow_html=True)


def tag_html(key):
    label, cls = TAGS[key]
    return f'<span class="ss-tag {cls}">{label}</span>'


def tags(*keys):
    st.markdown("".join(tag_html(k) for k in keys), unsafe_allow_html=True)


def card(title, body, tag_keys=(), number=None):
    t = "".join(tag_html(k) for k in tag_keys)
    num = f'<div class="ss-num">{number}</div>' if number else ""
    st.markdown(f'<div class="ss-card">{t}<h4>{title}</h4><p>{body}</p>{num}</div>', unsafe_allow_html=True)


def limitation(text):
    st.markdown(f'<div class="ss-limit"><b class="lbl">⚠ Limitation</b>{text}</div>', unsafe_allow_html=True)


def evidence(lines):
    for line in lines:
        st.markdown(f'<div class="ss-ev">{line}</div>', unsafe_allow_html=True)


def plain(ctx, text):
    """Plain-language explanation shown in Fan mode."""
    if not ctx.get("coach"):
        st.info(text, icon=":material/lightbulb:")


def fmt_ci(ci, digits=3):
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def verdict(ci, higher_is_better=True):
    """'better' / 'tied' / 'worse' from a 95 % CI of a difference (model - reference)."""
    lo, hi = ci
    if lo > 0:
        return "better" if higher_is_better else "worse"
    if hi < 0:
        return "worse" if higher_is_better else "better"
    return "tied"


def verdict_html(v):
    icon, cls, text = {"better": ("✓", "v-good", "reliably better"), "worse": ("✗", "v-bad", "reliably worse"),
                       "tied": ("≈", "v-tie", "not distinguishable")}[v]
    return f'<span class="ss-verdict {cls}">{icon} {text}</span>'


def esc(text):
    return html.escape(str(text))
