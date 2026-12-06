"""Shared UI helpers: page header, KPI tiles, tags, evidence / limitation notes and CI verdicts."""

import html

import streamlit as st

CSS = """
<style>
html, body, [class*="css"] {font-family: system-ui, -apple-system, "Segoe UI", sans-serif;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1480px;}
h1, h2, h3, h4 {letter-spacing: -0.01em; font-weight: 650;}
h4 {margin-top: 1.4rem !important;}
.ss-head {border-bottom: 1px solid #2a2a2a; padding: 0 0 .9rem 0; margin-bottom: 1.1rem;}
.ss-eyebrow {font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #9c9c9c; font-weight: 600;}
.ss-head h1 {margin: .15rem 0 .2rem 0; font-size: 1.75rem; line-height: 1.2;}
.ss-head p {margin: 0; color: #9c9c9c; font-size: .95rem; max-width: 920px;}
.ss-card {border: 1px solid #2a2a2a; border-radius: 10px; padding: .95rem 1.05rem; background: #1b1b1b; height: 100%;}
.ss-card h4 {margin: .1rem 0 .35rem 0 !important; font-size: 1rem;}
.ss-card p {margin: 0; color: #a8a8a8; font-size: .88rem; line-height: 1.45;}
.ss-card .ss-num {font-size: 1.05rem; font-weight: 650; color: #ececec; margin-top: .45rem;}
.ss-tag {display: inline-block; font-size: .66rem; font-weight: 650; letter-spacing: .05em; padding: .1rem .45rem;
  border-radius: 5px; margin: 0 .3rem .35rem 0; text-transform: uppercase; border: 1px solid #333;
  color: #c8c8c8; background: #222;}
.ss-tag.t-blue {border-color: rgba(51,140,237,.45); color: #9cc6f5;}
.ss-tag.t-orange {border-color: rgba(231,102,36,.45); color: #f2a77f;}
.ss-tag.t-aqua {border-color: rgba(0,168,136,.45); color: #6fd3be;}
.ss-tag.t-violet {border-color: rgba(152,135,239,.45); color: #c2b7f6;}
.ss-limit {border: 1px solid rgba(251,179,21,.28); border-left: 3px solid #fbb315; padding: .55rem .85rem;
  background: rgba(251,179,21,.05); border-radius: 0 8px 8px 0; color: #d6d6d6; font-size: .88rem; margin: .55rem 0;}
.ss-limit b.lbl {color: #fbb315; font-weight: 650; margin-right: .35rem;}
.ss-ev {border-left: 3px solid #338ced; padding: .45rem .85rem; background: rgba(51,140,237,.06);
  border-radius: 0 8px 8px 0; margin: .3rem 0; font-size: .9rem; color: #dcdcdc;}
.ss-verdict {display: inline-block; font-size: .78rem; font-weight: 650; padding: .05rem .45rem; border-radius: 5px;
  white-space: nowrap;}
.v-good {color: #53c556; background: rgba(10,172,35,.12);}
.v-tie {color: #b8b8b8; background: rgba(255,255,255,.07);}
.v-bad {color: #f08a8a; background: rgba(220,60,61,.13);}
[data-testid="stMetric"] {background: #1b1b1b; border: 1px solid #2a2a2a; border-radius: 10px; padding: .7rem .9rem;}
[data-testid="stMetricLabel"] p {color: #9c9c9c; font-size: .8rem;}
[data-testid="stMetricValue"] {font-size: 1.45rem; font-weight: 650;}
[data-testid="stSidebar"] .ss-brand {font-size: 1.15rem; font-weight: 700; letter-spacing: -.01em; margin: 0;}
[data-testid="stSidebar"] .ss-brand-sub {color: #9c9c9c; font-size: .78rem; margin: 0 0 .4rem 0;}
div[data-testid="stExpander"] details {border-color: #2a2a2a;}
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


def header(title, subtitle="", eyebrow=""):
    eb = f'<div class="ss-eyebrow">{eyebrow}</div>' if eyebrow else ""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="ss-head">{eb}<h1>{title}</h1>{sub}</div>', unsafe_allow_html=True)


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
