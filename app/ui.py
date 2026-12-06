"""Small UI helpers shared by all dashboard tabs."""

import streamlit as st

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.ss-hero {padding: 1.1rem 1.3rem; border-radius: 14px;
  background: linear-gradient(120deg, rgba(61,220,151,0.16), rgba(90,169,255,0.10) 60%, rgba(0,0,0,0));
  border: 1px solid rgba(61,220,151,0.25); margin-bottom: 1rem;}
.ss-hero h1 {margin: 0; font-size: 1.85rem;}
.ss-hero p {margin: .35rem 0 0 0; color: #a9b6c2;}
.ss-card {border: 1px solid rgba(139,152,165,0.25); border-radius: 12px; padding: .9rem 1rem;
  background: rgba(22,27,34,0.75); height: 100%;}
.ss-card h4 {margin: 0 0 .35rem 0; font-size: 1rem;}
.ss-card p {margin: 0; color: #a9b6c2; font-size: .9rem;}
.ss-tag {display: inline-block; font-size: .68rem; font-weight: 700; letter-spacing: .04em;
  padding: .12rem .45rem; border-radius: 6px; margin: 0 .3rem .3rem 0; text-transform: uppercase;}
.tag-graph {background: rgba(90,169,255,.18); color: #8cc4ff;}
.tag-gnn {background: rgba(192,132,252,.18); color: #d4b0ff;}
.tag-rule {background: rgba(245,197,66,.18); color: #f5d27a;}
.tag-obs {background: rgba(61,220,151,.18); color: #7deab9;}
.tag-hyp {background: rgba(255,107,107,.18); color: #ff9c9c;}
.tag-proxy {background: rgba(139,152,165,.22); color: #c3ccd5;}
.tag-nn {background: rgba(61,220,151,.18); color: #7deab9;}
.ss-limit {border-left: 3px solid #f5c542; padding: .55rem .9rem; background: rgba(245,197,66,0.06);
  border-radius: 0 8px 8px 0; color: #c9d1d9; font-size: .9rem; margin: .6rem 0;}
.ss-ev {border-left: 3px solid #3ddc97; padding: .45rem .9rem; background: rgba(61,220,151,0.05);
  border-radius: 0 8px 8px 0; margin: .3rem 0; font-size: .92rem;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
</style>
"""

TAGS = {
    "graph": ("Graph theory", "tag-graph"),
    "gnn": ("GNN · experimental", "tag-gnn"),
    "rule": ("Rule-based · transparent", "tag-rule"),
    "obs": ("Observed", "tag-obs"),
    "hyp": ("Hypothetical", "tag-hyp"),
    "proxy": ("Event-derived proxy", "tag-proxy"),
    "nn": ("Neural network · trained", "tag-nn"),
}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def tags(*keys):
    html = "".join(f'<span class="ss-tag {TAGS[k][1]}">{TAGS[k][0]}</span>' for k in keys)
    st.markdown(html, unsafe_allow_html=True)


def tag_html(key):
    return f'<span class="ss-tag {TAGS[key][1]}">{TAGS[key][0]}</span>'


def card(title, body, tag_keys=()):
    t = "".join(tag_html(k) for k in tag_keys)
    st.markdown(f'<div class="ss-card">{t}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def limitation(text):
    st.markdown(f'<div class="ss-limit">⚠️ {text}</div>', unsafe_allow_html=True)


def evidence(lines):
    for line in lines:
        st.markdown(f'<div class="ss-ev">{line}</div>', unsafe_allow_html=True)


def plain(ctx, text):
    """Plain-language explanation shown in Fan mode."""
    if not ctx.get("coach"):
        st.info(text, icon="💬")


def fmt_ci(ci, digits=3):
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"
