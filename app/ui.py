"""SquadSync design system.

Every page follows one template, answer first:
  page_header  - what the page answers, its data context and method badges
  toolbar      - the page's own filters in one row (the focus team lives in the sidebar)
  takeaways    - 2-4 key findings computed live from the data (the answer)
  kpis         - bordered native metrics, optionally with sparklines
  panel        - a bordered card whose title states the takeaway of the chart inside
  details      - method, full tables and secondary views on demand (expanders)

Colours, fonts and borders come from .streamlit/config.toml. The CSS below styles only SquadSync's own
HTML classes (ss-*) and keyed containers (st-key-*), so it does not depend on Streamlit's internal markup.
"""

import html
import re
from contextlib import contextmanager

import streamlit as st

CSS = """
<style>
:root {
  --ss-surface: #161b22; --ss-surface-2: #1c222b; --ss-border: #252b35; --ss-border-soft: #1f252e;
  --ss-ink: #e6e9ee; --ss-ink-2: #98a2b0; --ss-ink-3: #6b7584; --ss-primary: #338ced;
}
h1, h2, h3 {letter-spacing: -0.015em;}

/* ---------- page header ---------- */
.ss-ph {padding: 0 0 1rem 0; margin: 0 0 1.1rem 0; border-bottom: 1px solid var(--ss-border-soft);}
.ss-ph-ctx {display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; font-size: .72rem; font-weight: 650;
  letter-spacing: .08em; text-transform: uppercase; color: var(--ss-ink-3);}
.ss-ph-ctx b {color: #9cc6f5; font-weight: 650;}
.ss-ph-ctx i {width: 4px; height: 4px; border-radius: 50%; background: var(--ss-ink-3); display: inline-block;}
.ss-ph h1 {font-size: 1.85rem; line-height: 1.15; margin: .35rem 0 .3rem 0; padding: 0; font-weight: 700;}
.ss-ph-q {color: var(--ss-ink-2); font-size: 1rem; line-height: 1.5; margin: 0 0 .65rem 0; max-width: 980px;}

/* ---------- home hero ---------- */
.ss-head {position: relative; padding: 1.5rem 1.6rem 1.35rem 1.6rem; margin: 0 0 1.25rem 0; border-radius: 16px;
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
.ss-head h1 {margin: .65rem 0 .3rem 0; padding: 0; font-size: 2rem; line-height: 1.15; font-weight: 700;}
.ss-head p {margin: 0; color: var(--ss-ink-2); font-size: 1rem; line-height: 1.5; max-width: 980px;}
.ss-meta {display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .85rem;}
.ss-meta span {font-size: .75rem; color: var(--ss-ink-2); padding: .18rem .55rem; border-radius: 6px;
  background: rgba(255,255,255,.04); border: 1px solid var(--ss-border);}

/* ---------- key findings band ---------- */
.ss-take {border: 1px solid rgba(51,140,237,.28); border-radius: 14px; margin: .2rem 0 1rem 0; overflow: hidden;
  background: linear-gradient(180deg, rgba(51,140,237,.09) 0%, rgba(51,140,237,.03) 100%);}
.ss-take-h {display: flex; align-items: center; gap: .5rem; padding: .6rem 1.1rem 0 1.1rem; font-size: .7rem;
  font-weight: 700; letter-spacing: .09em; text-transform: uppercase; color: #9cc6f5;}
.ss-take-h::before {content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--ss-primary);}
.ss-take-g {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));}
.ss-ti {padding: .55rem 1.1rem .85rem 1.1rem; border-left: 1px solid rgba(51,140,237,.16);}
.ss-ti:first-child {border-left: none;}
.ss-ti .l {font-size: .7rem; font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: var(--ss-ink-3);
  margin-bottom: .2rem;}
.ss-ti .v {font-size: 1.12rem; font-weight: 700; color: var(--ss-ink); line-height: 1.3;}
.ss-ti .d {font-size: .84rem; color: var(--ss-ink-2); line-height: 1.45; margin-top: .2rem;}

/* ---------- panels (st.container(border=True, key="pn_*")) ---------- */
[class*="st-key-pn_"] {background: var(--ss-surface); border-radius: 14px !important;}
.ss-pt {margin: -.1rem 0 .35rem 0;}
.ss-pt-t {font-size: 1.02rem; font-weight: 650; color: var(--ss-ink); line-height: 1.35;}
.ss-pt-s {font-size: .83rem; color: var(--ss-ink-3); line-height: 1.45; margin-top: .15rem;}
.ss-note {font-size: .88rem; color: var(--ss-ink-2); line-height: 1.5; margin: .1rem 0 .45rem 0;}
.ss-note b {color: var(--ss-ink);}
[class*="st-key-tb_"] {background: var(--ss-surface); border: 1px solid var(--ss-border); border-radius: 14px;
  padding: .7rem .95rem .2rem .95rem;}

/* ---------- section titles ---------- */
.ss-sec {margin: 1.4rem 0 .6rem 0; display: flex; align-items: baseline; gap: .75rem; flex-wrap: wrap;}
.ss-sec-t {font-size: 1.12rem; font-weight: 700; color: var(--ss-ink); display: flex; align-items: center; gap: .55rem;}
.ss-sec-t::before {content: ""; width: 3px; height: 1.05em; border-radius: 2px; background: var(--ss-primary);}
.ss-sec-s {font-size: .85rem; color: var(--ss-ink-3);}

/* ---------- tags, notes, verdicts ---------- */
.ss-card {border: 1px solid var(--ss-border); border-radius: 12px; padding: 1rem 1.1rem; background: var(--ss-surface);}
.ss-card h4 {margin: .15rem 0 .35rem 0 !important; font-size: 1rem;}
.ss-card p {margin: 0; color: #a9b1bd; font-size: .88rem; line-height: 1.5;}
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

/* ---------- sidebar ---------- */
.ss-side-label {font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: var(--ss-ink-3);
  font-weight: 650; margin: .2rem 0 .1rem 0;}
.ss-status {font-size: .78rem; color: var(--ss-ink-2); display: flex; gap: .45rem; align-items: flex-start; line-height: 1.4;}
.ss-status i {width: 8px; height: 8px; border-radius: 50%; background: #0aac23; flex: none; margin-top: .35rem;
  box-shadow: 0 0 0 3px rgba(10,172,35,.2);}
.ss-status.warn i {background: #fbb315; box-shadow: 0 0 0 3px rgba(251,179,21,.2);}

/* ---------- home module cards (st.container(border=True, key="mod_*")) ---------- */
[class*="st-key-mod_"] {background: linear-gradient(180deg, #171c24 0%, #141920 100%); border-radius: 14px !important;
  transition: border-color .15s ease;}
[class*="st-key-mod_"]:hover {border-color: rgba(51,140,237,.45) !important;}
.ss-mod-h {font-size: 1.02rem; font-weight: 650; color: var(--ss-ink);}
.ss-mod-text {color: #a9b1bd; font-size: .87rem; line-height: 1.5; margin: .3rem 0 .6rem 0;}
.ss-mod-num {font-size: 1.35rem; font-weight: 700; color: var(--ss-ink); letter-spacing: -.01em; margin: .1rem 0 .55rem 0;
  display: flex; flex-direction: column; line-height: 1.15;}
.ss-mod-num span {font-size: .72rem; font-weight: 600; color: var(--ss-ink-3); letter-spacing: .03em;
  text-transform: uppercase; margin-top: .2rem;}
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

_KEYS = {}


def inject_css():
    """Once per run, before any page content (also resets the per-run panel keys)."""
    _KEYS.clear()
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def _key(prefix, text):
    base = f"{prefix}_{re.sub(r'[^a-z0-9]+', '_', str(text).lower()).strip('_')[:40] or 'x'}"
    n = _KEYS.get(base, 0) + 1
    _KEYS[base] = n
    return base if n == 1 else f"{base}_{n}"


# ---------------------------------------------------------------------------
# page template
# ---------------------------------------------------------------------------

def page_header(title, question, context=(), tag_keys=()):
    """Compact header: data context, title, the question the page answers, method badges."""
    ctx = "<i></i>".join(f"<span>{c}</span>" for c in context)
    tg = "".join(tag_html(k) for k in tag_keys)
    st.markdown(f'<div class="ss-ph"><div class="ss-ph-ctx">{ctx}</div><h1>{title}</h1>'
                f'<p class="ss-ph-q">{question}</p><div>{tg}</div></div>', unsafe_allow_html=True)


def context(ctx, *extra):
    """Header context: event dataset and focus team, plus page-specific items."""
    import data_access as da
    return [da.SHORT_LABEL.get(da.DATASET, da.DATASET), f"<b>{esc(focus_team(ctx))}</b>", *extra]


def hero(title, subtitle="", eyebrow="", meta=()):
    """Landing-page hero (Home only)."""
    eb = f'<div class="ss-eyebrow">{eyebrow}</div>' if eyebrow else ""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    chips = "".join(f"<span>{m}</span>" for m in meta)
    chips = f'<div class="ss-meta">{chips}</div>' if chips else ""
    st.markdown(f'<div class="ss-head">{eb}<h1>{title}</h1>{sub}{chips}</div>', unsafe_allow_html=True)


header = hero


@contextmanager
def toolbar(key="filters"):
    """The page's filters in one row."""
    with st.container(key=_key("tb", key)):
        yield


def takeaways(items, title="Key findings"):
    """items: (label, headline, detail). Headline and detail may contain trusted HTML (numbers, verdicts)."""
    items = [i for i in items if i]
    if not items:
        return
    cells = "".join(f'<div class="ss-ti"><div class="l">{esc(lab)}</div><div class="v">{head}</div>'
                    f'<div class="d">{det}</div></div>' for lab, head, det in items)
    st.markdown(f'<div class="ss-take"><div class="ss-take-h">{esc(title)}</div><div class="ss-take-g">{cells}</div>'
                f'</div>', unsafe_allow_html=True)


def kpis(items):
    """items: dicts of st.metric keyword arguments; rendered as bordered tiles of equal width."""
    for col, it in zip(st.columns(len(items)), items):
        col.metric(border=True, height="stretch", **it)


@contextmanager
def panel(title=None, subtitle=None, key=None):
    """Bordered card. The title should state what the chart shows (its takeaway); the subtitle how to read it."""
    with st.container(border=True, key=_key("pn", key or title or "panel")):
        if title or subtitle:
            t = f'<div class="ss-pt-t">{title}</div>' if title else ""
            s = f'<div class="ss-pt-s">{subtitle}</div>' if subtitle else ""
            st.markdown(f'<div class="ss-pt">{t}{s}</div>', unsafe_allow_html=True)
        yield


def section(title, subtitle=""):
    sub = f'<span class="ss-sec-s">{subtitle}</span>' if subtitle else ""
    st.markdown(f'<div class="ss-sec"><div class="ss-sec-t">{title}</div>{sub}</div>', unsafe_allow_html=True)


def details(label, icon=":material/table_view:", expanded=False):
    return st.expander(label, expanded=expanded, icon=icon)


def footer(left, right=""):
    st.markdown(f'<div class="ss-foot"><span>{left}</span><span>{right}</span></div>', unsafe_allow_html=True)


def side_label(text):
    st.markdown(f'<p class="ss-side-label">{text}</p>', unsafe_allow_html=True)


def side_status(text, ok=True):
    st.markdown(f'<div class="ss-status{"" if ok else " warn"}"><i></i><span>{text}</span></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# shared selections
# ---------------------------------------------------------------------------

def focus_team(ctx):
    """The sidebar's focus team (falls back to the dataset's primary team)."""
    import data_access as da
    team = ctx.get("team")
    return team if team in da.teams() else da.PRIMARY_TEAM


def sticky_choice(key, options, default):
    """Value for a st.pills / segmented_control key that never ends up empty. Call it BEFORE the widget is drawn:
    clicking the selected pill again would clear it, so the last real choice is put back (first visit: default)."""
    last = f"_{key}_last"
    if st.session_state.get(key) not in options:
        st.session_state[key] = st.session_state.get(last) if st.session_state.get(last) in options else default
    st.session_state[last] = st.session_state[key]
    return st.session_state[key]


def pick_player(where, names, default, key, label="Player", fmt=None, help=None):
    """Player select that remembers the last player chosen on any page (when they are in this list)."""
    shared = st.session_state.get("_ss_player")
    idx = names.index(shared) if shared in names else names.index(default) if default in names else 0
    player = where.selectbox(label, names, index=idx, key=key, format_func=fmt or str, help=help)
    st.session_state["_ss_player"] = player
    return player


FAN_ALIAS = {"scout": "players", "recruit": "players", "player-map": "players"}   # merged into one page for fans


def page_link(ctx, url, label, icon=":material/arrow_forward:"):
    pages = ctx.get("pages", {})
    page = pages.get(url) or pages.get(FAN_ALIAS.get(url, ""))
    if page is not None:
        st.page_link(page, label=label, icon=icon, icon_position="right")


# ---------------------------------------------------------------------------
# tags, notes, verdicts
# ---------------------------------------------------------------------------

def tag_html(key):
    label, cls = TAGS[key]
    return f'<span class="ss-tag {cls}">{label}</span>'


def tags(*keys):
    st.markdown("".join(tag_html(k) for k in keys), unsafe_allow_html=True)


def card(title, body, tag_keys=(), number=None):
    t = "".join(tag_html(k) for k in tag_keys)
    num = f'<div class="ss-mod-num">{number}</div>' if number else ""
    st.markdown(f'<div class="ss-card">{t}<h4>{title}</h4><p>{body}</p>{num}</div>', unsafe_allow_html=True)


def is_fan():
    """True in the Fan view (the sidebar's View switch; a new visitor starts as a fan)."""
    return (st.session_state.get("mode") or "Fan") == "Fan"


def limitation(text):
    """Analyst view: the limitation box. Fan view: the same text behind a closed 'how far can you trust this?' line, so
    a page reads headline → chart first."""
    if is_fan():
        with st.expander("How far can you trust this?", icon=":material/verified_user:"):
            st.markdown(f'<div class="ss-note">{text}</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<div class="ss-limit"><b class="lbl">⚠ Limitation</b>{text}</div>', unsafe_allow_html=True)


def more(label, key, icon=":material/add_chart:"):
    """Secondary charts. Analyst view: a plain container (always shown). Fan view: a closed expander whose content
    is only computed once it is opened. Returns the container to draw into, or None while a fan has it closed."""
    if not is_fan():
        return st.container()
    box = st.expander(label, key=key, icon=icon, on_change="rerun")
    return box if box.open else None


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


def chance(p):
    """A simulated share as a whole percentage that never rounds a real but small chance down to 0 % (or a
    near-certainty up to 100 %)."""
    if 0 < p < 0.01:
        return "<1 %"
    if 0.99 < p < 1:
        return ">99 %"
    return f"{int(p * 100 + 0.5)} %"           # half rounds up (format() would round 0.5 % to even, i.e. 0 %)


def ordinal(n):
    n = int(round(n))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
