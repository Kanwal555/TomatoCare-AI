import streamlit as st

CSS = """<style>
.stApp {background:#0E1512;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0A100D 0%,#1B4332 100%);}
[data-testid="stSidebar"] * {color:#F1F7F3 !important;}
[data-testid="stSidebar"] h2 {font-size:1.9rem !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {font-size:1rem !important;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.55rem .3rem;}
[data-testid="stSidebar"] [role="radiogroup"] label p {font-size:1.25rem !important;font-weight:600;}
.block-container {padding-top:2rem;max-width:1200px;}
h1,h2,h3,h4 {color:#B7E4C7 !important;}
.tc-card {background:#16211C;color:#E8F1EB;border-radius:16px;padding:1.1rem 1.3rem;box-shadow:0 4px 14px rgba(0,0,0,.45);border:1px solid #284236;margin-bottom:.8rem;}
.tc-metric .l {font-size:.78rem;text-transform:uppercase;letter-spacing:.07em;color:#8FB9A0;}
.tc-metric .v {font-size:1.6rem;font-weight:700;color:#D8F3DC;}
.tc-hero {background:linear-gradient(120deg,#0F2A1F 0%,#1B4332 55%,#2D6A4F 100%);border:1px solid #2D6A4F;border-radius:22px;padding:2.4rem 2.2rem;box-shadow:0 8px 24px rgba(0,0,0,.5);}
.tc-hero h1, .tc-hero p {color:#fff !important;margin:0 0 .5rem 0;}
.tc-hero p.tag {font-style:italic;opacity:.9;font-size:1.1rem;}
.tc-chip {display:inline-block;background:#1F3A2D;color:#D8F3DC;border:1px solid #2D6A4F;border-radius:999px;padding:.35rem .9rem;margin:.2rem .15rem;font-weight:600;font-size:.9rem;}
.tc-arrow {color:#52B788;font-weight:700;}
.tc-result {background:#16211C;color:#E8F1EB;border-left:8px solid #52B788;border-radius:16px;padding:1.2rem 1.5rem;box-shadow:0 4px 14px rgba(0,0,0,.45);}
.tc-result .name {font-size:1.7rem;font-weight:800;color:#D8F3DC;}
.tc-badge {display:inline-block;border-radius:999px;padding:.15rem .8rem;font-weight:700;font-size:.85rem;color:#fff;}
div.stButton > button, a[data-testid^="stBaseLinkButton"] {border-radius:12px;background:#2D6A4F;color:#fff !important;border:1px solid #52B788;padding:.6rem 1.2rem;font-weight:600;}
div.stButton > button:hover, a[data-testid^="stBaseLinkButton"]:hover {background:#40916C;color:#fff !important;}
@media (max-width:768px) {.tc-hero {padding:1.4rem;} .tc-result .name {font-size:1.3rem;}}
</style>"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def card(html):
    return f'<div class="tc-card">{html}</div>'


def metric_card(label, value):
    return f'<div class="tc-card tc-metric"><div class="l">{label}</div><div class="v">{value}</div></div>'


def cards_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.markdown(metric_card(label, value), unsafe_allow_html=True)


def hero_html(title, tagline, text):
    return f'<div class="tc-hero"><h1>🍅 {title}</h1><p class="tag">{tagline}</p><p>{text}</p></div>'


def chips(steps):
    arrow = ' <span class="tc-arrow">→</span> '
    return arrow.join(f'<span class="tc-chip">{s}</span>' for s in steps)