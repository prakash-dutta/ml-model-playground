"""Landing page for choosing a supervised learning problem."""

import streamlit as st

st.set_page_config(page_title="ModelLab | Choose a problem", page_icon="✳️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    [data-testid="stSidebarNav"] { display: none !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#111c32 0%,#172844 100%) !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #eaf0ff !important; }
    .ml-side-brand { display:flex; align-items:center; gap:.8rem; padding:.9rem; border:1px solid #3a4d70; border-radius:17px; background:linear-gradient(140deg,#203455,#182743); box-shadow:0 10px 24px rgba(0,0,0,.22); }
    .ml-side-mark { display:grid; place-items:center; width:46px; height:46px; flex:0 0 46px; border-radius:14px; background:linear-gradient(135deg,#697cff,#9b63dc); color:#fff !important; font-size:1rem; font-weight:900; letter-spacing:-.05em; box-shadow:0 5px 15px rgba(83,105,236,.35); }
    .ml-side-title { margin:0; color:#fff !important; font-size:1.35rem; font-weight:800; }
    .ml-side-kicker { margin:.2rem 0 0; color:#b9c8ff !important; font-size:.76rem; font-weight:800; letter-spacing:.1em; }
    .ml-side-intro { margin:1rem .15rem 1.2rem; color:#d1dcef !important; font-size:1.06rem; line-height:1.65; }
    .ml-side-section { margin:1rem 0 .7rem; color:#aebeff !important; font-size:.8rem; font-weight:800; letter-spacing:.12em; }
    .ml-flow { position:relative; display:grid; gap:.7rem; margin:.15rem 0 1.2rem; }
    .ml-flow-step { display:flex; align-items:center; gap:.7rem; color:#eaf0ff !important; font-size:1rem; }
    .ml-flow-number { display:grid; place-items:center; width:32px; height:32px; border-radius:9px; background:#263b60; border:1px solid #455c85; color:#cbd6ff !important; font-size:.82rem; font-weight:800; }
    .ml-flow-step.active .ml-flow-number { background:linear-gradient(135deg,#5369ec,#7958d8); border-color:#7788ff; color:#fff !important; }
    .ml-side-tip { padding:.85rem; border:1px solid #3a4e70; border-radius:14px; background:rgba(255,255,255,.045); }
    .ml-side-tip strong { display:block; margin-bottom:.3rem; color:#fff !important; font-size:1rem; }
    .ml-side-tip span { color:#cbd6e9 !important; font-size:.98rem; line-height:1.6; }
    .ml-side-tags { margin-top:1.2rem; color:#aebeff !important; font-size:.76rem; font-weight:700; letter-spacing:.06em; line-height:1.9; }
    .ml-creator-card { position:relative; overflow:hidden; margin-top:1.35rem; padding:.9rem; border:1px solid transparent; border-radius:16px; background:linear-gradient(145deg,#1d3151,#182743) padding-box,linear-gradient(135deg,#8292ff,#c084fc,#5369ec) border-box; box-shadow:0 0 0 1px rgba(130,146,255,.12),0 0 18px rgba(99,102,241,.28),0 10px 24px rgba(0,0,0,.2); transition:box-shadow .2s ease,transform .2s ease; }
    .ml-creator-card::before { content:""; position:absolute; top:0; left:12%; right:12%; height:1px; background:linear-gradient(90deg,transparent,#c7d2fe,#e9d5ff,transparent); box-shadow:0 0 10px 2px rgba(167,139,250,.55); }
    .ml-creator-card:hover { transform:translateY(-2px); box-shadow:0 0 0 1px rgba(167,139,250,.25),0 0 25px rgba(99,102,241,.42),0 14px 28px rgba(0,0,0,.25); }
    .ml-creator-head { display:flex; align-items:center; gap:.7rem; }
    .ml-creator-avatar { display:grid; place-items:center; width:40px; height:40px; flex:0 0 40px; border-radius:12px; background:linear-gradient(135deg,#697cff,#9b63dc); color:#fff !important; font-weight:900; }
    .ml-creator-label { margin:0; color:#b9c8ff !important; font-size:.7rem; font-weight:800; letter-spacing:.1em; }
    .ml-creator-name { margin:.12rem 0 0; color:#fff !important; font-size:1.05rem; font-weight:800; }
    .ml-creator-college { margin:.75rem 0; color:#d1dcef !important; font-size:.88rem; line-height:1.5; }
    .ml-creator-email { display:block; color:#d4ddff !important; font-size:.84rem; overflow-wrap:anywhere; text-decoration:none; }
    .ml-creator-links { display:flex; gap:.45rem; flex-wrap:wrap; margin-top:.65rem; }
    .ml-creator-links a { display:inline-flex; align-items:center; padding:.3rem .5rem; border:1px solid #465d84; border-radius:8px; color:#eef2ff !important; font-size:.76rem; font-weight:700; text-decoration:none; }
    .ml-creator-links a:hover { background:#344a70; border-color:#8293ff; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -.025em; }
    .stApp { min-height:100vh; background:radial-gradient(ellipse at 8% 9%,rgba(118,134,255,.2),transparent 29%),radial-gradient(ellipse at 93% 73%,rgba(92,203,179,.16),transparent 27%),linear-gradient(145deg,#eef1ff 0%,#e6edf8 52%,#e9f4f1 100%); background-attachment:fixed; color:#17243b; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; color: #17243b !important; }
    [data-testid="stMain"] { color: #17243b !important; }
    [data-testid="stMain"] h2, [data-testid="stMain"] h3,
    [data-testid="stMain"] p, [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] * { color: #23324a !important; }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: #52627a !important; }
    /* The global markdown contrast rule is intentionally dark; restore light text in the dark hero. */
    [data-testid="stMain"] .choice-hero .hero-eyebrow,
    [data-testid="stMain"] .choice-hero .hero-chip,
    [data-testid="stMain"] .choice-hero .hero-visual-label,
    [data-testid="stMain"] .choice-hero .hero-visual-label span,
    [data-testid="stMain"] .choice-hero .hero-visual-note,
    [data-testid="stMain"] .choice-hero .hero-visual-note span { color:#edf2ff !important; -webkit-text-fill-color:#edf2ff !important; opacity:1 !important; }
    [data-testid="stMain"] .proof-item .proof-value { color:#4f46e5 !important; -webkit-text-fill-color:#4f46e5 !important; }
    [data-testid="stMain"] .proof-item .proof-label { color:#58677e !important; -webkit-text-fill-color:#58677e !important; }
    [data-testid="stMain"] .task-kicker { color:#5969d8 !important; -webkit-text-fill-color:#5969d8 !important; }
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: #dbe3ee; border-radius: 18px; }
    /* Keep the two task cards the same height and their buttons on one baseline. */
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      display: flex !important; flex-direction: column !important; align-self: stretch !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
      display: flex !important; flex: 1 1 auto !important; flex-direction: column !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] {
      display: flex !important; flex: 1 1 auto !important; flex-direction: column !important; width: 100% !important;
      min-height: 330px !important; box-sizing: border-box !important;
      background: linear-gradient(155deg,#fff 0%,#f9fbff 100%) !important;
      border: 1px solid #dbe3ee !important; border-radius: 20px !important;
      box-shadow: 0 10px 26px rgba(30,48,83,.055);
      transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"]:hover {
      transform: translateY(-4px); border-color: #a8b4ff !important; box-shadow: 0 18px 38px rgba(55,72,145,.13);
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {
      display: flex !important; flex: 1 1 auto !important; flex-direction: column !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:last-child {
      margin-top: auto !important;
    }
    #modellab-brand { color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; opacity: 1 !important; text-shadow: 0 2px 16px rgba(0,0,0,.18); font-family: 'Space Grotesk', sans-serif; font-size: clamp(2.7rem,5vw,4rem); line-height: 1.05; font-weight: 700; margin: .55rem 0 .75rem; }
    .choice-hero { position:relative; isolation:isolate; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:2rem; min-height:245px; padding:2.25rem 2.6rem; border:1px solid rgba(255,255,255,.12); border-radius:26px; margin:.35rem 0 1.15rem;
      background: radial-gradient(circle at 82% 18%,rgba(120,136,255,.7) 0,transparent 33%),radial-gradient(circle at 72% 120%,rgba(67,210,190,.18) 0,transparent 35%),linear-gradient(118deg,#0c1830 0%,#1b3158 58%,#4058a2 100%);
      color:#fff; box-shadow:0 20px 48px rgba(27,45,83,.2); }
    .choice-hero::after { content:""; position:absolute; z-index:-1; width:420px; height:420px; right:-150px; top:-250px; border:1px solid rgba(221,229,255,.18); border-radius:50%; box-shadow:0 0 0 30px rgba(221,229,255,.035),0 0 0 64px rgba(221,229,255,.025); }
    .hero-copy { position:relative; z-index:1; max-width:620px; }
    .hero-eyebrow { display:flex; align-items:center; gap:.55rem; color:#d0d8ff; text-transform:uppercase; letter-spacing:.16em; font-size:.75rem; font-weight:800; }
    .hero-pulse { width:8px; height:8px; border-radius:50%; background:#63e4c4; box-shadow:0 0 0 5px rgba(99,228,196,.12),0 0 15px rgba(99,228,196,.7); }
    .hero-chips { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.2rem; }
    .hero-chip { padding:.38rem .7rem; border:1px solid rgba(219,228,255,.2); border-radius:999px; background:rgba(255,255,255,.07); color:#e8edff; font-size:.8rem; font-weight:600; }
    .hero-visual { position:relative; flex:0 0 min(40%,390px); min-height:175px; padding:1rem 1.1rem .85rem; border:1px solid rgba(216,226,255,.22); border-radius:20px; background:linear-gradient(145deg,rgba(255,255,255,.13),rgba(255,255,255,.045)); box-shadow:inset 0 1px rgba(255,255,255,.14),0 18px 32px rgba(6,13,29,.16); backdrop-filter:blur(8px); }
    .hero-visual-label { display:flex; justify-content:space-between; color:#d8e1ff; font-size:.68rem; font-weight:800; letter-spacing:.14em; }
    .hero-visual svg { display:block; width:100%; height:112px; margin:.25rem 0 0; }
    .hero-visual-note { display:flex; justify-content:space-between; color:#e2e9ff; font-size:.67rem; font-weight:700; letter-spacing:.08em; }
    .proof-strip { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.8rem; margin:0 0 2.1rem; }
    .proof-item { display:flex; align-items:center; gap:.8rem; padding:.8rem 1rem; border:1px solid #e1e8f3; border-radius:14px; background:rgba(255,255,255,.72); box-shadow:0 6px 18px rgba(30,48,83,.035); }
    .proof-value { color:#4f46e5; font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:700; white-space:nowrap; }
    .proof-label { color:#58677e; font-size:.86rem; font-weight:600; line-height:1.3; }
    .task-kicker { display:inline-flex; align-items:center; gap:.4rem; margin:.15rem 0 .2rem; color:#5969d8; font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] h3 { margin:.1rem 0 .5rem; font-size:1.6rem; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] p { font-size:1.02rem; line-height:1.6; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stCaptionContainer"] { margin-top:.35rem; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] div.stButton > button { box-shadow:0 8px 18px rgba(79,70,229,.2); transition:transform .16s ease,box-shadow .16s ease,filter .16s ease; }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] div.stButton > button:hover { transform:translateY(-2px); box-shadow:0 12px 24px rgba(79,70,229,.3); filter:brightness(1.04); }
    .choice-note { display:flex; align-items:center; gap:.65rem; margin-top:1rem; padding:.85rem 1rem; border:1px solid #cbdcff; border-radius:14px; background:linear-gradient(100deg,#e8f2ff,#eff3ff); color:#244574; font-size:.94rem; }
    .choice-note strong { color:#293f72; }
    @media (max-width:850px) { .choice-hero { padding:1.8rem; } .hero-visual { flex-basis:36%; } .proof-strip { gap:.55rem; } .proof-item { padding:.7rem; } }
    @media (max-width:650px) { .choice-hero { min-height:0; padding:1.55rem; } .hero-visual { display:none; } .proof-strip { grid-template-columns:1fr; margin-bottom:1.5rem; } }
    @media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; transition-duration:.01ms !important; animation-duration:.01ms !important; } }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .choice-hero .eyebrow { color: #c7d2fe !important; text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .choice-hero p { color: #e4ebff !important; font-size: 1.05rem; margin: 0; }
    div.stButton > button { min-height: 3.3rem; border-radius: 12px; font-weight: 700; }
    [data-testid="stMain"] div.stButton > button[kind="primary"] { background: #4f46e5 !important; border: 0 !important; color: #fff !important; }
    [data-testid="stMain"] div.stButton > button[kind="primary"] * { color: #fff !important; }
    [data-testid="stMain"] [data-testid="stAlert"] { background: #dbeafe !important; border: 1px solid #bfdbfe !important; color: #1e3a8a !important; opacity: 1 !important; }
    [data-testid="stMain"] [data-testid="stAlert"] *,
    [data-testid="stMain"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * { color: #1e3a8a !important; -webkit-text-fill-color: #1e3a8a !important; opacity: 1 !important; }
    </style>
    <div class="choice-hero">
      <div class="hero-copy">
        <div class="hero-eyebrow"><span class="hero-pulse"></span> Practical machine learning studio</div>
        <div id="modellab-brand">ModelLab</div>
        <p>Bring a dataset. Explore the patterns. See how different models perform.</p>
        <div class="hero-chips"><span class="hero-chip">Regression</span><span class="hero-chip">Classification</span><span class="hero-chip">Model comparison</span></div>
      </div>
      <div class="hero-visual" aria-hidden="true">
        <div class="hero-visual-label"><span>FROM DATA TO INSIGHT</span><span>01 — 03</span></div>
        <svg viewBox="0 0 360 120" role="presentation">
          <defs><linearGradient id="mlLine" x1="0" x2="1"><stop offset="0" stop-color="#64e0c3"/><stop offset="1" stop-color="#a9b3ff"/></linearGradient></defs>
          <path d="M24 89 C66 86 73 58 111 67 S159 88 193 55 S249 58 280 36 S324 28 340 19" fill="none" stroke="url(#mlLine)" stroke-width="3.5" stroke-linecap="round"/>
          <path d="M24 102 H340 M24 70 H340 M24 38 H340" stroke="rgba(226,235,255,.13)" stroke-width="1"/>
          <circle cx="24" cy="89" r="5" fill="#64e0c3"/><circle cx="111" cy="67" r="5" fill="#78d7dc"/><circle cx="193" cy="55" r="5" fill="#8cc7ec"/><circle cx="280" cy="36" r="5" fill="#9eafff"/><circle cx="340" cy="19" r="5" fill="#c0c8ff"/>
        </svg>
        <div class="hero-visual-note"><span>DATA</span><span>MODELS</span><span>RESULTS</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="ml-side-brand">
          <div class="ml-side-mark">ML</div>
          <div><p class="ml-side-title">ModelLab</p><p class="ml-side-kicker">SUPERVISED LEARNING</p></div>
        </div>
          <p class="ml-side-intro">I built this space to try different models, work with datasets, and see how their predictions compare.</p>
        <div class="ml-side-section">YOUR WORKFLOW</div>
        <div class="ml-flow">
          <div class="ml-flow-step active"><span class="ml-flow-number">01</span><span>Pick a prediction task</span></div>
          <div class="ml-flow-step"><span class="ml-flow-number">02</span><span>Choose data and features</span></div>
          <div class="ml-flow-step"><span class="ml-flow-number">03</span><span>Train and compare models</span></div>
        </div>
        <div class="ml-side-tip"><strong>New to the project?</strong><span>Try a demo dataset first. When you’re ready, upload your own CSV or Excel file.</span></div>
        <div class="ml-side-tags">REGRESSION&nbsp; · &nbsp;CLASSIFICATION<br>PREPROCESSING&nbsp; · &nbsp;MODEL EVALUATION</div>
        <div class="ml-creator-card">
          <div class="ml-creator-head"><div class="ml-creator-avatar">PD</div><div><p class="ml-creator-label">CREATOR</p><p class="ml-creator-name">Prakash Dutta</p></div></div>
          <p class="ml-creator-college">Indian Institute of Information Technology Senapati, Manipur</p>
          <a class="ml-creator-email" href="mailto:rickydutta2005@gmail.com">✉ rickydutta2005@gmail.com</a>
          <div class="ml-creator-links">
            <a href="https://www.linkedin.com/in/prakash-dutta-b16552326/" target="_blank" rel="noopener noreferrer">LinkedIn ↗</a>
            <a href="https://github.com/prakash-dutta" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
            <a href="tel:7061910112">☎ 7061910112</a>
            <a href="https://wa.me/917061910112" target="_blank" rel="noopener noreferrer">WhatsApp ↗</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="proof-strip">'
    '<div class="proof-item"><span class="proof-value">22</span><span class="proof-label">algorithms to explore</span></div>'
    '<div class="proof-item"><span class="proof-value">CSV + Excel</span><span class="proof-label">bring your own dataset</span></div>'
    '<div class="proof-item"><span class="proof-value">Before + after</span><span class="proof-label">understand the model results</span></div>'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown("## Choose a prediction task")
st.caption("Start with the kind of answer you want the model to produce.")
regression, classification = st.columns(2, gap="large")

with regression:
    with st.container(border=True):
        st.markdown('<div class="task-kicker">TASK 01 · NUMERIC OUTPUT</div>', unsafe_allow_html=True)
        st.markdown("### 📈 Regression")
        st.write("Estimate a number, such as a price, score, age, or demand.")
        st.caption("Explore linear, tree-based, boosting, and other regression models.")
        if st.button("Explore regression", type="primary", width="stretch"):
            st.switch_page("pages/Regression.py")

with classification:
    with st.container(border=True):
        st.markdown('<div class="task-kicker">TASK 02 · CATEGORY OUTPUT</div>', unsafe_allow_html=True)
        st.markdown("### 🏷️ Classification")
        st.write("Assign a label, such as a class, status, or yes/no outcome.")
        st.caption("Explore logistic, tree-based, boosting, and other classification models.")
        if st.button("Explore classification", type="primary", width="stretch"):
            st.switch_page("pages/Classification.py")

st.markdown('<div class="choice-note"><span>✦</span><span><strong>Quick guide:</strong> predict a number with Regression; predict a label or category with Classification.</span></div>', unsafe_allow_html=True)
