"""Landing page for choosing a supervised learning problem."""

import streamlit as st

st.set_page_config(page_title="ModelLab | Choose a problem", page_icon="✳️", layout="wide")

st.markdown(
    """
    <style>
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
    .ml-creator-links a { padding:.3rem .5rem; border:1px solid #465d84; border-radius:8px; color:#eef2ff !important; font-size:.76rem; font-weight:700; text-decoration:none; }
    .ml-creator-links a:hover { background:#344a70; border-color:#8293ff; }
    .stApp { background: #f4f7fb; color: #17243b; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] { background-color: #f4f7fb !important; color: #17243b !important; }
    [data-testid="stMain"] { color: #17243b !important; }
    [data-testid="stMain"] h2, [data-testid="stMain"] h3,
    [data-testid="stMain"] p, [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] * { color: #23324a !important; }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: #52627a !important; }
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: #dbe3ee; border-radius: 16px; }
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
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {
      display: flex !important; flex: 1 1 auto !important; flex-direction: column !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:last-child {
      margin-top: auto !important;
    }
    #modellab-brand { color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; opacity: 1 !important; text-shadow: 0 1px 2px rgba(0,0,0,.22); font-family: 'Space Grotesk', sans-serif; font-size: 2.4rem; line-height: 1.2; font-weight: 700; margin: .55rem 0; }
    .choice-hero { padding: 2rem 2.2rem; border-radius: 22px; margin: .5rem 0 1.6rem;
      background: radial-gradient(circle at 86% 15%, #586bea 0, transparent 34%), linear-gradient(120deg,#111c32,#263d66 72%,#344c80);
      color: #fff; box-shadow: 0 14px 35px rgba(27,45,83,.18); }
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
      <div class="eyebrow">Interactive machine learning workspace</div>
      <div id="modellab-brand">ModelLab</div>
      <p>Pick what you want your model to predict.</p>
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
          <div class="ml-creator-links"><a href="tel:7061910112">☎ 7061910112</a><a href="https://wa.me/917061910112" target="_blank" rel="noopener noreferrer">WhatsApp ↗</a></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("## What do you want to predict?")
st.caption("Predicting a number? Choose Regression. Predicting a label or category? Choose Classification.")
regression, classification = st.columns(2, gap="large")

with regression:
    with st.container(border=True):
        st.markdown("### 📈 Regression")
        st.write("Predict a numeric value, such as a price, score, age, or amount.")
        st.caption("Examples: Linear, Polynomial, Ridge, Lasso, Decision Tree, Random Forest")
        if st.button("Choose Regression", type="primary", use_container_width=True):
            st.switch_page("pages/Regression.py")

with classification:
    with st.container(border=True):
        st.markdown("### 🏷️ Classification")
        st.write("Predict a category or text label, such as a class, status, or yes/no outcome.")
        st.caption("Examples: Logistic Regression, Decision Tree, Random Forest, SVC, KNN")
        if st.button("Choose Classification", type="primary", use_container_width=True):
            st.switch_page("pages/Classification.py")

st.info("Tip: a numeric target usually means Regression. A target made of labels or categories usually means Classification.")
