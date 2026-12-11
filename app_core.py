"""Interactive ModelLab interface for regression and classification."""

import html
from io import BytesIO
from time import perf_counter
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from urllib.parse import quote
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge, SGDClassifier, SGDRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    precision_recall_fscore_support,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.datasets import make_classification, make_regression




def render_app(task_override: str | None = None) -> None:
    page_title = f"ModelLab | {task_override}" if task_override else "ModelLab | Supervised Learning Studio"
    st.set_page_config(page_title=page_title, page_icon="✳️", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
        [data-testid="stSidebarNav"] { display: none !important; }
        .stApp { min-height:100vh; background:radial-gradient(ellipse at 8% 9%,rgba(118,134,255,.2),transparent 29%),radial-gradient(ellipse at 93% 73%,rgba(92,203,179,.16),transparent 27%),linear-gradient(145deg,#eef1ff 0%,#e6edf8 52%,#e9f4f1 100%); background-attachment:fixed; color:#15223a; }
        [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; color: #17243b !important; }
        [data-testid="stMain"] { color: #15223a !important; }
        [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
        [data-testid="stMain"] p, [data-testid="stMain"] label,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] { color: #23324a !important; }
        [data-testid="stMain"] .hero h1 { color: #ffffff !important; }
        [data-testid="stMain"] .hero p { color: #e4ebff !important; }
        [data-testid="stMain"] .hero .eyebrow { color: #c7d2fe !important; }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.025em; }
        [data-testid="stSidebar"] { background: radial-gradient(ellipse at 100% 0%,rgba(94,109,238,.18),transparent 35%),linear-gradient(180deg,#101a2e,#142440 72%,#192b48); }
        [data-testid="stSidebar"] * { color: #edf3ff; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] { color: #17243b !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] section,
        [data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] { background: #f1f5fb !important; border: 1px solid #cbd5e1 !important; border-radius: 12px !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] { background: #ffffff !important; border: 1px solid #d7e0ec !important; border-radius: 10px !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] * { color: #17243b !important; -webkit-text-fill-color: #17243b !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] section *,
        [data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * { color: #17243b !important; -webkit-text-fill-color: #17243b !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] button { background: #5369ec !important; border: 1px solid #5369ec !important; color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] button * { color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; fill: #ffffff !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] button[aria-label*="Remove"] { background: #e2e8f0 !important; border-color: #cbd5e1 !important; color: #26374f !important; }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] button[aria-label*="Remove"] * { color: #26374f !important; -webkit-text-fill-color: #26374f !important; fill: #26374f !important; }
        [data-testid="stSidebar"] [data-testid="stAlert"] { background:#263b60 !important; border:1px solid #52698d !important; color:#f3f6ff !important; opacity:1 !important; }
        [data-testid="stSidebar"] [data-testid="stAlert"] *, [data-testid="stSidebar"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * { color:#f3f6ff !important; -webkit-text-fill-color:#f3f6ff !important; fill:#f3f6ff !important; opacity:1 !important; }
        [data-testid="stHeader"] { background: #111c32 !important; }
        [data-testid="stHeader"] * { color: #edf3ff !important; }
        [data-testid="stHeader"] svg { fill: #edf3ff !important; }
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stMain"] [data-baseweb="select"] > div { background: #fff !important; background-color: #fff !important; border-color: #cbd5e1 !important; }
        [data-testid="stSidebar"] [data-baseweb="select"] *,
        [data-testid="stMain"] [data-baseweb="select"] * { color: #17243b !important; -webkit-text-fill-color: #17243b !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-baseweb="select"] svg,
        [data-testid="stMain"] [data-baseweb="select"] svg { fill: #17243b !important; color: #17243b !important; }
        [data-baseweb="popover"] [role="listbox"],
        [data-baseweb="popover"] [role="option"] { background: #fff !important; background-color: #fff !important; color: #17243b !important; -webkit-text-fill-color: #17243b !important; }
        [data-testid="stSidebar"] input, [data-testid="stMain"] input,
        [data-testid="stSidebar"] textarea, [data-testid="stMain"] textarea { background-color: #fff !important; color: #17243b !important; -webkit-text-fill-color: #17243b !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-baseweb="tag"], [data-testid="stMain"] [data-baseweb="tag"] { background: #5369ec !important; color: #fff !important; }
        [data-testid="stSidebar"] [data-baseweb="tag"] *, [data-testid="stMain"] [data-baseweb="tag"] * { color: #fff !important; -webkit-text-fill-color: #fff !important; }
        [data-testid="stSidebar"] [data-testid="stNumberInput"] div[data-baseweb="input"] { background: #fff !important; border-color: #cbd5e1 !important; }
        [data-testid="stSidebar"] [data-testid="stNumberInput"] input { background: #fff !important; color: #17243b !important; }
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: #f8fafc !important; color: #17243b !important; border-color: #cbd5e1 !important; }
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button,
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button * { color: #17243b !important; fill: #17243b !important; stroke: #17243b !important; opacity: 1 !important; }
        [data-testid="stMain"] [data-testid="stAlert"] { background: #eaf3ff !important; border: 1px solid #bfdbfe !important; color: #173b70 !important; opacity: 1 !important; }
        [data-testid="stMain"] [data-testid="stAlert"] *,
        [data-testid="stMain"] [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * { color: #173b70 !important; -webkit-text-fill-color: #173b70 !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-baseweb="tag"] { background: #5369ec !important; }
        [data-testid="stSidebar"] [data-baseweb="tag"] * { color: #fff !important; }
        .hero { position:relative; isolation:isolate; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:2rem; min-height:205px; padding:1.9rem 2.2rem; border:1px solid rgba(255,255,255,.12); border-radius:24px; margin:.35rem 0 1.45rem;
          background:radial-gradient(circle at 82% 14%,rgba(113,132,255,.64) 0,transparent 34%),radial-gradient(circle at 74% 120%,rgba(67,210,190,.16) 0,transparent 35%),linear-gradient(118deg,#0c1830 0%,#1b3158 58%,#4058a2 100%);
          color:#fff; box-shadow:0 18px 42px rgba(27,45,83,.18); }
        .hero::after { content:""; position:absolute; z-index:-1; width:330px; height:330px; right:-140px; top:-205px; border:1px solid rgba(221,229,255,.18); border-radius:50%; box-shadow:0 0 0 28px rgba(221,229,255,.035),0 0 0 60px rgba(221,229,255,.025); }
        .hero-copy { position:relative; z-index:1; max-width:670px; }
        .hero h1 { color:#fff; font-size:clamp(2.25rem,4vw,3.25rem); line-height:1.05; margin:.5rem 0 .65rem; }
        .hero p { color:#e4ebff; margin:0; font-size:1.02rem; line-height:1.6; }
        .eyebrow { display:flex; align-items:center; gap:.55rem; text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:800; color:#c7d2fe; margin-bottom:.5rem; }
        .hero-dot { width:8px; height:8px; flex:0 0 8px; border-radius:50%; background:#63e4c4; box-shadow:0 0 0 5px rgba(99,228,196,.12),0 0 15px rgba(99,228,196,.7); }
        .hero-tags { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:1rem; }
        .hero-tags span { padding:.32rem .62rem; border:1px solid rgba(219,228,255,.2); border-radius:999px; background:rgba(255,255,255,.07); color:#e8edff; font-size:.7rem; font-weight:700; letter-spacing:.06em; }
        .hero-illustration { flex:0 0 min(34%,340px); min-height:145px; padding:.8rem 1rem .65rem; border:1px solid rgba(216,226,255,.22); border-radius:18px; background:linear-gradient(145deg,rgba(255,255,255,.13),rgba(255,255,255,.045)); box-shadow:inset 0 1px rgba(255,255,255,.14),0 18px 32px rgba(6,13,29,.16); backdrop-filter:blur(8px); }
        .hero-illustration-label { color:#d8e1ff; font-size:.66rem; font-weight:800; letter-spacing:.14em; }
        .hero-illustration svg { display:block; width:100%; height:100px; margin:.1rem 0 0; }
        .hero-illustration-note { display:flex; justify-content:space-between; color:#e2e9ff; font-size:.65rem; font-weight:700; letter-spacing:.07em; }
        [data-testid="stMain"] h3, [data-testid="stMain"] h4 { padding-left:.65rem; border-left:3px solid #7282f5; }
        [data-testid="stSidebar"] h3 { padding-left:0; border-left:0; }
        div[data-testid="stMetric"] { position:relative; overflow:hidden; background:linear-gradient(150deg,#fff,#fbfcff); border:1px solid #e1e8f2; padding:1rem 1.1rem; border-radius:17px; box-shadow:0 6px 18px rgba(22,43,76,.045); transition:transform .17s ease,box-shadow .17s ease,border-color .17s ease; }
        div[data-testid="stMetric"]::before { content:""; position:absolute; top:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#5369ec,#9a68e8,#58cbb5); opacity:.85; }
        div[data-testid="stMetric"]:hover { transform:translateY(-2px); border-color:#c5cef8; box-shadow:0 12px 25px rgba(44,62,125,.1); }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #17243b !important; }
        [data-testid="stMetricLabel"] { color: #5a6a82 !important; }
        div.stButton > button[kind="primary"] { border:0; border-radius:12px; background:linear-gradient(110deg,#5369ec,#7958d8); font-weight:700; min-height:2.8rem; box-shadow:0 7px 18px rgba(83,105,236,.2); transition:transform .16s ease,box-shadow .16s ease,filter .16s ease; }
        div.stButton > button[kind="primary"]:hover { transform:translateY(-2px); box-shadow:0 12px 23px rgba(83,105,236,.3); filter:brightness(1.04); }
        div.stButton > button { border-radius:11px; transition:transform .16s ease,border-color .16s ease; }
        [data-testid="stMain"] [data-testid="stPlotlyChart"] { overflow:hidden; border:1px solid #e3e9f2; border-radius:17px; background:#fff; box-shadow:0 7px 20px rgba(22,43,76,.045); }
        [data-testid="stMain"] [data-testid="stDataFrame"] { overflow:hidden; border:1px solid #e1e8f2; border-radius:14px; background:#fff; box-shadow:0 5px 16px rgba(22,43,76,.035); }
        [data-testid="stMain"] [data-baseweb="select"] > div:focus-within,
        [data-testid="stMain"] input:focus, [data-testid="stSidebar"] input:focus { border-color:#6878ef !important; box-shadow:0 0 0 3px rgba(83,105,236,.15) !important; }
        [data-testid="stExpander"] { border: 1px solid #e3e9f2; border-radius: 14px; background: #fff; }
        [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
        [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #23324a !important; }
        [data-testid="stMain"] [data-testid="stExpander"] details > summary { background: #edf2fa !important; color: #17243b !important; }
        [data-testid="stMain"] [data-testid="stExpander"] details > summary * { color: #17243b !important; fill: #17243b !important; }
        [data-testid="stMain"] [data-testid="stDownloadButton"] button { background: #5369ec !important; border: 0 !important; color: #fff !important; }
        [data-testid="stMain"] [data-testid="stDownloadButton"] button * { color: #fff !important; fill: #fff !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] { background: #1b2b45 !important; border-color: #344664 !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] details > summary { background: #243957 !important; color: #f5f7ff !important; -webkit-text-fill-color: #f5f7ff !important; border-radius: 12px !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] details > summary *,
        [data-testid="stSidebar"] [data-testid="stExpander"] details > summary [data-testid="stMarkdownContainer"] * { color: #f5f7ff !important; -webkit-text-fill-color: #f5f7ff !important; fill: #f5f7ff !important; opacity: 1 !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] details > summary:hover { background: #30496e !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #edf3ff !important; -webkit-text-fill-color: #edf3ff !important; opacity: 1 !important; }
        [data-testid="stSidebar"] div.stButton > button:not([kind="primary"]) { background: #263b60 !important; border: 1px solid #52698d !important; color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important; font-weight: 700 !important; }
        [data-testid="stSidebar"] div.stButton > button:not([kind="primary"]) *,
        [data-testid="stSidebar"] div.stButton > button:not([kind="primary"]) svg { color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important; fill: #f8fafc !important; opacity: 1 !important; }
        [data-testid="stSidebar"] div.stButton > button:not([kind="primary"]):hover { background: #354e76 !important; border-color: #8094ff !important; }
        [data-testid="stSidebar"] .developer-card { padding: 1rem; border: 1px solid #3a4e70; border-radius: 18px; background: radial-gradient(circle at 90% 0%, rgba(91,108,238,.35), transparent 45%), linear-gradient(140deg,#1c2d4c,#182640); box-shadow: 0 10px 24px rgba(0,0,0,.22); transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease; }
        [data-testid="stSidebar"] .developer-card:hover { transform: translateY(-2px); border-color: #7586ff; box-shadow: 0 14px 28px rgba(0,0,0,.3); }
        [data-testid="stSidebar"] .developer-card-top { display: flex; align-items: center; gap: .75rem; }
        [data-testid="stSidebar"] .developer-avatar { width: 48px; height: 48px; flex: 0 0 48px; display: grid; place-items: center; border-radius: 15px; background: linear-gradient(135deg,#697cff,#9b63dc); color: white !important; font-size: 1rem; font-weight: 800; box-shadow: 0 5px 15px rgba(83,105,236,.35); }
        [data-testid="stSidebar"] .developer-card .developer-kicker { color: #aebeff !important; font-size: .65rem; font-weight: 800; letter-spacing: .13em; margin: 0 0 .15rem; }
        [data-testid="stSidebar"] .developer-card .developer-name { color: #fff !important; font-family: 'Space Grotesk',sans-serif; font-size: 1.05rem; font-weight: 700; margin: 0; }
        [data-testid="stSidebar"] .developer-card .developer-college { color: #d4def2 !important; font-size: .78rem; line-height: 1.45; margin: .85rem 0 .5rem; }
        [data-testid="stSidebar"] .developer-card .developer-email { color: #c8d1ff !important; font-size: .8rem; overflow-wrap: anywhere; margin: 0; }
        [data-testid="stSidebar"] .developer-card .developer-email a { color: #c8d1ff !important; text-decoration: none; }
        [data-testid="stSidebar"] .developer-card .developer-email a:hover { color: #fff !important; text-decoration: underline; }
        [data-testid="stSidebar"] .developer-socials { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.75rem; }
        [data-testid="stSidebar"] .developer-socials a { display:inline-flex; align-items:center; padding:.34rem .58rem; border:1px solid #52698d; border-radius:9px; background:rgba(255,255,255,.045); color:#eef2ff !important; font-size:.76rem; font-weight:700; text-decoration:none; transition:background .16s ease,border-color .16s ease,transform .16s ease; }
        [data-testid="stSidebar"] .developer-socials a:hover { transform:translateY(-1px); background:#30496e; border-color:#8293ff; color:#fff !important; }
        [data-testid="stSidebar"] [data-testid="stLinkButton"] a { display: flex; justify-content: center; border: 0 !important; border-radius: 11px !important; background: linear-gradient(110deg,#5369ec,#7958d8) !important; color: #fff !important; font-weight: 700 !important; transition: transform .15s ease, box-shadow .15s ease; }
        [data-testid="stSidebar"] [data-testid="stLinkButton"] a:hover { transform: translateY(-1px); box-shadow: 0 7px 18px rgba(83,105,236,.32); }
        .small-note { color: #65738a; font-size: .88rem; }
        @media (max-width:900px) { .hero { padding:1.6rem; } .hero-illustration { flex-basis:32%; } }
        @media (max-width:680px) { .hero { min-height:0; padding:1.5rem; } .hero-illustration { display:none; } }
        @media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; transition-duration:.01ms !important; animation-duration:.01ms !important; } }
        </style>
        """,
        unsafe_allow_html=True,
    )

    REGRESSION_MODELS = [
        "Linear Regression", "Polynomial Regression", "Ridge Regression", "Lasso Regression",
        "SGD Regressor", "Decision Tree Regressor", "Random Forest Regressor",
        "Extra Trees Regressor", "Gradient Boosting Regressor", "AdaBoost Regressor",
        "Support Vector Regression (SVR)", "K-Nearest Neighbors Regressor",
    ]
    CLASSIFICATION_MODELS = [
        "Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier",
        "Extra Trees Classifier", "Gradient Boosting Classifier", "AdaBoost Classifier",
        "SGD Classifier", "Support Vector Classifier (SVC)",
        "K-Nearest Neighbors Classifier", "Gaussian Naive Bayes",
    ]

    # Only publish contact details that the developer wants visible to visitors.
    DEVELOPER_PROFILE = {
        "name": "Prakash Dutta",
        "email": "rickydutta2005@gmail.com",
        "college": "Indian Institute of Information Technology Senapati, Manipur",
        "phone": "7061910112",
        "whatsapp": "https://web.whatsapp.com/",
        "socials": {
            "LinkedIn": "https://www.linkedin.com/in/prakash-dutta-b16552326/",
            "GitHub": "https://github.com/prakash-dutta",
            "Instagram": "https://www.instagram.com/praku9_18?bqrl=MXdxbDN6bjVveHYwNA==",
            "X": "",
            "Portfolio": "",
        },
    }

    hero_scope = f"{html.escape(task_override).upper()} WORKSPACE" if task_override else "SUPERVISED LEARNING WORKSPACE"
    st.markdown(
        '<div class="hero"><div class="hero-copy">'
        f'<div class="eyebrow"><span class="hero-dot"></span>{hero_scope}</div>'
        '<h1>ModelLab</h1><p>Explore your data, train a model, and see how its predictions hold up.</p>'
        '<div class="hero-tags"><span>DATA EXPLORATION</span><span>MODEL TRAINING</span><span>RESULTS YOU CAN INSPECT</span></div>'
        '</div><div class="hero-illustration" aria-hidden="true">'
        '<div class="hero-illustration-label">A MODEL LEARNS FROM PATTERNS</div>'
        '<svg viewBox="0 0 320 110" role="presentation">'
        '<defs><linearGradient id="workspaceLine" x1="0" x2="1"><stop offset="0" stop-color="#64e0c3"/><stop offset="1" stop-color="#a9b3ff"/></linearGradient></defs>'
        '<path d="M16 84 C52 82 59 56 92 64 S134 82 164 52 S211 55 239 34 S282 27 304 16" fill="none" stroke="url(#workspaceLine)" stroke-width="3.2" stroke-linecap="round"/>'
        '<path d="M16 96 H304 M16 64 H304 M16 32 H304" stroke="rgba(226,235,255,.13)" stroke-width="1"/>'
        '<circle cx="16" cy="84" r="4.5" fill="#64e0c3"/><circle cx="92" cy="64" r="4.5" fill="#78d7dc"/><circle cx="164" cy="52" r="4.5" fill="#8cc7ec"/><circle cx="239" cy="34" r="4.5" fill="#9eafff"/><circle cx="304" cy="16" r="4.5" fill="#c0c8ff"/>'
        '</svg><div class="hero-illustration-note"><span>INPUT</span><span>LEARNING</span><span>PREDICTION</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


    def make_demo_data(kind: str, rows: int, noise: float, seed: int, task: str) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        if task == "Classification":
            class_count = 3 if kind == "Multiclass demo" else 2
            X, target_ids = make_classification(
                n_samples=rows, n_features=5, n_informative=4, n_redundant=0,
                n_repeated=0, n_classes=class_count, n_clusters_per_class=1,
                flip_y=min(noise / 100, 0.45), random_state=seed,
            )
            target = np.array([f"Class {chr(65 + label)}" for label in target_ids])
        else:
            X, _ = make_regression(n_samples=rows, n_features=5, n_informative=5, noise=noise, random_state=seed)
            if kind == "Nonlinear demo":
                target = 7 * X[:, 0] ** 2 - 4 * X[:, 1] + 2.5 * X[:, 2] * X[:, 3] + rng.normal(0, noise, rows)
            else:
                target = 8 * X[:, 0] - 5 * X[:, 1] + 3 * X[:, 2] + rng.normal(0, noise, rows)
        frame = pd.DataFrame(X, columns=["feature_1", "feature_2", "feature_3", "feature_4", "feature_5"])
        frame["target"] = target
        frame["segment"] = rng.choice(["A", "B", "C"], size=rows)
        if task == "Regression":
            frame["target"] += frame["segment"].map({"A": -3, "B": 0, "C": 3})
        return frame


    def describe_column_type(series: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(series):
            return "Boolean"
        if pd.api.types.is_numeric_dtype(series):
            return "Numeric"
        if pd.api.types.is_datetime64_any_dtype(series):
            return "Date/time"
        return "Text/category"


    def style_light_table(frame: pd.DataFrame):
        return frame.style.set_properties(
            **{"background-color": "#ffffff", "color": "#17243b", "border-color": "#dbe3ee"}
        ).set_table_styles([
            {"selector": "th", "props": [("background-color", "#edf2fa"), ("color", "#17243b"), ("font-weight", "600")]},
            {"selector": "td", "props": [("color", "#17243b")]},
        ])


    def read_uploaded_dataset(uploaded_file, worksheet_name=None) -> pd.DataFrame:
        file_name = uploaded_file.name.lower()
        file_bytes = uploaded_file.getvalue()
        if file_name.endswith((".xlsx", ".xls")):
            return pd.read_excel(BytesIO(file_bytes), sheet_name=worksheet_name)

        errors = []
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                return pd.read_csv(BytesIO(file_bytes), sep=None, engine="python", encoding=encoding)
            except Exception as exc:
                errors.append(f"{encoding}: {exc}")
        raise ValueError("Could not parse this CSV. Check its delimiter and encoding. " + errors[-1])


    def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
        cleaned_names = []
        used_names = set()
        for index, raw_name in enumerate(frame.columns, start=1):
            base_name = str(raw_name).strip() or f"Column {index}"
            candidate = base_name
            suffix = 2
            while candidate in used_names:
                candidate = f"{base_name}_{suffix}"
                suffix += 1
            cleaned_names.append(candidate)
            used_names.add(candidate)
        frame.columns = cleaned_names
        return frame


    def make_model(task: str, name: str, params: dict, seed: int, train_rows: int):
        depth = params.get("max_depth") or None
        if task == "Regression":
            if name in ("Linear Regression", "Polynomial Regression"):
                estimator = LinearRegression()
            elif name == "Ridge Regression":
                estimator = Ridge(alpha=params.get("alpha", 1.0))
            elif name == "Lasso Regression":
                estimator = Lasso(alpha=params.get("alpha", 0.1), max_iter=20000)
            elif name == "SGD Regressor":
                estimator = SGDRegressor(alpha=params.get("alpha", 0.0001), max_iter=params.get("max_iter", 5000), tol=1e-3, random_state=seed)
            elif name == "Decision Tree Regressor":
                estimator = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed)
            elif name == "Random Forest Regressor":
                estimator = RandomForestRegressor(n_estimators=params.get("n_estimators", 150), max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed, n_jobs=-1)
            elif name == "Extra Trees Regressor":
                estimator = ExtraTreesRegressor(n_estimators=params.get("n_estimators", 150), max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed, n_jobs=-1)
            elif name == "Gradient Boosting Regressor":
                estimator = GradientBoostingRegressor(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), max_depth=params.get("max_depth") or 3, random_state=seed)
            elif name == "AdaBoost Regressor":
                estimator = AdaBoostRegressor(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 1.0), random_state=seed)
            elif name == "Support Vector Regression (SVR)":
                estimator = SVR(C=params.get("C", 1.0), kernel=params.get("kernel", "rbf"), epsilon=params.get("epsilon", 0.1))
            elif name == "K-Nearest Neighbors Regressor":
                estimator = KNeighborsRegressor(n_neighbors=min(params.get("n_neighbors", 5), max(1, train_rows)), weights=params.get("weights", "distance"))
            else:
                raise ValueError(f"Unknown regression model: {name}")
        else:
            if name == "Logistic Regression":
                estimator = LogisticRegression(C=params.get("C", 1.0), max_iter=params.get("max_iter", 1000), class_weight=params.get("class_weight"), random_state=seed)
            elif name == "Decision Tree Classifier":
                estimator = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed, class_weight=params.get("class_weight"))
            elif name == "Random Forest Classifier":
                estimator = RandomForestClassifier(n_estimators=params.get("n_estimators", 150), max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed, n_jobs=-1, class_weight=params.get("class_weight"))
            elif name == "Extra Trees Classifier":
                estimator = ExtraTreesClassifier(n_estimators=params.get("n_estimators", 150), max_depth=depth, min_samples_leaf=params.get("min_samples_leaf", 1), random_state=seed, n_jobs=-1, class_weight=params.get("class_weight"))
            elif name == "Gradient Boosting Classifier":
                estimator = GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), max_depth=params.get("max_depth") or 3, random_state=seed)
            elif name == "AdaBoost Classifier":
                estimator = AdaBoostClassifier(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 1.0), random_state=seed)
            elif name == "SGD Classifier":
                estimator = SGDClassifier(loss="log_loss", alpha=params.get("alpha", 0.0001), max_iter=params.get("max_iter", 5000), random_state=seed, class_weight=params.get("class_weight"))
            elif name == "Support Vector Classifier (SVC)":
                estimator = SVC(C=params.get("C", 1.0), kernel=params.get("kernel", "rbf"), class_weight=params.get("class_weight"), random_state=seed)
            elif name == "K-Nearest Neighbors Classifier":
                estimator = KNeighborsClassifier(n_neighbors=min(params.get("n_neighbors", 5), max(1, train_rows)), weights=params.get("weights", "distance"))
            elif name == "Gaussian Naive Bayes":
                estimator = GaussianNB()
            else:
                raise ValueError(f"Unknown classification model: {name}")
        return estimator


    def build_pipeline(task: str, name: str, X: pd.DataFrame, params: dict, seed: int, train_rows: int, imputation_settings: dict):
        numeric = [column for column in X.columns if pd.api.types.is_numeric_dtype(X[column]) and not pd.api.types.is_bool_dtype(X[column])]
        categorical = [column for column in X.columns if column not in numeric]
        if not numeric and not categorical:
            raise ValueError("Select at least one feature column.")
        if task == "Regression" and name == "Polynomial Regression" and not numeric:
            raise ValueError("Polynomial Regression needs at least one numeric feature.")

        transforms = []
        if numeric:
            numeric_imputers = []
            for index, column in enumerate(numeric):
                setting = imputation_settings.get(column, {"method": "median"})
                method = setting["method"]
                strategy = {"Mean (average)": "mean", "Median": "median", "Most frequent (mode)": "most_frequent", "Custom numeric value": "constant"}.get(method, "median")
                options = {"strategy": strategy, "keep_empty_features": True}
                if strategy == "constant":
                    options["fill_value"] = setting.get("value", 0.0)
                numeric_imputers.append((f"numeric_{index}", SimpleImputer(**options), [column]))
            numeric_steps = [("impute_by_column", ColumnTransformer(numeric_imputers, remainder="drop")), ("scale", StandardScaler())]
            if task == "Regression" and name == "Polynomial Regression":
                numeric_steps.append(("polynomial", PolynomialFeatures(degree=params.get("degree", 2), include_bias=False)))
            transforms.append(("numeric", Pipeline(numeric_steps), numeric))
        if categorical:
            categorical_transforms = []
            for index, column in enumerate(categorical):
                setting = imputation_settings.get(column, {"method": "Most frequent (mode)"})
                method = setting["method"]
                strategy = "constant" if method == "Custom category label" else "most_frequent"
                options = {"strategy": strategy, "keep_empty_features": True}
                if strategy == "constant":
                    options["fill_value"] = setting.get("value", "Unknown")
                categorical_transforms.append((f"category_{index}", Pipeline([
                    ("imputer", SimpleImputer(**options)),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2, max_categories=100)),
                ]), [column]))
            transforms.append(("categorical", ColumnTransformer(categorical_transforms, remainder="drop"), categorical))
        prep = ColumnTransformer(transforms, remainder="drop")
        return Pipeline([("preprocess", prep), ("model", make_model(task, name, params, seed, train_rows))])


    def model_settings(name: str, task: str, compare_mode: bool = False) -> dict:
        params = {}
        with st.expander("⚙️ Customize model settings", expanded=not compare_mode):
            st.caption("These settings apply to the selected model. Compare mode uses defaults for the other models.")
            if name == "Polynomial Regression":
                params["degree"] = st.slider("Polynomial degree", 2, 4, 2, help="Higher degrees can fit more complex curves, but can overfit.")
            elif name in ("Ridge Regression", "Lasso Regression"):
                params["alpha"] = st.number_input("Regularization strength (alpha)", min_value=0.0001, value=1.0 if name.startswith("Ridge") else 0.1, step=0.1, format="%.4f")
            elif name in ("SGD Regressor", "SGD Classifier"):
                params["alpha"] = st.number_input("Regularization (alpha)", min_value=0.000001, value=0.0001, format="%.6f")
                params["max_iter"] = st.slider("Maximum training iterations", 1000, 20000, 5000, step=1000)
            elif name == "Logistic Regression":
                params["C"] = st.number_input("C (regularization inverse)", min_value=0.01, value=1.0, step=0.5)
                params["max_iter"] = st.slider("Maximum training iterations", 200, 5000, 1000, step=200)
                params["class_weight"] = st.selectbox("Class weighting", [None, "balanced"], format_func=lambda value: "None" if value is None else "Balanced")
            elif name in ("Decision Tree Regressor", "Random Forest Regressor", "Extra Trees Regressor", "Decision Tree Classifier", "Random Forest Classifier", "Extra Trees Classifier"):
                params["max_depth"] = st.slider("Maximum tree depth (0 = unlimited)", 0, 30, 0)
                if name in ("Random Forest Regressor", "Extra Trees Regressor", "Random Forest Classifier", "Extra Trees Classifier"):
                    params["n_estimators"] = st.slider("Number of trees", 50, 500, 150, step=50)
                params["min_samples_leaf"] = st.slider("Minimum samples per leaf", 1, 10, 1)
                if task == "Classification" and name in ("Decision Tree Classifier", "Random Forest Classifier", "Extra Trees Classifier"):
                    params["class_weight"] = st.selectbox("Class weighting", [None, "balanced"], format_func=lambda value: "None" if value is None else "Balanced")
            elif name in ("Gradient Boosting Regressor", "Gradient Boosting Classifier"):
                params["n_estimators"] = st.slider("Number of boosting steps", 25, 300, 100, step=25)
                params["learning_rate"] = st.number_input("Learning rate", min_value=0.01, value=0.1, step=0.05)
                params["max_depth"] = st.slider("Tree depth", 1, 10, 3)
            elif name in ("AdaBoost Regressor", "AdaBoost Classifier"):
                params["n_estimators"] = st.slider("Number of boosting steps", 25, 300, 100, step=25)
                params["learning_rate"] = st.number_input("Learning rate", min_value=0.01, value=1.0, step=0.1)
            elif name in ("Support Vector Regression (SVR)", "Support Vector Classifier (SVC)"):
                params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], help="RBF is a flexible default; linear is faster for large data.")
                params["C"] = st.number_input("C (fit vs. smoothness)", min_value=0.01, value=1.0, step=0.5)
                if name == "Support Vector Regression (SVR)":
                    params["epsilon"] = st.number_input("Epsilon", min_value=0.0, value=0.1, step=0.05)
                else:
                    params["class_weight"] = st.selectbox("Class weighting", [None, "balanced"], format_func=lambda value: "None" if value is None else "Balanced")
            elif name in ("K-Nearest Neighbors Regressor", "K-Nearest Neighbors Classifier"):
                params["n_neighbors"] = st.slider("Number of neighbors", 1, 25, 5)
                params["weights"] = st.selectbox("Neighbor weighting", ["distance", "uniform"])
            else:
                st.markdown('<span class="small-note">This model has no extra settings in this version.</span>', unsafe_allow_html=True)
        return params


    with st.sidebar:
        if task_override:
            task = task_override
            st.markdown(f"### {task} workspace")
            if st.button("← Choose a different problem", width="stretch"):
                st.switch_page("choose.py")
        else:
            st.markdown("### 00 · Choose your problem")
            task = st.radio(
                "What do you want to predict?",
                ["Regression", "Classification"],
                horizontal=True,
                key="prediction_task",
                help="Choose Regression for a numeric target, or Classification for category/text labels.",
            )
            st.caption("Numeric target → Regression · Category or text target → Classification")
        st.divider()
        st.markdown("### 01 · Your data")
        source = st.radio("Data source", ["Try a demo", "Upload file"], horizontal=True)
        if source == "Try a demo":
            demo_options = ["Nonlinear demo", "Linear demo"] if task == "Regression" else ["Binary classification demo", "Multiclass demo"]
            demo_kind = st.selectbox("Demo pattern", demo_options, help="Choose a ready-made example for this task.")
            demo_rows = st.slider("Demo rows", 100, 2000, 600, step=100)
            if task == "Regression":
                demo_noise = st.slider("Demo noise", 0.0, 30.0, 8.0, step=1.0)
            else:
                demo_noise = st.slider("Label noise (%)", 0.0, 30.0, 5.0, step=1.0)
            uploaded_file = None
        else:
            uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])
            worksheet_name = None
            if uploaded_file and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
                try:
                    excel_book = pd.ExcelFile(BytesIO(uploaded_file.getvalue()))
                    worksheet_name = st.selectbox("Worksheet", excel_book.sheet_names)
                except Exception as exc:
                    st.error(f"Could not open this Excel workbook: {exc}")
                    st.stop()
            st.caption("Supported: CSV and Excel (.xlsx, .xls). Your data is used in this session and is not saved by the app.")
        st.divider()
        st.markdown("### 02 · Prediction setup")

    if source == "Try a demo":
        data = make_demo_data(demo_kind, demo_rows, demo_noise, 42, task)
    elif uploaded_file is not None:
        try:
            data = read_uploaded_dataset(uploaded_file, worksheet_name)
            data = normalize_column_names(data)
            blank_rows = int(data.isna().all(axis=1).sum())
            blank_columns = list(data.columns[data.isna().all(axis=0)])
            if blank_rows:
                data = data.dropna(axis=0, how="all")
            if blank_columns:
                data = data.drop(columns=blank_columns)
            if blank_rows or blank_columns:
                st.info(f"Skipped {blank_rows:,} completely blank rows and {len(blank_columns):,} completely blank columns.")
        except Exception as exc:
            st.error(f"Could not read this dataset: {exc}")
            st.stop()
    else:
        st.info("👈 Choose the demo dataset or upload a CSV in the sidebar to get started.")
        st.stop()

    for column in data.columns:
        if pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column]):
            data[column] = data[column].replace([np.inf, -np.inf], np.nan)

    if data.empty or len(data.columns) < 2:
        st.error("Use a tabular dataset with at least two columns and one data row.")
        st.stop()

    with st.sidebar:
        target = st.selectbox("Target · what should the model predict?", list(data.columns), index=list(data.columns).index("target") if "target" in data.columns else len(data.columns) - 1)
        feature_options = [col for col in data.columns if col != target]
        features = st.multiselect("Features · information used to predict", feature_options, default=feature_options)
        model_names = REGRESSION_MODELS if task == "Regression" else CLASSIFICATION_MODELS
        missing_feature_columns = [column for column in features if data[column].isna().any()]
        imputation_settings = {}
        with st.expander(f"🧹 Missing-value rules · {len(missing_feature_columns)} feature columns", expanded=bool(missing_feature_columns)):
            st.caption("Choose a fill rule for each selected feature that has missing values. Fill values are learned from the training split only.")
            st.caption("Variance measures spread, so it is not a suitable value to put into an empty cell. Mean is the average; median is less affected by outliers.")
            for column in missing_feature_columns:
                is_numeric = pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column])
                observed = int(data[column].notna().sum())
                if is_numeric:
                    choices = (["Mean (average)", "Median", "Most frequent (mode)", "Custom numeric value", "Drop affected rows"]
                               if observed else ["Custom numeric value", "Drop affected rows"])
                    default_choice = "Median" if observed else "Custom numeric value"
                else:
                    choices = (["Most frequent (mode)", "Custom category label", "Drop affected rows"]
                               if observed else ["Custom category label", "Drop affected rows"])
                    default_choice = "Most frequent (mode)" if observed else "Custom category label"
                column_kind = "Numeric" if is_numeric else "Text/category"
                choice = st.selectbox(
                    f"{column} · {column_kind} · {int(data[column].isna().sum())} missing",
                    choices,
                    index=choices.index(default_choice),
                    key=f"imputation_method_{column}",
                )
                setting = {"method": choice}
                if choice == "Custom numeric value":
                    setting["value"] = st.number_input(f"Fill value for {column}", value=0.0, key=f"imputation_value_{column}")
                elif choice == "Custom category label":
                    setting["value"] = st.text_input(f"Fill label for {column}", value="Unknown", key=f"imputation_value_{column}")
                imputation_settings[column] = setting
            missing_target_rows = int(data[target].isna().sum())
            if missing_target_rows:
                st.info(f"{missing_target_rows} rows with a missing target/label will be dropped. Filling a target would invent the answer the model is meant to learn.")
            if not missing_feature_columns and not missing_target_rows:
                st.success("No missing values in the selected features or target.")
        mode = st.radio("Workspace mode", ["Train one model", "Compare models"], help="Comparison trains several models on the same split.")
        if mode == "Train one model":
            algorithm = st.selectbox("Algorithm", model_names)
            params = model_settings(algorithm, task)
            models_to_train = [algorithm]
        else:
            models_to_train = st.multiselect(
                "Models to compare",
                model_names,
                default=model_names,
                help="All algorithms start selected. Remove any you want to skip; every selected model uses the same test split.",
                key=f"models_to_compare_{task}_all_v1",
            )
            st.caption("The app will recommend the strongest model by your chosen score after the comparison finishes.")
            algorithm = st.selectbox("Customize this model", models_to_train or model_names)
            params = model_settings(algorithm, task, compare_mode=True)
        test_fraction = st.slider("Test set size", 10, 40, 20, 5, format="%d%%") / 100
        random_seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42)
        train_button = st.button(
            "🚀 Train and explore",
            type="primary",
            width="stretch",
            disabled=(mode == "Compare models" and not models_to_train),
        )
        st.divider()
        initials = "".join(part[0] for part in DEVELOPER_PROFILE["name"].split()[:2]).upper() or "ML"
        gmail_compose_url = f"https://mail.google.com/mail/?view=cm&fs=1&to={quote(DEVELOPER_PROFILE['email'], safe='')}"
        visible_social_links = "".join(
            f'<a href="{html.escape(DEVELOPER_PROFILE["socials"][label], quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(label)} ↗</a>'
            for label in ("LinkedIn", "GitHub")
            if DEVELOPER_PROFILE["socials"].get(label)
        )
        profile_card = (
            '<div class="developer-card"><div class="developer-card-top">'
            f'<div class="developer-avatar">{html.escape(initials)}</div>'
            '<div><p class="developer-kicker">THE CREATOR</p>'
            f'<p class="developer-name">{html.escape(DEVELOPER_PROFILE["name"])}</p></div></div>'
            f'<p class="developer-college">🎓 {html.escape(DEVELOPER_PROFILE["college"])}</p>'
            f'<p class="developer-email"><a href="{html.escape(gmail_compose_url, quote=True)}" target="_blank" rel="noopener noreferrer">✉️ {html.escape(DEVELOPER_PROFILE["email"])}</a></p>'
            f'<div class="developer-socials">{visible_social_links}</div></div>'
        )
        st.markdown(profile_card, unsafe_allow_html=True)
        with st.expander("✨ Connect with Prakash", expanded=False):
            st.link_button("✉️ Open Gmail compose", gmail_compose_url, width="stretch")
            if DEVELOPER_PROFILE["whatsapp"]:
                whatsapp_url = DEVELOPER_PROFILE["whatsapp"]
                if not whatsapp_url.startswith("https://wa.me/"):
                    whatsapp_url = f"https://wa.me/{''.join(ch for ch in whatsapp_url if ch.isdigit())}"
                st.link_button("🟢 Message on WhatsApp", whatsapp_url, width="stretch")
            for label, url in DEVELOPER_PROFILE["socials"].items():
                if url:
                    st.link_button(f"↗️ {label}", url, width="stretch")

    st.markdown("### Your dataset")
    sample_rows, sample_cols, missing_cells, numeric_cols = st.columns(4)
    sample_rows.metric("Rows", f"{len(data):,}")
    sample_cols.metric("Columns", f"{len(data.columns):,}")
    missing_cells.metric("Missing cells", f"{int(data.isna().sum().sum()):,}", help="The missing-value panel in the sidebar lets you choose how selected feature columns are handled.")
    numeric_cols.metric("Numeric columns", f"{len(data.select_dtypes(include=np.number).columns):,}")
    with st.expander("Preview dataset", expanded=False):
        st.dataframe(style_light_table(data.head(12)), width="stretch", hide_index=True)
        missing_profile = data.isna().sum().rename("Missing cells").rename_axis("Column").reset_index()
        missing_profile = missing_profile[missing_profile["Missing cells"] > 0]
        if not missing_profile.empty:
            st.markdown("**Missing values by column**")
            st.dataframe(style_light_table(missing_profile), width="stretch", hide_index=True)
        else:
            st.caption("There are no missing values in this dataset.")

    column_overview = []
    for column in data.columns:
        missing_count = int(data[column].isna().sum())
        if column == target:
            role = "Prediction target"
            action = "Drop rows with missing target" if missing_count else "No fill needed"
        elif column in features:
            role = "Input feature"
            if missing_count:
                choice = imputation_settings.get(column, {}).get("method", "Choose a rule")
                if choice in ("Custom numeric value", "Custom category label"):
                    choice += f" ({imputation_settings[column].get('value', '')})"
                action = choice
            else:
                action = "No fill needed"
        else:
            role = "Not selected"
            action = "Not used in this model"
        column_overview.append({
            "Column": column,
            "Type": describe_column_type(data[column]),
            "Role": role,
            "Missing cells": missing_count,
            "Handling rule": action,
        })
    with st.expander("Column types and missing-value handling", expanded=bool(data.isna().sum().sum())):
        st.caption("All columns are listed here, including text/category columns. The handling rule reflects your current sidebar choices.")
        st.dataframe(style_light_table(pd.DataFrame(column_overview)), width="stretch", hide_index=True)

    st.markdown("### Explore your data · Before training")
    st.caption("These charts describe the uploaded dataset before a model is trained. Choose a feature to see how it relates to the target.")
    target_chart_col, relationship_chart_col = st.columns(2)
    with target_chart_col:
        if task == "Regression":
            numeric_target_preview = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not numeric_target_preview.empty:
                target_distribution = px.histogram(
                    pd.DataFrame({target: numeric_target_preview}),
                    x=target,
                    nbins=30,
                    title=f"Distribution of {target}",
                    color_discrete_sequence=["#5369ec"],
                )
                target_distribution.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", yaxis_title="Rows", margin=dict(l=10, r=10, t=60, b=10))
                st.plotly_chart(target_distribution, width="stretch", theme=None)
            else:
                st.info("Choose a numeric target to preview its distribution for Regression.")
        else:
            class_distribution = data[target].dropna().astype(str).value_counts()
            if len(class_distribution) > 20:
                other_count = int(class_distribution.iloc[20:].sum())
                class_distribution = class_distribution.iloc[:20]
                class_distribution.loc["Other classes"] = other_count
            if not class_distribution.empty:
                target_distribution = px.bar(
                    class_distribution.rename_axis("Class").reset_index(name="Rows"),
                    x="Class",
                    y="Rows",
                    title=f"Class balance · {target}",
                    color="Class",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                target_distribution.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", showlegend=False, margin=dict(l=10, r=10, t=60, b=10))
                st.plotly_chart(target_distribution, width="stretch", theme=None)
            else:
                st.info("The selected target has no labeled values to preview.")

    with relationship_chart_col:
        if features:
            preview_feature = st.selectbox("Feature to explore", features, key=f"pretrain_feature_{task}")
            if task == "Regression":
                valid_target_preview = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if pd.api.types.is_numeric_dtype(data[preview_feature]) and not pd.api.types.is_bool_dtype(data[preview_feature]):
                    relationship_frame = pd.DataFrame({preview_feature: pd.to_numeric(data[preview_feature], errors="coerce"), target: valid_target_preview}).replace([np.inf, -np.inf], np.nan).dropna()
                    if not relationship_frame.empty:
                        relationship_chart = px.scatter(relationship_frame, x=preview_feature, y=target, title=f"{preview_feature} vs. {target}", opacity=0.7, color_discrete_sequence=["#5369ec"])
                        relationship_chart.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                        st.plotly_chart(relationship_chart, width="stretch", theme=None)
                    else:
                        st.info("There are not enough numeric values in this feature and target to draw a chart.")
                else:
                    relationship_frame = pd.DataFrame({"Category": data[preview_feature].astype("string").fillna("Missing").astype(str), target: valid_target_preview}).dropna(subset=[target])
                    common_categories = relationship_frame["Category"].value_counts().head(15).index
                    relationship_frame = relationship_frame[relationship_frame["Category"].isin(common_categories)]
                    if not relationship_frame.empty:
                        relationship_chart = px.box(relationship_frame, x="Category", y=target, title=f"{target} by {preview_feature}", points="outliers", color="Category", color_discrete_sequence=px.colors.qualitative.Bold)
                        relationship_chart.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", showlegend=False, margin=dict(l=10, r=10, t=60, b=10))
                        st.plotly_chart(relationship_chart, width="stretch", theme=None)
                    else:
                        st.info("There are no observed feature values to compare with this target.")
            elif pd.api.types.is_numeric_dtype(data[preview_feature]) and not pd.api.types.is_bool_dtype(data[preview_feature]):
                relationship_frame = pd.DataFrame({"Class": data[target].astype("string"), preview_feature: pd.to_numeric(data[preview_feature], errors="coerce")}).dropna()
                if not relationship_frame.empty:
                    relationship_chart = px.box(relationship_frame, x="Class", y=preview_feature, color="Class", title=f"{preview_feature} across {target} classes", points="outliers", color_discrete_sequence=px.colors.qualitative.Bold)
                    relationship_chart.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", showlegend=False, margin=dict(l=10, r=10, t=60, b=10))
                    st.plotly_chart(relationship_chart, width="stretch", theme=None)
                else:
                    st.info("There are no numeric feature values with labeled targets to plot.")
            else:
                relationship_frame = pd.DataFrame({"Feature category": data[preview_feature].astype("string").fillna("Missing").astype(str), "Class": data[target].astype("string")}).dropna()
                class_counts = pd.crosstab(relationship_frame["Feature category"], relationship_frame["Class"])
                top_categories = class_counts.sum(axis=1).nlargest(15).index
                class_counts = class_counts.loc[top_categories]
                if not class_counts.empty:
                    plot_frame = class_counts.rename_axis("Feature category").reset_index().melt(id_vars="Feature category", var_name="Class", value_name="Rows")
                    relationship_chart = px.bar(plot_frame, x="Feature category", y="Rows", color="Class", barmode="stack", title=f"Class counts by {preview_feature}", color_discrete_sequence=px.colors.qualitative.Bold)
                    relationship_chart.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                    st.plotly_chart(relationship_chart, width="stretch", theme=None)
                else:
                    st.info("There are no feature categories with labeled targets to plot.")
        else:
            st.info("Select at least one feature in the sidebar to preview its relationship with the target.")

    if not features:
        st.warning("Select at least one feature in the sidebar.")
        st.stop()
    if task == "Regression":
        target_values = pd.to_numeric(data[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if target_values.notna().sum() < 5:
            st.warning("Regression needs at least five numeric target values. If the target is a category or label, choose Classification in the sidebar.")
            st.stop()
        distinct_target_values = int(target_values.nunique(dropna=True))
        if distinct_target_values <= 10:
            st.info(f"This numeric target has only {distinct_target_values} distinct values. If they are category codes (for example 0/1 labels), choose Classification; use Regression when the values represent a measured quantity.")
    else:
        target_values = data[target].astype("string")
        class_count = int(target_values.nunique(dropna=True))
        if target_values.notna().sum() < 5 or class_count < 2:
            st.warning("Classification needs at least five labeled rows and at least two distinct target classes.")
            st.stop()
        if class_count > 50:
            st.warning(f"This target has {class_count} classes. Confirm it is a category label rather than a continuous value before training.")

    if train_button:
        working = data[features].copy()
        target_series = target_values.copy()
        if task == "Regression":
            target_series = target_series.replace([np.inf, -np.inf], np.nan)
        valid_rows = target_series.notna()
        drop_feature_columns = [
            column for column, setting in imputation_settings.items()
            if setting["method"] == "Drop affected rows"
        ]
        if drop_feature_columns:
            valid_rows &= working[drop_feature_columns].notna().all(axis=1)
        if int(valid_rows.sum()) < 5:
            st.error("Fewer than five usable rows remain after applying your missing-value choices. Choose an imputation method instead of dropping rows for some columns.")
            st.stop()
        X = working.loc[valid_rows].copy()
        y_display = target_series.loc[valid_rows]
        label_encoder = None
        class_names = []
        if task == "Classification":
            label_encoder = LabelEncoder()
            encoded_y = label_encoder.fit_transform(y_display.astype(str))
            y = pd.Series(encoded_y, index=y_display.index, name=target)
            class_names = [str(label) for label in label_encoder.classes_]
            y_display = y_display.astype(str)
        else:
            y = y_display
        numeric_inputs = [column for column in X.columns if pd.api.types.is_numeric_dtype(X[column]) and not pd.api.types.is_bool_dtype(X[column])]
        if len(numeric_inputs):
            X[numeric_inputs] = X[numeric_inputs].replace([np.inf, -np.inf], np.nan)
        try:
            test_rows = max(1, int(np.ceil(test_fraction * len(y))))
            train_rows = len(y) - test_rows
            class_total = int(y.nunique()) if task == "Classification" else 0
            can_stratify = task == "Classification" and int(y.value_counts().min()) >= 2 and test_rows >= class_total and train_rows >= class_total
            stratify_values = y if can_stratify else None
            if task == "Classification" and stratify_values is None:
                st.warning("There are too few examples per class for a stratified split. Evaluation may not include every class.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_fraction, random_state=int(random_seed), stratify=stratify_values
            )
        except Exception as exc:
            st.error(f"Could not create the train/test split: {exc}")
            st.stop()

        handling_report = []
        fill_values = {}
        missing_target_rows = int((~target_series.notna()).sum())
        if missing_target_rows:
            handling_report.append({
                "Column": target,
                "Type": describe_column_type(data[target]),
                "Missing cells": missing_target_rows,
                "Action": "Rows dropped (target values are not imputed)",
                "Fill value used": "—",
            })
        for column, setting in imputation_settings.items():
            method = setting["method"]
            if method == "Drop affected rows":
                affected_rows = int((target_series.notna() & working[column].isna()).sum())
                action = f"Dropped rows with missing {column}"
                fill_value = "—"
                handled_count = affected_rows
            else:
                train_values = X_train[column].dropna()
                if method == "Mean (average)":
                    value = float(pd.to_numeric(train_values, errors="coerce").mean())
                elif method == "Median":
                    value = float(pd.to_numeric(train_values, errors="coerce").median())
                elif method == "Most frequent (mode)":
                    modes = train_values.mode(dropna=True)
                    value = modes.iloc[0] if not modes.empty else "No observed training value"
                else:
                    value = setting.get("value", "")
                fill_values[column] = value
                action = method
                fill_value = f"{value:g} (learned from training rows)" if isinstance(value, (int, float, np.number)) else f"{value} (learned from training rows)"
                handled_count = int(X[column].isna().sum())
            handling_report.append({
                "Column": column,
                "Type": describe_column_type(data[column]),
                "Missing cells": handled_count,
                "Action": action,
                "Fill value used": fill_value,
            })

        model_ready_dataset = X.copy()
        for column, value in fill_values.items():
            model_ready_dataset[column] = model_ready_dataset[column].fillna(value)
        model_ready_dataset[target] = y_display
        model_ready_dataset = model_ready_dataset.reset_index(drop=True)

        run_results = {}
        progress = st.progress(0, text="Preparing model run…")
        total = len(models_to_train)
        for index, name in enumerate(models_to_train):
            try:
                active_params = params if name == algorithm else {}
                pipeline = build_pipeline(task, name, X_train, active_params, int(random_seed), len(X_train), imputation_settings)
                fit_started = perf_counter()
                pipeline.fit(X_train, y_train)
                fit_seconds = perf_counter() - fit_started
                pred = pipeline.predict(X_test)
                if task == "Regression":
                    run_results[name] = {
                        "pipeline": pipeline,
                        "predictions": np.asarray(pred),
                        "fit_seconds": fit_seconds,
                        "r2": float(r2_score(y_test, pred)) if len(y_test) > 1 else np.nan,
                        "mae": float(mean_absolute_error(y_test, pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                    }
                else:
                    run_results[name] = {
                        "pipeline": pipeline,
                        "predictions": np.asarray(pred, dtype=int),
                        "fit_seconds": fit_seconds,
                        "accuracy": float(accuracy_score(y_test, pred)),
                        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
                        "precision": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
                        "recall": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
                        "f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
                    }
            except Exception as exc:
                run_results[name] = {"error": str(exc)}
            progress.progress((index + 1) / max(total, 1), text=f"Training {name} · {index + 1} of {total}")
        progress.empty()
        st.session_state["model_lab_run"] = {
            "results": run_results,
            "y_test": y_test.reset_index(drop=True),
            "mode": mode,
            "task": task,
            "target": target,
            "rows": len(X_train),
            "test_rows": len(X_test),
            "models": models_to_train,
            "y_test_display": y_display.loc[y_test.index].reset_index(drop=True),
            "class_names": class_names,
            "handling_report": handling_report,
            "model_ready_dataset": model_ready_dataset,
        }

    run = st.session_state.get("model_lab_run")
    if run and run.get("task") != task:
        run = None
    if run:
        st.markdown("### Results studio")
        with st.expander("Missing values handled for this run", expanded=bool(run.get("handling_report"))):
            if run.get("handling_report"):
                st.dataframe(style_light_table(pd.DataFrame(run["handling_report"])), width="stretch", hide_index=True)
                st.caption("Mean, median, and mode are calculated using training rows only, then applied to the test rows.")
            else:
                st.success("No missing values needed handling for this run.")
        valid_results = {name: result for name, result in run["results"].items() if "error" not in result}
        failed_results = {name: result["error"] for name, result in run["results"].items() if "error" in result}
        if failed_results:
            with st.expander(f"Some models could not train ({len(failed_results)})", expanded=False):
                for name, error in failed_results.items():
                    st.error(f"{name}: {error}")
        if valid_results:
            # Keep existing browser sessions usable when code updates while a prior run is open.
            for result in valid_results.values():
                result.setdefault("fit_seconds", np.nan)
                if run["task"] == "Classification":
                    result.setdefault(
                        "balanced_accuracy",
                        float(balanced_accuracy_score(run["y_test"], result["predictions"])),
                    )
            if run["task"] == "Regression":
                summary = pd.DataFrame([{"Model": name, "R²": result["r2"], "MAE": result["mae"], "RMSE": result["rmse"], "Fit time (s)": result["fit_seconds"]} for name, result in valid_results.items()])
                metric_options = ["R²", "MAE", "RMSE"]
                ascending_metrics = {"MAE", "RMSE"}
                summary_format = {"R²": "{:.3f}", "MAE": "{:.3f}", "RMSE": "{:.3f}", "Fit time (s)": "{:.2f}"}
            else:
                summary = pd.DataFrame([{"Model": name, "Balanced accuracy": result["balanced_accuracy"], "F1 (weighted)": result["f1"], "Accuracy": result["accuracy"], "Precision (weighted)": result["precision"], "Recall (weighted)": result["recall"], "Fit time (s)": result["fit_seconds"]} for name, result in valid_results.items()])
                metric_options = ["Balanced accuracy", "F1 (weighted)", "Accuracy", "Precision (weighted)", "Recall (weighted)"]
                ascending_metrics = set()
                summary_format = {**{metric: "{:.3f}" for metric in metric_options}, "Fit time (s)": "{:.2f}"}
            recommended_model = None
            if run["mode"] == "Compare models":
                st.markdown("#### Model comparison and recommendation")
                better_metric = st.selectbox("Rank models by", metric_options, help="R² and classification scores are better when higher; MAE/RMSE are better when lower. Choose the metric that best matches your goal.", key=f"rank_metric_{run['task']}")
                ascending = better_metric in ascending_metrics
                ordered = summary.sort_values(better_metric, ascending=ascending)
                top_model = ordered.iloc[0]
                recommended_model = str(top_model["Model"])
                score_label = f"{top_model[better_metric]:.3f}"
                st.success(f"Recommended for {better_metric}: {top_model['Model']} · score {score_label} · fit time {top_model['Fit time (s)']:.2f} seconds")
                st.caption("The recommendation is based on this run’s held-out test split. Scores can change with a different split or metric.")
                styled_ordered = style_light_table(ordered).format(summary_format)
                st.dataframe(styled_ordered, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download model score table",
                    ordered.to_csv(index=False).encode("utf-8"),
                    "model_comparison_scores.csv",
                    "text/csv",
                )
                bar = px.bar(ordered, x="Model", y=better_metric, color="Model", title=f"Models ranked by {better_metric}", text_auto=".3f", color_discrete_sequence=px.colors.qualitative.Bold)
                bar.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), showlegend=False, plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                st.plotly_chart(bar, width="stretch", theme=None)

                st.markdown("#### Test predictions from every model")
                prediction_rows = {"Test row": np.arange(1, len(run["y_test"]) + 1)}
                if run["task"] == "Regression":
                    prediction_rows[f"Actual · {run['target']}"] = run["y_test"].to_numpy()
                    for model_name, model_result in valid_results.items():
                        prediction_rows[f"{model_name} · prediction"] = model_result["predictions"]
                else:
                    prediction_rows[f"Actual · {run['target']}"] = run["y_test_display"].astype(str).to_numpy()
                    for model_name, model_result in valid_results.items():
                        prediction_rows[f"{model_name} · prediction"] = [run["class_names"][int(value)] for value in model_result["predictions"]]
                all_model_predictions = pd.DataFrame(prediction_rows)
                st.caption("Each column shows a model’s prediction for the same held-out test rows. Failed models are listed above and omitted here.")
                with st.expander("View and download all model predictions", expanded=False):
                    preview_rows = all_model_predictions.head(1000)
                    if len(all_model_predictions) > len(preview_rows):
                        st.caption(f"Showing the first {len(preview_rows):,} rows; the download contains all {len(all_model_predictions):,} test predictions.")
                    if run["task"] == "Regression":
                        preview_rows = preview_rows.round(4)
                    st.dataframe(style_light_table(preview_rows), width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Download all model predictions",
                        all_model_predictions.to_csv(index=False).encode("utf-8"),
                        "all_model_predictions.csv",
                        "text/csv",
                    )

            display_options = list(valid_results.keys())
            display_index = display_options.index(recommended_model) if recommended_model in display_options else 0
            display_model = st.selectbox("Explore predictions for", display_options, index=display_index, key=f"display_model_{run['task']}")
            selected_result = valid_results[display_model]
            actual = run["y_test"].to_numpy()
            predicted = selected_result["predictions"]
            st.caption(f"{run['task']} · {display_model} · trained on {run['rows']:,} rows · evaluated on {run['test_rows']:,} unseen rows")
            if run["task"] == "Regression":
                k1, k2, k3 = st.columns(3)
                k1.metric("R² score", f"{selected_result['r2']:.3f}", help="Closer to 1 is usually better. A negative score means the model did worse than predicting the average.")
                k2.metric("Mean absolute error", f"{selected_result['mae']:.3f}", help="Average prediction error in the target's units.")
                k3.metric("Root mean squared error", f"{selected_result['rmse']:.3f}", help="Like MAE, but larger mistakes count more strongly.")

                plot_left, plot_right = st.columns(2)
                with plot_left:
                    scatter_df = pd.DataFrame({"Actual": actual, "Predicted": predicted, "Error": actual - predicted})
                    scatter = px.scatter(scatter_df, x="Actual", y="Predicted", color="Error", color_continuous_scale="RdYlBu_r", title="Actual vs predicted", hover_data={"Error": ":.3f"})
                    low = float(min(np.min(actual), np.min(predicted)))
                    high = float(max(np.max(actual), np.max(predicted)))
                    scatter.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(color="#334155", dash="dash"))
                    scatter.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                    st.plotly_chart(scatter, width="stretch", theme=None)
                with plot_right:
                    residual_df = pd.DataFrame({"Residual": actual - predicted})
                    residual = px.histogram(residual_df, x="Residual", nbins=30, title="Prediction error distribution", color_discrete_sequence=["#6b63dc"])
                    residual.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10), yaxis_title="Rows")
                    st.plotly_chart(residual, width="stretch", theme=None)
                residual_scatter_data = pd.DataFrame({"Predicted value": predicted, "Residual": actual - predicted, "Actual value": actual})
                residual_scatter = px.scatter(
                    residual_scatter_data,
                    x="Predicted value",
                    y="Residual",
                    color="Residual",
                    color_continuous_scale="RdYlBu_r",
                    title="Residuals vs predicted values",
                    hover_data={"Actual value": ":.3f", "Residual": ":.3f"},
                )
                residual_scatter.add_hline(y=0, line_dash="dash", line_color="#334155")
                residual_scatter.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                st.plotly_chart(residual_scatter, width="stretch", theme=None)
                st.caption("A random cloud around zero is generally a good sign. Curves or widening spread can point to patterns the model has not captured.")
                prediction_table = pd.DataFrame({"Actual": actual, "Predicted": predicted, "Error": actual - predicted})
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Accuracy", f"{selected_result['accuracy']:.3f}", help="Share of test rows classified correctly.")
                k2.metric("Precision (weighted)", f"{selected_result['precision']:.3f}", help="How often predicted labels are correct, weighted by class size.")
                k3.metric("Recall (weighted)", f"{selected_result['recall']:.3f}", help="How many true labels were found, weighted by class size.")
                k4.metric("F1 (weighted)", f"{selected_result['f1']:.3f}", help="Combined precision and recall, weighted by class size.")

                actual_labels = run["y_test_display"].astype(str).to_numpy()
                predicted_labels = np.array([run["class_names"][int(label)] for label in predicted])
                plot_left, plot_right = st.columns(2)
                with plot_left:
                    matrix = confusion_matrix(actual, predicted, labels=list(range(len(run["class_names"]))))
                    matrix_frame = pd.DataFrame(matrix, index=run["class_names"], columns=run["class_names"])
                    matrix_plot = px.imshow(matrix_frame, text_auto=True, aspect="auto", color_continuous_scale="Blues", title="Confusion matrix", labels={"x": "Predicted", "y": "Actual", "color": "Rows"})
                    matrix_plot.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                    st.plotly_chart(matrix_plot, width="stretch", theme=None)
                with plot_right:
                    class_order = run["class_names"]
                    actual_counts = pd.Series(actual_labels).value_counts().reindex(class_order, fill_value=0)
                    predicted_counts = pd.Series(predicted_labels).value_counts().reindex(class_order, fill_value=0)
                    class_counts = pd.DataFrame({"Class": class_order, "Actual": actual_counts.values, "Predicted": predicted_counts.values})
                    class_counts = class_counts.melt(id_vars="Class", var_name="Set", value_name="Rows")
                    class_plot = px.bar(class_counts, x="Class", y="Rows", color="Set", barmode="group", title="Actual vs predicted class counts", color_discrete_sequence=["#5369ec", "#42b7a5"])
                    class_plot.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
                    st.plotly_chart(class_plot, width="stretch", theme=None)
                class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
                    actual,
                    predicted,
                    labels=list(range(len(run["class_names"]))),
                    zero_division=0,
                )
                class_metrics = pd.DataFrame({
                    "Class": run["class_names"],
                    "Precision": class_precision,
                    "Recall": class_recall,
                    "F1 score": class_f1,
                }).melt(id_vars="Class", var_name="Measure", value_name="Score")
                class_metric_plot = px.bar(
                    class_metrics,
                    x="Class",
                    y="Score",
                    color="Measure",
                    barmode="group",
                    range_y=[0, 1],
                    title="Precision, recall, and F1 by class",
                    color_discrete_sequence=["#5369ec", "#42b7a5", "#f59e0b"],
                )
                class_metric_plot.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10), yaxis_title="Score")
                st.plotly_chart(class_metric_plot, width="stretch", theme=None)
                st.caption("Class-level scores show which labels are easier or harder for the model to identify.")
                prediction_table = pd.DataFrame({"Actual class": actual_labels, "Predicted class": predicted_labels, "Correct": actual_labels == predicted_labels})

            with st.expander("Inspect and download test predictions", expanded=False):
                table_data = prediction_table.round(4) if run["task"] == "Regression" else prediction_table
                st.dataframe(style_light_table(table_data), width="stretch", hide_index=True)
                st.download_button("⬇️ Download predictions CSV", prediction_table.to_csv(index=False).encode("utf-8"), "model_predictions.csv", "text/csv")

            st.markdown("#### Dataset after missing values handled")
            st.caption(f"Showing the selected model columns after applying your rules · {len(run['model_ready_dataset']):,} usable rows · target-missing and drop-rule rows are excluded.")
            st.dataframe(style_light_table(run["model_ready_dataset"].head(50)), width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download filled dataset CSV",
                run["model_ready_dataset"].to_csv(index=False).encode("utf-8"),
                "model_ready_dataset.csv",
                "text/csv",
            )
        else:
            st.error("None of the selected models trained successfully. Expand the error details above.")
    else:
        st.markdown("### Ready when you are")
        st.info("Choose Regression for a numeric target or Classification for category/text labels. Select features, then train one model or compare several. Demo datasets are available for both tasks.")

    st.caption("ModelLab · Supervised learning playground for regression and classification.")
