"""Interactive, one-page regression model lab."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.datasets import make_regression


st.set_page_config(page_title="ModelLab | Regression Studio", page_icon="✳️", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    .stApp { background: #f4f7fb; color: #15223a; }
    [data-testid="stMain"] { color: #15223a !important; }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
    [data-testid="stMain"] p, [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] { color: #23324a !important; }
    [data-testid="stMain"] .hero h1 { color: #ffffff !important; }
    [data-testid="stMain"] .hero p { color: #e4ebff !important; }
    [data-testid="stMain"] .hero .eyebrow { color: #c7d2fe !important; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.025em; }
    [data-testid="stSidebar"] { background: #111c32; }
    [data-testid="stSidebar"] * { color: #edf3ff; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stMain"] [data-baseweb="select"] > div { background: #fff !important; border-color: #cbd5e1 !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stMain"] [data-baseweb="select"] * { color: #17243b !important; }
    [data-testid="stSidebar"] input, [data-testid="stMain"] input { color: #17243b !important; }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] div[data-baseweb="input"] { background: #fff !important; border-color: #cbd5e1 !important; }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] input { background: #fff !important; color: #17243b !important; }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button { background: #f8fafc !important; color: #17243b !important; border-color: #cbd5e1 !important; }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button,
    [data-testid="stSidebar"] [data-testid="stNumberInput"] button * { color: #17243b !important; fill: #17243b !important; stroke: #17243b !important; opacity: 1 !important; }
    [data-testid="stSidebar"] [data-baseweb="tag"] { background: #5369ec !important; }
    [data-testid="stSidebar"] [data-baseweb="tag"] * { color: #fff !important; }
    .hero { padding: 1.7rem 2rem; border-radius: 22px; margin: .4rem 0 1.4rem;
      background: radial-gradient(circle at 85% 15%, #5468e8 0, transparent 34%), linear-gradient(120deg,#111c32,#263d66 72%,#344c80);
      color: #fff; box-shadow: 0 14px 35px rgba(27,45,83,.18); }
    .hero h1 { color: #fff; font-size: 2.3rem; margin: 0 0 .3rem; }
    .hero p { color: #d6e2ff; margin: 0; font-size: 1rem; }
    .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; color: #b7c8ff; margin-bottom: .5rem; }
    div[data-testid="stMetric"] { background: #fff; border: 1px solid #e5eaf3; padding: 1rem 1.1rem; border-radius: 16px; box-shadow: 0 4px 14px rgba(22,43,76,.04); }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #17243b !important; }
    [data-testid="stMetricLabel"] { color: #5a6a82 !important; }
    div.stButton > button[kind="primary"] { border: 0; border-radius: 12px; background: linear-gradient(110deg,#5369ec,#7958d8); font-weight: 700; min-height: 2.8rem; }
    div.stButton > button { border-radius: 11px; }
    [data-testid="stExpander"] { border: 1px solid #e3e9f2; border-radius: 14px; background: #fff; }
    [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #23324a !important; }
    [data-testid="stMain"] [data-testid="stExpander"] details > summary { background: #edf2fa !important; color: #17243b !important; }
    [data-testid="stMain"] [data-testid="stExpander"] details > summary * { color: #17243b !important; fill: #17243b !important; }
    [data-testid="stMain"] [data-testid="stDownloadButton"] button { background: #5369ec !important; border: 0 !important; color: #fff !important; }
    [data-testid="stMain"] [data-testid="stDownloadButton"] button * { color: #fff !important; fill: #fff !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] { background: #1b2b45 !important; border-color: #344664 !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #edf3ff !important; }
    .small-note { color: #65738a; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_NAMES = [
    "Linear Regression", "Polynomial Regression", "Ridge Regression", "Lasso Regression",
    "SGD Regressor", "Decision Tree Regressor", "Random Forest Regressor",
    "Support Vector Regression (SVR)", "K-Nearest Neighbors Regressor",
]

st.markdown(
    '<div class="hero"><div class="eyebrow">Interactive machine learning workspace</div>'
    '<h1>ModelLab</h1><p>Shape your dataset, choose a regression model, and understand its predictions.</p></div>',
    unsafe_allow_html=True,
)


def make_demo_data(kind: str, rows: int, noise: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X, _ = make_regression(n_samples=rows, n_features=5, n_informative=5, noise=noise, random_state=seed)
    if kind == "Nonlinear demo":
        target = 7 * X[:, 0] ** 2 - 4 * X[:, 1] + 2.5 * X[:, 2] * X[:, 3] + rng.normal(0, noise, rows)
    else:
        target = 8 * X[:, 0] - 5 * X[:, 1] + 3 * X[:, 2] + rng.normal(0, noise, rows)
    frame = pd.DataFrame(X, columns=["feature_1", "feature_2", "feature_3", "feature_4", "feature_5"])
    frame["target"] = target
    frame["segment"] = rng.choice(["A", "B", "C"], size=rows)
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


def make_model(name: str, params: dict, seed: int, train_rows: int):
    depth = params.get("max_depth") or None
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
    elif name == "Support Vector Regression (SVR)":
        estimator = SVR(C=params.get("C", 1.0), kernel=params.get("kernel", "rbf"), epsilon=params.get("epsilon", 0.1))
    elif name == "K-Nearest Neighbors Regressor":
        estimator = KNeighborsRegressor(n_neighbors=min(params.get("n_neighbors", 5), max(1, train_rows - 1)), weights=params.get("weights", "distance"))
    else:
        raise ValueError(f"Unknown model: {name}")
    return estimator


def build_pipeline(name: str, X: pd.DataFrame, params: dict, seed: int, train_rows: int, imputation_settings: dict):
    numeric = [column for column in X.columns if pd.api.types.is_numeric_dtype(X[column]) and not pd.api.types.is_bool_dtype(X[column])]
    categorical = [column for column in X.columns if column not in numeric]
    if not numeric and not categorical:
        raise ValueError("Select at least one feature column.")
    if name == "Polynomial Regression" and not numeric:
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
        if name == "Polynomial Regression":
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
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), [column]))
        transforms.append(("categorical", ColumnTransformer(categorical_transforms, remainder="drop"), categorical))
    prep = ColumnTransformer(transforms, remainder="drop")
    return Pipeline([("preprocess", prep), ("model", make_model(name, params, seed, train_rows))])


def model_settings(name: str, compare_mode: bool = False) -> dict:
    params = {}
    with st.expander("⚙️ Customize model settings", expanded=not compare_mode):
        st.caption("These settings apply to the selected model. Compare mode uses sensible defaults for the other models.")
        if name == "Polynomial Regression":
            params["degree"] = st.slider("Polynomial degree", 2, 4, 2, help="Higher degrees can fit more complex curves, but can overfit.")
        elif name in ("Ridge Regression", "Lasso Regression"):
            params["alpha"] = st.number_input("Regularization strength (alpha)", min_value=0.0001, value=1.0 if name.startswith("Ridge") else 0.1, step=0.1, format="%.4f")
        elif name == "SGD Regressor":
            params["alpha"] = st.number_input("Regularization (alpha)", min_value=0.000001, value=0.0001, format="%.6f")
            params["max_iter"] = st.slider("Maximum training iterations", 1000, 20000, 5000, step=1000)
        elif name in ("Decision Tree Regressor", "Random Forest Regressor"):
            params["max_depth"] = st.slider("Maximum tree depth (0 = unlimited)", 0, 30, 0)
            if name == "Random Forest Regressor":
                params["n_estimators"] = st.slider("Number of trees", 50, 500, 150, step=50)
            params["min_samples_leaf"] = st.slider("Minimum samples per leaf", 1, 10, 1)
        elif name == "Support Vector Regression (SVR)":
            params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly"], help="RBF is a flexible default; linear is faster for large data.")
            params["C"] = st.number_input("C (fit vs. smoothness)", min_value=0.01, value=1.0, step=0.5)
            params["epsilon"] = st.number_input("Epsilon", min_value=0.0, value=0.1, step=0.05)
        elif name == "K-Nearest Neighbors Regressor":
            params["n_neighbors"] = st.slider("Number of neighbors", 1, 25, 5)
            params["weights"] = st.selectbox("Neighbor weighting", ["distance", "uniform"])
        else:
            st.markdown('<span class="small-note">This model has no extra settings in this version.</span>', unsafe_allow_html=True)
    return params


with st.sidebar:
    st.markdown("### 01 · Your data")
    source = st.radio("Data source", ["Try a demo", "Upload CSV"], horizontal=True)
    if source == "Try a demo":
        demo_kind = st.selectbox("Demo pattern", ["Nonlinear demo", "Linear demo"], help="The nonlinear example makes Polynomial Regression easier to explore.")
        demo_rows = st.slider("Demo rows", 100, 2000, 600, step=100)
        demo_noise = st.slider("Demo noise", 0.0, 30.0, 8.0, step=1.0)
        uploaded_file = None
    else:
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        st.caption("Your data is used in this session and is not saved by the app.")
    st.divider()
    st.markdown("### 02 · Prediction setup")

if source == "Try a demo":
    data = make_demo_data(demo_kind, demo_rows, demo_noise, 42)
elif uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
else:
    st.info("👈 Choose the demo dataset or upload a CSV in the sidebar to get started.")
    st.stop()

for column in data.columns:
    if pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column]):
        data[column] = data[column].replace([np.inf, -np.inf], np.nan)

if data.empty or len(data.columns) < 2:
    st.error("Use a CSV with at least two columns and one data row.")
    st.stop()

with st.sidebar:
    target = st.selectbox("Target · what should the model predict?", list(data.columns), index=list(data.columns).index("target") if "target" in data.columns else len(data.columns) - 1)
    feature_options = [col for col in data.columns if col != target]
    features = st.multiselect("Features · information used to predict", feature_options, default=feature_options)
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
        algorithm = st.selectbox("Algorithm", MODEL_NAMES)
        params = model_settings(algorithm)
        models_to_train = [algorithm]
    else:
        compare_defaults = ["Linear Regression", "Polynomial Regression", "Ridge Regression", "Random Forest Regressor", "Support Vector Regression (SVR)"]
        models_to_train = st.multiselect("Models to compare", MODEL_NAMES, default=compare_defaults)
        algorithm = st.selectbox("Customize this model", models_to_train or MODEL_NAMES)
        params = model_settings(algorithm, compare_mode=True)
    test_fraction = st.slider("Test set size", 10, 40, 20, 5, format="%d%%") / 100
    random_seed = st.number_input("Random seed", min_value=0, max_value=100000, value=42)
    train_button = st.button(
        "🚀 Train and explore",
        type="primary",
        use_container_width=True,
        disabled=(mode == "Compare models" and not models_to_train),
    )

st.markdown("### Your dataset")
sample_rows, sample_cols, missing_cells, numeric_cols = st.columns(4)
sample_rows.metric("Rows", f"{len(data):,}")
sample_cols.metric("Columns", f"{len(data.columns):,}")
missing_cells.metric("Missing cells", f"{int(data.isna().sum().sum()):,}", help="The missing-value panel in the sidebar lets you choose how selected feature columns are handled.")
numeric_cols.metric("Numeric columns", f"{len(data.select_dtypes(include=np.number).columns):,}")
with st.expander("Preview dataset", expanded=False):
    st.dataframe(style_light_table(data.head(12)), use_container_width=True, hide_index=True)
    missing_profile = data.isna().sum().rename("Missing cells").rename_axis("Column").reset_index()
    missing_profile = missing_profile[missing_profile["Missing cells"] > 0]
    if not missing_profile.empty:
        st.markdown("**Missing values by column**")
        st.dataframe(style_light_table(missing_profile), use_container_width=True, hide_index=True)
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
    st.dataframe(style_light_table(pd.DataFrame(column_overview)), use_container_width=True, hide_index=True)

if not features:
    st.warning("Select at least one feature in the sidebar.")
    st.stop()
target_values = pd.to_numeric(data[target], errors="coerce")
if target_values.notna().sum() < 5:
    st.warning("The target column needs at least five numeric values for regression.")
    st.stop()

if train_button:
    working = data[features].copy()
    target_series = target_values.replace([np.inf, -np.inf], np.nan)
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
    y = target_series.loc[valid_rows]
    numeric_inputs = [column for column in X.columns if pd.api.types.is_numeric_dtype(X[column]) and not pd.api.types.is_bool_dtype(X[column])]
    if len(numeric_inputs):
        X[numeric_inputs] = X[numeric_inputs].replace([np.inf, -np.inf], np.nan)
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_fraction, random_state=int(random_seed))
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
    model_ready_dataset[target] = y
    model_ready_dataset = model_ready_dataset.reset_index(drop=True)

    run_results = {}
    progress = st.progress(0, text="Preparing model run…")
    total = len(models_to_train)
    for index, name in enumerate(models_to_train):
        try:
            active_params = params if name == algorithm else {}
            pipeline = build_pipeline(name, X_train, active_params, int(random_seed), len(X_train), imputation_settings)
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            run_results[name] = {
                "pipeline": pipeline,
                "predictions": np.asarray(pred),
                "r2": float(r2_score(y_test, pred)) if len(y_test) > 1 else np.nan,
                "mae": float(mean_absolute_error(y_test, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            }
        except Exception as exc:
            run_results[name] = {"error": str(exc)}
        progress.progress((index + 1) / max(total, 1), text=f"Training {name} · {index + 1} of {total}")
    progress.empty()
    st.session_state["model_lab_run"] = {
        "results": run_results,
        "y_test": y_test.reset_index(drop=True),
        "mode": mode,
        "target": target,
        "rows": len(X_train),
        "test_rows": len(X_test),
        "models": models_to_train,
        "handling_report": handling_report,
        "model_ready_dataset": model_ready_dataset,
    }

run = st.session_state.get("model_lab_run")
if run:
    st.markdown("### Results studio")
    with st.expander("Missing values handled for this run", expanded=bool(run.get("handling_report"))):
        if run.get("handling_report"):
            st.dataframe(style_light_table(pd.DataFrame(run["handling_report"])), use_container_width=True, hide_index=True)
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
        summary = pd.DataFrame([{"Model": name, "R²": result["r2"], "MAE": result["mae"], "RMSE": result["rmse"]} for name, result in valid_results.items()])
        if len(summary) > 1:
            st.markdown("#### Compare performance")
            better_metric = st.selectbox("Rank models by", ["R²", "MAE", "RMSE"], help="R² is better when higher; error metrics are better when lower.")
            ascending = better_metric != "R²"
            ordered = summary.sort_values(better_metric, ascending=ascending)
            styled_ordered = style_light_table(ordered).format({"R²": "{:.3f}", "MAE": "{:.3f}", "RMSE": "{:.3f}"})
            st.dataframe(styled_ordered, use_container_width=True, hide_index=True)
            bar = px.bar(ordered, x="Model", y=better_metric, color="Model", title=f"Models ranked by {better_metric}", text_auto=".3f", color_discrete_sequence=px.colors.qualitative.Bold)
            bar.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), showlegend=False, plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(bar, use_container_width=True, theme=None)

        display_model = st.selectbox("Explore predictions for", list(valid_results.keys()), index=0, key="display_model")
        selected_result = valid_results[display_model]
        actual = run["y_test"].to_numpy()
        predicted = selected_result["predictions"]
        st.caption(f"{display_model} · trained on {run['rows']:,} rows · evaluated on {run['test_rows']:,} unseen rows")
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
            st.plotly_chart(scatter, use_container_width=True, theme=None)
        with plot_right:
            residual_df = pd.DataFrame({"Residual": actual - predicted})
            residual = px.histogram(residual_df, x="Residual", nbins=30, title="Prediction error distribution", color_discrete_sequence=["#6b63dc"])
            residual.update_layout(template="plotly_white", font=dict(color="#25334a", family="DM Sans"), title_font=dict(color="#17243b"), plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=60, b=10), yaxis_title="Rows")
            st.plotly_chart(residual, use_container_width=True, theme=None)

        with st.expander("Inspect and download test predictions", expanded=False):
            prediction_table = pd.DataFrame({"Actual": actual, "Predicted": predicted, "Error": actual - predicted})
            st.dataframe(style_light_table(prediction_table.round(4)), use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download predictions CSV", prediction_table.to_csv(index=False).encode("utf-8"), "model_predictions.csv", "text/csv")

        st.markdown("#### Dataset after missing values handled")
        st.caption(f"Showing the selected model columns after applying your rules · {len(run['model_ready_dataset']):,} usable rows · target-missing and drop-rule rows are excluded.")
        st.dataframe(style_light_table(run["model_ready_dataset"].head(50)), use_container_width=True, hide_index=True)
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
    st.info("Choose your target and features in the sidebar, then train one model or compare several. Try the nonlinear demo to see when polynomial features help.")

st.divider()
st.caption("ModelLab · Logistic Regression is a classification algorithm, so this workspace focuses on regression models.")
