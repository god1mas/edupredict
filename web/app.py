"""EduPredict Streamlit academic analytics dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edupredict.integration import (  # noqa: E402
    Dataset1InferenceService,
    Dataset2InferenceService,
    validate_dataset1_raw_frame,
    validate_dataset2_raw_frame,
)


st.set_page_config(
    page_title="EduPredict",
    page_icon="EP",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root {
  color-scheme:light;
  --primary:#2563EB; --heading:#0F172A; --secondary:#64748B;
  --background:#F8FAFC; --surface:#FFFFFF; --border:#E2E8F0;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background:var(--background); color:var(--heading);
  font-family:Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
[data-testid="stHeader"] { background:rgba(248,250,252,.96); border-bottom:1px solid var(--border); }
[data-testid="stDecoration"] { display:none; }
[data-testid="stSidebar"] { background:var(--surface); border-right:1px solid var(--border); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.25rem; }
.block-container { max-width:1240px; padding:2rem 2.25rem 4rem; }
h1,h2,h3,h4,p,label,span { color:var(--heading); }
h1 { font-size:2rem !important; line-height:1.2 !important; letter-spacing:-.025em; }
h2 { font-size:1.45rem !important; } h3 { font-size:1.12rem !important; }
p, li, label, [data-testid="stCaptionContainer"] { line-height:1.55; }
[data-testid="stCaptionContainer"], .metric-note, .metric-label { color:var(--secondary) !important; }
.metric-card, .info-card {
  background:var(--surface); border:1px solid var(--border); border-radius:12px;
  padding:1rem 1.15rem; margin-bottom:0.75rem;
}
.metric-card { min-height:112px; }
.metric-label { color:var(--secondary); font-size:.82rem; font-weight:600; text-transform:uppercase; }
.metric-value { color:var(--heading); font-size:1.85rem; font-weight:700; margin:.25rem 0; }
.metric-note { color:var(--secondary); font-size:.78rem; }
div[data-testid="stMetric"] { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:.8rem; }
div[data-testid="stMetric"] label { color:var(--secondary) !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--heading); font-size:1.5rem; }
button[kind="primary"], [data-testid="stFormSubmitButton"] button { background:var(--primary); border-color:var(--primary); color:#fff; }
button, input, textarea, [data-baseweb="select"] > div { border-radius:9px !important; }
input, textarea, [data-baseweb="select"] > div, [data-baseweb="popover"], [role="listbox"] {
  background:var(--surface) !important; color:var(--heading) !important; border-color:var(--border) !important;
}
[role="option"], [data-baseweb="select"] span { color:var(--heading) !important; }
.stTabs [data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid var(--border); }
.stTabs [data-baseweb="tab"] { font-weight:600; color:var(--secondary); padding:.7rem .9rem; }
.stTabs [aria-selected="true"] { color:var(--primary) !important; }
[data-testid="stAlert"] { border-radius:10px; border:1px solid var(--border); }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--border); border-radius:10px; overflow:auto; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding:.62rem .7rem; border-radius:9px; border:1px solid transparent; cursor:pointer;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#EFF6FF; border-color:#BFDBFE; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#EFF6FF; border-color:#BFDBFE; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#1D4ED8 !important; font-weight:650; }
[data-testid="stSidebar"] [role="radiogroup"] [data-testid="stMarkdownContainer"] p { font-size:.92rem; }
.status-pill { display:inline-block; padding:.24rem .55rem; margin:.12rem .2rem .12rem 0; border-radius:999px;
  background:#ECFDF5; border:1px solid #A7F3D0; color:#166534; font-size:.75rem; font-weight:650; }
.prediction-result { background:#EFF6FF; border:1px solid #BFDBFE; border-radius:12px; padding:1rem 1.2rem; margin-top:.75rem; }
.prediction-result strong { display:block; color:#1D4ED8; font-size:2rem; line-height:1.2; margin:.2rem 0; }
@media (max-width: 768px) {
  .block-container { padding:1.25rem 1rem 3rem; }
  h1 { font-size:1.65rem !important; }
  .metric-card { min-height:auto; }
  [data-testid="stHorizontalBlock"] { gap:.65rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def load_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


@st.cache_data
def load_csv(relative_path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / relative_path)


@st.cache_data
def load_raw_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/raw/StudentPerformanceFactors.csv")


@st.cache_resource
def load_service(model_id: str) -> Dataset2InferenceService:
    return Dataset2InferenceService(model_id, ROOT)


def safe_image(relative_path: str, caption: str | None = None) -> None:
    path = ROOT / relative_path
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Visualization unavailable: {relative_path}")


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def pretty_name(value: str) -> str:
    labels = {
        "weighted_voting": "Weighted Voting", "linear_regression": "Linear Regression",
        "ridge_regression": "Ridge Regression", "knn": "KNN", "knn_regressor": "KNN",
        "svr": "SVR", "random_forest": "Random Forest", "xgboost": "XGBoost",
        "catboost": "CatBoost", "adaboost": "AdaBoost",
        "bagging_regressor": "Bagging Regressor", "full_features": "Full features",
        "selected_features": "Selected features",
    }
    return labels.get(str(value), str(value).replace("_", " ").title())


def prediction_result(target: str, value: float, model: str, dataset: str) -> None:
    st.markdown(
        f'<div class="prediction-result"><span>{dataset} · {model}</span>'
        f'<strong>{value:.2f}</strong><span>Predicted {target} · original target scale</span></div>',
        unsafe_allow_html=True,
    )


manifest = load_json("results/phase06/integration_manifest.json")
phase02 = load_json("results/metrics/phase02_eda.json")
phase02_preprocessing = load_json("results/metrics/phase02_preprocessing.json")
phase03_metrics = load_csv("results/metrics/phase03_model_metrics.csv")
phase05_metrics = load_csv("results/metrics/phase05_weighting_metrics.csv")
dataset1_metrics = load_csv("results/phase06/dataset1_reproduction/model_metrics.csv")


with st.sidebar:
    st.markdown("## EduPredict")
    st.caption("Academic performance analytics")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Dataset Explorer",
            "Model Comparison",
            "Model Modification",
            "Prediction",
            "Explainable AI",
            "About Research",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("RESEARCH STATUS")
    st.markdown('<span class="status-pill">Dataset 1 · integrated</span><br>'
                '<span class="status-pill">Dataset 2 · integrated</span>', unsafe_allow_html=True)


if page == "Overview":
    st.title("Academic performance analytics")
    st.caption("Measured model results, reproducible inference, and explainability across two student datasets")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total records", "16,607", "10,000 Dataset 1 + 6,607 Dataset 2")
    with c2:
        metric_card("Experiments", "40", "20 measured experiments per dataset")
    with c3:
        metric_card("Dataset 1 best R²", "0.9890", "Full-feature Linear Regression")
    with c4:
        metric_card("Dataset 2 best R²", "0.7580", "Full-feature SVR")

    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown("### What this project contributes")
        st.write(
            "EduPredict reproduces academic-performance regression experiments with saved splits, "
            "training-only preprocessing, raw-input inference pipelines, and measured SHAP/LIME outputs."
        )
        st.write(
            "Dataset 1 integrates Nabil's revised experiment outputs with validated local inference. Dataset 2 is Dimas's "
            "paper-replication workflow, including an additional training-only ensemble-weight study."
        )
    with right:
        st.markdown("### Weighting finding")
        st.markdown(
            '<div class="info-card"><b>Adaptive weighting reduced Dataset 2 RMSE by 6.24%</b><br>'
            'Original: 2.0273 · Adaptive: 1.9008<br><br>'
            '<span style="color:#64748B">The standalone SVR remains better at 1.8494 RMSE.</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Integration status")
    status1, status2 = st.columns(2)
    with status1:
        st.markdown(
            '<div class="info-card"><b>Dataset 2 — Integrated</b><br>'
            '6,607 records · 19 inputs · four registered inference models · SHAP and LIME.</div>',
            unsafe_allow_html=True,
        )
    with status2:
        st.markdown(
            '<div class="info-card"><b>Dataset 1 — Nabil output integrated</b><br>'
            '10,000 records · five inputs · twenty registered models · duplicate sensitivity and XAI.</div>',
            unsafe_allow_html=True,
        )


elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    dataset = st.segmented_control("Dataset", ["Dataset 2", "Dataset 1"], default="Dataset 2")
    if dataset == "Dataset 1":
        st.markdown('<div class="info-card"><b>Dataset 1 — output Nabil terintegrasi</b><br>'
                    'Data, eksperimen, dan visual penelitian Dataset 1.</div>', unsafe_allow_html=True)
        d1 = pd.read_csv(ROOT / manifest["datasets"]["dataset1"]["raw_csv"])
        st.caption("Student Performance Dataset · target: Performance Index")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(d1):,}")
        c2.metric("Input features", len(d1.columns) - 1)
        c3.metric("Missing cells", int(d1.isna().sum().sum()))
        c4.metric("Duplicate rows", int(d1.duplicated().sum()))
        tabs = st.tabs(["Preview", "Summary statistics", "Original EDA", "Data integrity"])
        with tabs[0]:
            st.dataframe(d1.head(20), use_container_width=True, hide_index=True)
        with tabs[1]:
            st.dataframe(d1.describe(include="all").transpose(), use_container_width=True)
        with tabs[2]:
            safe_image("results/phase06/nabil_original/figures/eda_distribusi_korelasi.png", "Original Dataset 1 EDA — output Nabil")
            st.caption("Visual original dari arsip output Dataset 1 Nabil.")
        with tabs[3]:
            st.warning("Dataset 1 retains 127 duplicate rows; 47 test rows are identical to training rows.")
    else:
        tabs = st.tabs(["Metadata", "Distributions", "Correlation", "Preprocessing"])
        with tabs[0]:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", "6,607")
            c2.metric("Input features", "19")
            c3.metric("Missing cells", "235")
            c4.metric("Duplicate rows", "0")
            summary = load_raw_dataset().describe(include="all").transpose()
            summary.index = summary.index.str.replace("_", " ")
            st.dataframe(summary, use_container_width=True)
            st.caption("The 101 target value was corrected to 100 after the fixed split.")
        with tabs[1]:
            col1, col2 = st.columns(2)
            with col1:
                safe_image("results/figures/02_numeric_distributions.png", "Numeric distributions")
            with col2:
                safe_image("results/figures/02_categorical_distributions.png", "Categorical distributions")
        with tabs[2]:
            safe_image("results/figures/02_numeric_correlation_heatmap.png", "Numeric correlation")
            st.dataframe(
                pd.DataFrame(phase02["numeric_pearson_with_target"], index=["Pearson r"]).transpose(),
                use_container_width=True,
            )
        with tabs[3]:
            st.markdown("#### Training-only preprocessing")
            st.write(
                "An 80/20 split is applied before fitting mean/mode imputation, ordinal encoding, "
                "and numeric standard scaling."
            )
            pre = pd.DataFrame(
                [
                    ["Numeric imputation", "Training mean", "6 features"],
                    ["Categorical imputation", "Training mode", "13 features"],
                    ["Categorical encoding", "Training-fitted ordinal encoding", "13 features"],
                    ["Numeric scaling", "Training-fitted StandardScaler", "6 features"],
                    ["Target correction", "One row: 101 → 100", "No test fitting"],
                ],
                columns=["Step", "Method", "Scope"],
            )
            st.dataframe(pre, use_container_width=True, hide_index=True)
            st.caption(f"Preprocessing verification: {phase02_preprocessing['status']}")


elif page == "Model Comparison":
    st.title("Model Comparison")
    comparison_dataset = st.segmented_control("Dataset", ["Dataset 2", "Dataset 1"], default="Dataset 2")
    if comparison_dataset == "Dataset 1":
        st.caption("Performance Index points · lower MAE/RMSE is better · higher R² is better")
        d1_view = dataset1_metrics.copy()
        d1_view["MAE"] = d1_view["mae"].map(lambda x: f"{x:.4f}")
        d1_view["RMSE"] = d1_view["rmse"].map(lambda x: f"{x:.4f}")
        d1_view["R²"] = d1_view["r2"].map(lambda x: f"{x:.4f}")
        d1_view["MAE_std"] = d1_view["mae_std"].map(lambda x: f"{x:.4f}")
        d1_view["RMSE_std"] = d1_view["rmse_std"].map(lambda x: f"{x:.4f}")
        d1_view["Scenario"] = d1_view["scenario"].map(pretty_name)
        d1_view["Model"] = d1_view["model"].map(pretty_name)
        st.markdown("#### Lowest RMSE models")
        st.bar_chart(d1_view.sort_values("rmse").set_index("Model")[["rmse"]].head(10), horizontal=True, color="#2563EB")
        st.markdown("#### All measured experiments")
        st.dataframe(d1_view[["Scenario", "Model", "MAE", "RMSE", "R²", "MAE_std", "RMSE_std"]], use_container_width=True, hide_index=True)
        st.caption("MAE and RMSE are Performance Index points. Standardized metrics are labeled separately.")
        st.markdown("#### Visual evaluation from Nabil's output")
        full, selected = st.tabs(["Full features", "Selected features"])
        with full:
            c1, c2 = st.columns(2)
            with c1:
                safe_image("results/phase06/nabil_original/figures/perbandingan_model_dataset1.png", "Model comparison — full features")
            with c2:
                safe_image("results/phase06/nabil_original/figures/actual_vs_predicted_dataset1.png", "Actual vs predicted — full features")
        with selected:
            c1, c2 = st.columns(2)
            with c1:
                safe_image("results/phase06/nabil_original/figures/perbandingan_model_dataset1_selected.png", "Model comparison — selected features")
            with c2:
                safe_image("results/phase06/nabil_original/figures/actual_vs_predicted_dataset1_selected.png", "Actual vs predicted — selected features")
        st.caption("Keempat grafik di atas berasal dari arsip output original Nabil.")
    else:
        st.caption("Exam Score points · lower MAE/RMSE is better · higher R² is better")
        tab1, tab2 = st.tabs(["Measured experiments", "Paper vs replication"])
        with tab1:
            view = phase03_metrics.copy()
            view["R²"] = view["r2"].map(lambda x: f"{x:.4f}")
            view["MAE"] = view["mae"].map(lambda x: f"{x:.4f}")
            view["RMSE"] = view["rmse"].map(lambda x: f"{x:.4f}")
            view["Scenario"] = view["scenario"].str.replace("_", " ").str.title()
            view["Model"] = view["model"].map(pretty_name)
            st.markdown("#### RMSE across measured experiments")
            chart = view.assign(Label=view["Scenario"] + " · " + view["Model"]).set_index("Label")[["rmse"]].sort_values("rmse")
            st.bar_chart(chart, horizontal=True, color="#2563EB")
            st.dataframe(
                view[["Scenario", "Model", "MAE", "RMSE", "R²", "feature_count"]].rename(columns={"feature_count": "Features"}),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("#### Negative R² is preserved")
            adaboost = view.query("model == 'adaboost'")
            st.dataframe(adaboost[["Scenario", "Model", "MAE", "RMSE", "R²"]], use_container_width=True, hide_index=True)
            st.caption("AdaBoost is a fixed, untuned default configuration and is not presented as a successful model.")
        with tab2:
            comparison = phase03_metrics[["scenario", "model", "mae", "rmse", "r2", "paper_mae", "paper_rmse", "paper_r2"]].copy()
            comparison["scenario"] = comparison["scenario"].map(pretty_name)
            comparison["model"] = comparison["model"].map(pretty_name)
            comparison.columns = ["Scenario", "Model", "Local MAE", "Local RMSE", "Local R²", "Paper MAE", "Paper RMSE", "Paper R²"]
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.caption("Paper values are external references under incompletely reported conditions, not measured local outcomes.")


elif page == "Model Modification":
    st.title("Model Modification")
    modification_dataset = st.segmented_control("Dataset", ["Dataset 2", "Dataset 1"], default="Dataset 2")
    if modification_dataset == "Dataset 1":
        st.caption("Dataset 1 voting replication · original 7:7:1:1:1 assumption")
        d1_voting = dataset1_metrics.query("model == 'weighted_voting'")
        d1_display = d1_voting.assign(
            Scenario=d1_voting["scenario"].map(pretty_name), Model="Weighted Voting"
        )
        st.dataframe(d1_display[["Scenario", "Model", "mae", "rmse", "r2"]].rename(
            columns={"mae": "MAE", "rmse": "RMSE", "r2": "R²"}), use_container_width=True, hide_index=True)
        st.write("Full features use LR, Ridge, CatBoost, XGBoost, SVR. Selected features use LR, Ridge, CatBoost, XGBoost, Random Forest.")
        st.info("Dataset 1 has no equal-weight or adaptive-weight experiment. Its weights are not fit to test data.")
    else:
        st.caption("Full-feature Dataset 2 weighting comparison")
        c1, c2, c3 = st.columns(3)
        c1.metric("Original weights", "7:7:1:1:1", "Normalized paper-inspired")
        c2.metric("Equal weights", "1:1:1:1:1", "Balanced members")
        c3.metric("Adaptive weights", "Inverse OOF RMSE", "Training-only estimation")
        strategies = phase05_metrics.query("comparison_type == 'weighting_strategy'").copy()
        strategies["Strategy"] = strategies["name"].map({"original": "Original", "equal": "Equal", "adaptive_inverse_oof_rmse": "Adaptive"})
        st.dataframe(strategies[["Strategy", "mae", "rmse", "r2", "training_seconds"]].rename(
            columns={"mae": "MAE", "rmse": "RMSE", "r2": "R²", "training_seconds": "Training seconds"}),
            use_container_width=True, hide_index=True)
        st.markdown("#### Relative improvement against the original ensemble")
        improvements = strategies.copy()
        st.dataframe(
            improvements[
                ["Strategy", "mae", "rmse", "r2", "mae_improvement_pct_vs_original",
                 "rmse_improvement_pct_vs_original", "r2_improvement_abs_vs_original"]
            ],
            use_container_width=True,
            hide_index=True,
        )
        safe_image("results/figures/05_weighting_comparison.png", "Weighting strategy comparison")
        weights = pd.DataFrame(manifest["weighting"], index=["Linear", "Ridge", "CatBoost", "XGBoost", "SVR"])
        weights.columns = ["Original", "Equal", "Adaptive"]
        st.markdown("#### Normalized weight distribution")
        st.bar_chart(weights, color=["#94A3B8", "#60A5FA", "#2563EB"])
        st.info("Adaptive weighting improves the original ensemble, while standalone SVR remains better. The test set was already observed in Phase 03, so this is repeated test analysis.")


elif page == "Prediction":
    st.title("Prediction")
    st.caption("Validated raw-input inference using saved models for the selected dataset")

    dataset_choice = st.segmented_control("Dataset", ["Dataset 2", "Dataset 1"], default="Dataset 2")
    if dataset_choice == "Dataset 1":
        scenario_label = st.selectbox("Feature scenario", ["Full features", "Selected features"])
        scenario = "full_features" if scenario_label == "Full features" else "selected_features"
        model_name = st.selectbox(
            "Model",
            ["Weighted Voting", "Linear Regression", "Ridge Regression", "KNN", "SVR",
             "Random Forest", "XGBoost", "CatBoost", "AdaBoost", "Bagging Regressor"],
        )
        model_slug = {
            "Weighted Voting": "weighted_voting", "Linear Regression": "linear_regression",
            "Ridge Regression": "ridge_regression", "KNN": "knn", "SVR": "svr",
            "Random Forest": "random_forest", "XGBoost": "xgboost", "CatBoost": "catboost",
            "AdaBoost": "adaboost", "Bagging Regressor": "bagging_regressor",
        }[model_name]
        with st.form("dataset1_prediction_form"):
            c1, c2, c3 = st.columns(3)
            hours = c1.number_input("Hours studied per day", 0.0, 10.0, 5.0, 1.0)
            previous = c2.number_input("Previous score (points)", 40.0, 99.0, 70.0, 1.0)
            sleep = c3.number_input("Sleep per night (hours)", 4.0, 9.0, 7.0, 1.0)
            c4, c5 = st.columns(2)
            papers = c4.number_input("Practice papers completed", 0.0, 10.0, 5.0, 1.0)
            extracurricular = c5.selectbox("Extracurricular Activities", ["No", "Yes"], index=1)
            submitted1 = st.form_submit_button("Predict Performance Index", type="primary")
        if submitted1:
            frame = pd.DataFrame([{
                "Hours Studied": hours,
                "Previous Scores": previous,
                "Sleep Hours": sleep,
                "Sample Question Papers Practiced": papers,
                "Extracurricular Activities": extracurricular,
            }])
            try:
                validate_dataset1_raw_frame(frame)
                service = Dataset1InferenceService(f"dataset1_{scenario}_{model_slug}", ROOT)
                result = service.predict(frame)
                prediction_result("Performance Index", float(result.iloc[0]), model_name, "Dataset 1")
                st.caption("Local reproduction · Performance Index scale 0–100")
            except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                st.error(f"Prediction rejected: {exc}")
    else:
        model_labels = {
            "Original Weighted Voting": "dataset2_original_weighted_voting",
            "Equal Weighted Voting": "dataset2_equal_weighted_voting",
            "Adaptive Weighted Voting": "dataset2_adaptive_weighted_voting",
            "SVR": "dataset2_svr",
        }
        model_label = st.selectbox("Model", list(model_labels))

        raw = load_raw_dataset()
        numeric_defaults = {
            "Hours_Studied": 20, "Attendance": 80, "Sleep_Hours": 7,
            "Previous_Scores": 75, "Tutoring_Sessions": 1, "Physical_Activity": 3,
        }
        categorical_defaults = {
            "Parental_Involvement": "Medium", "Access_to_Resources": "Medium",
            "Extracurricular_Activities": "Yes", "Motivation_Level": "Medium",
            "Internet_Access": "Yes", "Family_Income": "Medium",
            "Teacher_Quality": "Medium", "School_Type": "Public",
            "Peer_Influence": "Neutral", "Learning_Disabilities": "No",
            "Parental_Education_Level": "High School", "Distance_from_Home": "Near",
            "Gender": "Male",
        }

        with st.form("prediction_form"):
            st.markdown("#### Study and academic inputs")
            numeric = {}
            c1, c2, c3 = st.columns(3)
            columns = [c1, c2, c3]
            specs = [
                ("Hours_Studied", "Hours studied per week", 1.0, 44.0),
                ("Attendance", "Attendance (%)", 60.0, 100.0),
                ("Sleep_Hours", "Sleep per night (hours)", 4.0, 10.0),
                ("Previous_Scores", "Previous score (points)", 50.0, 100.0),
                ("Tutoring_Sessions", "Tutoring sessions", 0.0, 8.0),
                ("Physical_Activity", "Physical activity (hours/week)", 0.0, 6.0),
            ]
            for index, (name, label, minimum, maximum) in enumerate(specs):
                numeric[name] = columns[index % 3].number_input(
                    label, min_value=float(minimum), max_value=float(maximum),
                    value=float(numeric_defaults[name]), step=1.0,
                )

            st.markdown("#### Student context")
            categorical = {}
            schema = json.loads((ROOT / "data/processed/dataset2_feature_schema.json").read_text())
            cat_specs = [item for item in schema["features"] if item["type"] == "categorical"]
            cat_columns = st.columns(3)
            for index, item in enumerate(cat_specs):
                name = item["name"]
                categorical[name] = cat_columns[index % 3].selectbox(
                    name.replace("_", " "),
                    item["allowed_values"],
                    index=item["allowed_values"].index(categorical_defaults[name]),
                )
            submitted = st.form_submit_button("Predict Exam Score", type="primary")

        if submitted:
            payload = {**numeric, **categorical}
            frame = pd.DataFrame([payload])
            try:
                validated = validate_dataset2_raw_frame(frame)
                service = load_service(model_labels[model_label])
                result = service.predict(validated)
                prediction_result("Exam Score", float(result.iloc[0]), model_label, "Dataset 2")
                st.warning("This estimate describes model behavior and is not a guaranteed academic outcome.")
            except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                st.error(f"Prediction rejected: {exc}")


elif page == "Explainable AI":
    st.title("Explainable AI")
    xai_dataset = st.segmented_control("Dataset", ["Dataset 2", "Dataset 1"], default="Dataset 2")
    if xai_dataset == "Dataset 1":
        st.caption("Dataset 1 · Weighted Voting · SHAP dan LIME dari output Nabil serta ekspor terintegrasi")
        scenario = st.segmented_control("Feature scenario", ["Full features", "Selected features"], default="Full features")
        suffix = "full_features" if scenario == "Full features" else "selected_features"
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset", "Dataset 1")
        c2.metric("Explained model", f"{scenario} voting")
        c3.metric("Explanation", "SHAP + LIME")
        st.markdown("#### SHAP feature ranking")
        shap_rank = load_csv(f"results/phase06/dataset1_reproduction/shap_{suffix}.csv")
        st.dataframe(shap_rank, use_container_width=True, hide_index=True)
        st.markdown("#### LIME terms")
        lime_details = load_json(f"results/phase06/dataset1_reproduction/lime_{suffix}.json")
        st.dataframe(pd.DataFrame(lime_details["terms"], columns=["Feature", "Contribution"]), use_container_width=True, hide_index=True)
        st.metric("Local surrogate fidelity R²", f"{lime_details['lime_fidelity_r2']:.4f}")
        st.caption(f"Explained model: {lime_details['explained_model']}")
        st.warning("Low-fidelity local approximation; SHAP and LIME describe fitted model behavior, not causality.")
        st.markdown("#### Original XAI visualizations from Nabil")
        image_suffix = "" if suffix == "full_features" else "_selected"
        c1, c2 = st.columns(2)
        with c1:
            safe_image(f"results/phase06/nabil_original/figures/shap_summary_dataset1{image_suffix}.png", f"SHAP summary — {scenario.lower()}")
            safe_image(f"results/phase06/nabil_original/figures/shap_bar_dataset1{image_suffix}.png", f"SHAP importance — {scenario.lower()}")
        with c2:
            safe_image(f"results/phase06/nabil_original/figures/shap_waterfall_sampel0_dataset1{image_suffix}.png", f"SHAP waterfall — {scenario.lower()}")
            safe_image(f"results/phase06/nabil_original/figures/lime_sampel0_dataset1{image_suffix}.png", f"LIME sample 0 — {scenario.lower()}")
        st.caption("Visual pada bagian ini berasal dari arsip output original Nabil.")
    else:
        st.caption("Dataset 2 · full-feature original Weighted Voting · contributions measured in Exam Score points")
        c1, c2, c3 = st.columns(3)
        c1.metric("Explained samples", "20 test rows")
        c2.metric("SHAP background", "30 train rows")
        c3.metric("LIME fidelity R²", "0.0892")
        tab1, tab2 = st.tabs(["SHAP", "LIME"])
        with tab1:
            shap_rank = load_csv("results/experiments/phase04/shap_feature_importance.csv")
            c1, c2 = st.columns([0.42, 0.58])
            with c1:
                st.markdown("#### Mean absolute SHAP ranking")
                st.dataframe(shap_rank, use_container_width=True, hide_index=True)
            with c2:
                safe_image("results/figures/04_shap_feature_importance.png", "SHAP feature importance")
            safe_image("results/figures/04_shap_beeswarm.png", "SHAP beeswarm")
            safe_image("results/figures/04_shap_waterfall_sample.png", "Local SHAP waterfall")
            st.info("SHAP uses 20 test rows with 30 training background rows and 200 samples per row.")
        with tab2:
            lime = load_csv("results/experiments/phase04/lime_local_explanation.csv")
            st.markdown("#### Local explanation — original CSV row 743")
            st.dataframe(lime, use_container_width=True, hide_index=True)
            st.metric("Local surrogate fidelity R²", "0.0892")
            st.warning("Low fidelity: this approximation is not a reliable feature decomposition.")
            safe_image("results/figures/04_lime_local_explanation.png", "LIME local explanation")


else:
    st.title("About Research")
    st.caption("Research provenance, methodology, team responsibilities, and known limitations")
    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown("### Methodology")
        st.write(
            "The project follows a leakage-safe protocol: fixed split, training-only preprocessing, "
            "20 Phase 03 model experiments, bounded XAI, and training-only weighting estimation."
        )
        st.markdown("**Reference paper**")
        st.markdown("Ahmed et al. (2025), *Scientific Reports* · [DOI 10.1038/s41598-025-12353-4](https://doi.org/10.1038/s41598-025-12353-4)")
        st.markdown("**Dataset sources**")
        st.markdown(
            "- Dataset 1: [Student Performance — Kaggle](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression)\n"
            "- Dataset 2: [Student Performance Factors — Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)"
        )
    with right:
        st.markdown("### Project status")
        st.markdown(
            '<div class="info-card"><b>Phase 01–07:</b> Functional PASS<br>'
            '<b>Phase 08:</b> UI/UX remediation<br><b>Manifest:</b> PASS</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Team")
        st.write("**Nabil** — Dataset 1 source work and revised experiment resources.")
        st.write("**Dimas** — Dataset 2 replication, model evaluation, explainability, and weighting study.")
        st.caption("Visual penelitian Dataset 1 berasal dari arsip original Nabil. Pipeline inference website divalidasi dan diserialisasi di environment proyek agar dapat dijalankan secara konsisten.")

    st.markdown("### Limitations")
    for limitation in manifest["limitations"]:
        st.markdown(f"- {limitation}")
