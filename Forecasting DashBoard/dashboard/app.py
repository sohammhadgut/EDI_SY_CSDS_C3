"""
dashboard/app.py

Implements the "Interactive Dashboard (Streamlit)" block from the system
diagram, and is also the front-end for the "Validation & Comparison" block
(predicted vs actual, fixed vs tracked).

Run from the project root with:
    streamlit run dashboard/app.py

Requires that you've already run, in order:
    python src/01_preprocess_and_split.py
    python src/02_train_random_forest.py
    python src/03_train_xgboost.py
    python src/05_alert_recommendation_engine.py
    python src/06_hardware_validation.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make src/ importable regardless of where `streamlit run` is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from common import DATA_DIR, MODEL_DIR, OUTPUT_DIR, TARGET, FEATURES  # noqa: E402

st.set_page_config(page_title="Smart Solar Forecast & Monitoring", layout="wide")


# ---------------------------------------------------------------------------
# Cached loaders - these run once per session, not on every widget interaction
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    path = MODEL_DIR / "xgboost.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_test_set():
    path = DATA_DIR / "test.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Time"])


@st.cache_data
def load_alerts():
    path = OUTPUT_DIR / "alerts_daily.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    return df


@st.cache_data
def load_hardware():
    path = OUTPUT_DIR / "hardware_fixed_vs_tracked.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data
def load_metrics_summary():
    path = OUTPUT_DIR / "metrics_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def missing_pipeline_step_notice(what: str, script: str):
    st.warning(
        f"**{what} not found.** Run `python {script}` from the project "
        f"root first, then reload this dashboard."
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Smart Solar Monitoring")
page = st.sidebar.radio(
    "View",
    ["Forecast Dashboard", "Alerts & Recommendations", "Validation & Comparison"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "AI-Based Smart Solar Energy Prediction & Monitoring System — "
    "Software Module"
)


# ---------------------------------------------------------------------------
# Page 1: Forecast Dashboard
# ---------------------------------------------------------------------------
if page == "Forecast Dashboard":
    st.title("Forecast Dashboard")
    st.caption("Predicted vs actual generation, by station and date range.")

    model = load_model()
    test = load_test_set()

    if model is None:
        missing_pipeline_step_notice("Trained XGBoost model", "src/03_train_xgboost.py")
        st.stop()
    if test is None:
        missing_pipeline_step_notice("Test dataset", "src/01_preprocess_and_split.py")
        st.stop()

    test = test.copy()
    test["y_pred"] = model.predict(test[FEATURES])

    stations = sorted(test["station_id"].unique())
    col1, col2 = st.columns([2, 3])
    with col1:
        station = st.selectbox("Station", stations)
    with col2:
        min_date, max_date = test["Time"].min().date(), test["Time"].max().date()
        date_range = st.slider(
            "Date range", min_value=min_date, max_value=max_date,
            value=(min_date, min(max_date, min_date + pd.Timedelta(days=14))),
        )

    mask = (
        (test["station_id"] == station)
        & (test["Time"].dt.date >= date_range[0])
        & (test["Time"].dt.date <= date_range[1])
    )
    view = test.loc[mask].sort_values("Time")

    if view.empty:
        st.info("No data in this date range for the selected station.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Total predicted (kWh)", f"{view['y_pred'].sum():,.1f}")
        k2.metric("Total actual (kWh)", f"{view[TARGET].sum():,.1f}")
        mae = np.mean(np.abs(view[TARGET] - view["y_pred"]))
        k3.metric("Mean abs. error (kWh/hr)", f"{mae:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view["Time"], y=view[TARGET],
                                  name="Actual", line=dict(color="#2E86AB")))
        fig.add_trace(go.Scatter(x=view["Time"], y=view["y_pred"],
                                  name="Predicted", line=dict(color="#F26419", dash="dot")))
        fig.update_layout(
            title=f"Hourly generation — {station}",
            xaxis_title="Time", yaxis_title="Generation (kWh)",
            legend=dict(orientation="h", y=1.1), height=450,
        )
        st.plotly_chart(fig, width='stretch')

        st.caption(
            "Note: this XGBoost model has R² ≈ 0.77 on the validation set. "
            "Treat hourly forecasts as directional guidance, not exact "
            "readings — see the Validation & Comparison tab for the full "
            "accuracy picture."
        )


# ---------------------------------------------------------------------------
# Page 2: Alerts & Recommendations
# ---------------------------------------------------------------------------
elif page == "Alerts & Recommendations":
    st.title("Rule-Based Alert & Recommendation Engine")
    st.caption(
        "Daily-aggregated, bias-corrected comparison of actual vs predicted "
        "generation. Thresholds are calibrated from the validation set's "
        "own error distribution, and a station only becomes ACTIONABLE "
        "after 2+ consecutive flagged days (see src/05_... for why)."
    )

    alerts = load_alerts()
    if alerts is None:
        missing_pipeline_step_notice("Alerts file", "src/05_alert_recommendation_engine.py")
        st.stop()

    c1, c2 = st.columns(2)
    with c1:
        priority_filter = st.multiselect(
            "Priority", options=sorted(alerts["priority"].unique()),
            default=["ACTIONABLE"],
        )
    with c2:
        severity_filter = st.multiselect(
            "Severity", options=sorted(alerts["severity"].unique()),
            default=[s for s in alerts["severity"].unique() if s != "NORMAL"],
        )

    filtered = alerts[
        alerts["priority"].isin(priority_filter) & alerts["severity"].isin(severity_filter)
    ] if priority_filter and severity_filter else alerts.iloc[0:0]

    k1, k2, k3 = st.columns(3)
    k1.metric("Total station-days evaluated", f"{len(alerts):,}")
    k2.metric("Actionable station-days", f"{(alerts['priority']=='ACTIONABLE').sum():,}")
    k3.metric("Stations with an actionable alert",
              f"{alerts.loc[alerts['priority']=='ACTIONABLE','station_id'].nunique()}")

    st.subheader("Flagged station-days")
    st.dataframe(
        filtered[["date", "station_id", "pct_dev", "severity", "priority", "recommendation"]]
        .sort_values("date", ascending=False),
        width='stretch', height=400,
    )

    st.subheader("Severity breakdown")
    counts = alerts.groupby(["severity", "priority"]).size().reset_index(name="count")
    fig = px.bar(counts, x="severity", y="count", color="priority", barmode="stack")
    st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------------------
# Page 3: Validation & Comparison
# ---------------------------------------------------------------------------
elif page == "Validation & Comparison":
    st.title("Validation & Comparison")

    st.header("1. Predicted vs Actual (ML model accuracy)")
    metrics = load_metrics_summary()
    if metrics is None:
        missing_pipeline_step_notice(
            "Metrics summary", "src/04_compare_and_feature_importance.py")
    else:
        st.dataframe(metrics, width='stretch')
        fig = px.bar(metrics, x="model", y="MAE", color="model",
                     title="Mean Absolute Error by model (lower is better)")
        st.plotly_chart(fig, width='stretch')

    st.markdown("---")
    st.header("2. Fixed vs Tracked Panel (hardware prototype)")

    hw = load_hardware()
    if hw is None:
        missing_pipeline_step_notice(
            "Hardware comparison file", "src/06_hardware_validation.py")
        st.stop()

    source = hw["source"].iloc[0]
    if source == "synthetic_demo":
        st.error(
            "⚠️ **SYNTHETIC DEMO DATA** — no valid hardware log was found at "
            "`data/raw/hardware_log.csv`, so these numbers are a stand-in "
            "based on typical published single-axis tracking gains, NOT "
            "your actual prototype. Drop a real log in that path and "
            "re-run `src/06_hardware_validation.py` to replace this."
        )
    else:
        st.success("✅ Showing results from your real hardware log.")

    k1, k2 = st.columns(2)
    k1.metric("Mean daily tracking gain", f"{hw['tracking_gain_pct'].mean():.1f}%")
    k2.metric("Days of data", f"{len(hw)}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hw["date"], y=hw["fixed_mean_power_W"],
                              name="Fixed panel", line=dict(color="#2E86AB")))
    fig.add_trace(go.Scatter(x=hw["date"], y=hw["tracked_mean_power_W"],
                              name="Tracked panel", line=dict(color="#F26419")))
    fig.update_layout(title="Mean daily power: fixed vs tracked",
                       xaxis_title="Date", yaxis_title="Power (W)", height=400)
    st.plotly_chart(fig, width='stretch')

    st.dataframe(hw, width='stretch')
