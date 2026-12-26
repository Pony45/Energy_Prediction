import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ==========================================
# 1. PAGE CONFIG & MODERN DARK COMMAND CENTER CSS
# ==========================================
st.set_page_config(
    page_title="AI Energy M&V Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(16, 185, 129, 0.10), transparent 32%),
            radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.10), transparent 34%),
            #070B14;
        color: #F8FAFC;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1120 0%, #070B14 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* Block container tighter top spacing */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Hero Command Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(12, 34, 48, 0.88) 55%, rgba(10, 42, 38, 0.88) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        position: relative;
        overflow: hidden;
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.42);
        color: #34D399;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 10px #10B981;
    }
    .student-pill {
        background: rgba(30, 41, 59, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: #CBD5E1;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 500;
    }
    .student-pill strong {
        color: #38BDF8;
        font-weight: 600;
    }
    .hero-title {
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 65%, #6EE7B7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 14.5px;
        margin: 6px 0 0 0;
    }

    /* Glass KPI Cards */
    .kpi-glass {
        background: rgba(17, 24, 39, 0.76);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
        position: relative;
        transition: transform 0.18s ease, border-color 0.18s ease;
        height: 100%;
    }
    .kpi-glass:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.38);
    }
    .kpi-accent-emerald { border-top: 3px solid #10B981; }
    .kpi-accent-cyan { border-top: 3px solid #38BDF8; }
    .kpi-accent-violet { border-top: 3px solid #A78BFA; }
    .kpi-accent-amber { border-top: 3px solid #F59E0B; }

    .kpi-label {
        color: #94A3B8;
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 27px;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
        margin-bottom: 6px;
    }
    .kpi-value-emerald { color: #34D399; }
    .kpi-value-cyan { color: #38BDF8; }
    .kpi-value-violet { color: #C4B5FD; }
    .kpi-value-amber { color: #FBBF24; }

    .kpi-meta {
        color: #94A3B8;
        font-size: 12.5px;
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
    }
    .delta-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    .delta-green {
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .delta-cyan {
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.30);
    }
    .delta-violet {
        background: rgba(167, 139, 250, 0.15);
        color: #C4B5FD;
        border: 1px solid rgba(167, 139, 250, 0.32);
    }

    /* Section Panel Cards */
    .panel-card {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 20px 22px;
        margin-bottom: 16px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    .panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .panel-title {
        font-size: 16px;
        font-weight: 700;
        color: #F1F5F9;
        margin: 0;
    }
    .panel-tag {
        font-size: 11px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    .tag-emerald { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .tag-violet { background: rgba(167, 139, 250, 0.16); color: #C4B5FD; border: 1px solid rgba(167, 139, 250, 0.35); }
    .tag-cyan { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }

    /* Compact Metric Strip inside cards */
    .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-top: 12px;
    }
    .mini-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
    }
    .mini-box .lbl {
        color: #94A3B8;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.7px;
        text-transform: uppercase;
    }
    .mini-box .val {
        font-family: 'JetBrains Mono', monospace;
        color: #F8FAFC;
        font-size: 17px;
        font-weight: 700;
        margin-top: 3px;
    }

    /* Callout Insight Box */
    .insight-box {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.10) 0%, rgba(56, 189, 248, 0.06) 100%);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 14px 18px;
        color: #E2E8F0;
        font-size: 13.8px;
        line-height: 1.55;
        margin: 12px 0 18px 0;
    }
    .insight-box strong { color: #34D399; }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.75);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.15);
        margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 18px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 13.5px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(56, 189, 248, 0.20)) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
    }

    /* Sidebar metadata box */
    .side-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px;
        font-size: 12.5px;
        color: #CBD5E1;
        line-height: 1.55;
    }
    .side-card strong { color: #38BDF8; }

    /* Footer */
    .footer-bar {
        text-align: center;
        padding: 18px 12px 6px 12px;
        margin-top: 28px;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        color: #64748B;
        font-size: 12.5px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 2. DATA LOADING & MODEL TRAINING (100% FYP REPORT FIDELITY)
# ==========================================
FEATURES = ["Temp_C", "Occupancy", "Hour", "Is_Weekend", "Day_of_Week"]
FEATURE_LABELS = {
    "Occupancy": "Occupancy Status",
    "Temp_C": "Ambient Temperature (°C)",
    "Day_of_Week": "Day of Week",
    "Is_Weekend": "Weekend Indicator",
    "Hour": "Hour Feature",
}


@st.cache_data
def load_data():
    df = pd.read_csv("FYP_Real_Behavior_Jul_Nov_Noisy_V3.csv")
    df = df.dropna().copy()

    # Build true hourly Timestamp strictly for clean plotting & time-series exploration
    df["Timestamp"] = pd.to_datetime(
        df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip()
    )
    df["Plot_Hour"] = df["Timestamp"].dt.hour
    df["Day_Name"] = df["Timestamp"].dt.day_name()
    df["Occupancy_Label"] = df["Occupancy"].map(
        {"Ada Orang": "Occupied", "Tiada Orang": "Unoccupied"}
    )

    # Preserve EXACT thesis feature engineering so all metrics & KPIs match FYP report 100%
    df["Date"] = pd.to_datetime(df["Date"])
    df["Hour"] = df["Date"].dt.hour
    df["Day_of_Week"] = df["Date"].dt.dayofweek
    df["Is_Weekend"] = df["Day_of_Week"].apply(lambda x: 1 if x >= 5 else 0)
    df["Occupancy"] = df["Occupancy"].map({"Ada Orang": 1, "Tiada Orang": 0})
    return df


@st.cache_resource
def train_models_and_evaluate():
    df = load_data()
    baseline_data = df[df["Date"].dt.month < 11].copy()
    ecm_data = df[df["Date"].dt.month == 11].copy()

    # Final M&V Models trained on full Jul–Oct baseline
    model_xgb = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_xgb.fit(baseline_data[FEATURES], baseline_data["Total_kWh_Used"])
    model_rf.fit(baseline_data[FEATURES], baseline_data["Total_kWh_Used"])

    ecm_data["Predicted_Baseline_XGB"] = model_xgb.predict(ecm_data[FEATURES])
    ecm_data["Predicted_Baseline_RF"] = model_rf.predict(ecm_data[FEATURES])
    ecm_data["Savings_XGB"] = ecm_data["Predicted_Baseline_XGB"] - ecm_data["Total_kWh_Used"]
    ecm_data["Savings_RF"] = ecm_data["Predicted_Baseline_RF"] - ecm_data["Total_kWh_Used"]

    # Chronological 2/2 Validation (Train: Jul–Aug, Test: Sep–Oct)
    train_chrono = baseline_data[baseline_data["Date"].dt.month.isin([7, 8])]
    test_chrono = baseline_data[baseline_data["Date"].dt.month.isin([9, 10])].copy()

    model_xgb_val = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
    model_rf_val = RandomForestRegressor(n_estimators=100, random_state=42)
    model_xgb_val.fit(train_chrono[FEATURES], train_chrono["Total_kWh_Used"])
    model_rf_val.fit(train_chrono[FEATURES], train_chrono["Total_kWh_Used"])

    test_chrono["Pred_XGB"] = model_xgb_val.predict(test_chrono[FEATURES])
    test_chrono["Pred_RF"] = model_rf_val.predict(test_chrono[FEATURES])

    metrics = {
        "xgb": {
            "r2": r2_score(test_chrono["Total_kWh_Used"], test_chrono["Pred_XGB"]),
            "mae": mean_absolute_error(test_chrono["Total_kWh_Used"], test_chrono["Pred_XGB"]),
            "rmse": float(np.sqrt(mean_squared_error(test_chrono["Total_kWh_Used"], test_chrono["Pred_XGB"]))),
        },
        "rf": {
            "r2": r2_score(test_chrono["Total_kWh_Used"], test_chrono["Pred_RF"]),
            "mae": mean_absolute_error(test_chrono["Total_kWh_Used"], test_chrono["Pred_RF"]),
            "rmse": float(np.sqrt(mean_squared_error(test_chrono["Total_kWh_Used"], test_chrono["Pred_RF"]))),
        },
        "n_train": len(train_chrono),
        "n_test": len(test_chrono),
        "n_baseline": len(baseline_data),
        "n_ecm": len(ecm_data),
    }

    return model_xgb, model_rf, baseline_data, ecm_data, test_chrono, metrics


df = load_data()
model_xgb, model_rf, baseline_data, ecm_data, test_chrono, metrics = train_models_and_evaluate()

# Core Verified M&V KPIs (exact match with FYP Table 4.11 & Chapter 4)
total_actual = float(ecm_data["Total_kWh_Used"].sum())
total_baseline_xgb = float(ecm_data["Predicted_Baseline_XGB"].sum())
savings_xgb = total_baseline_xgb - total_actual
savings_pct_xgb = (savings_xgb / total_baseline_xgb) * 100

total_baseline_rf = float(ecm_data["Predicted_Baseline_RF"].sum())
savings_rf = total_baseline_rf - total_actual
savings_pct_rf = (savings_rf / total_baseline_rf) * 100


# Helper for consistent dark Plotly theme
def style_plotly(fig, height=400, title=None, hovermode="x unified"):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F1F5F9")) if title else None,
        height=height,
        paper_bgcolor="rgba(17, 24, 39, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=18, r=18, t=48 if title else 24, b=18),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        ),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        hovermode=hovermode,
    )
    return fig


# ==========================================
# 3. SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.markdown("### ⚡ Command Controls")
    active_model_choice = st.radio(
        "Primary KPI Focus",
        ["XGBoost (Primary M&V)", "Random Forest", "Dual Comparison"],
        index=0,
        help="Switch headline KPI cards between XGBoost and Random Forest verified outputs.",
    )

    st.markdown("---")
    st.markdown("#### 📅 ECM Period Filter (Nov 2026)")
    min_date = ecm_data["Timestamp"].dt.date.min()
    max_date = ecm_data["Timestamp"].dt.date.max()
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    granularity = st.radio(
        "Time-Series Granularity",
        options=["Daily", "Hourly"],
        horizontal=True,
        index=0,
    )

    st.markdown("---")
    st.markdown("#### 💰 Malaysia Tariff & Carbon")
    tnb_tariff = st.slider(
        "TNB Tariff Rate (RM / kWh)",
        min_value=0.218,
        max_value=0.650,
        value=0.571,
        step=0.001,
        format="RM %.3f",
        help="Default RM 0.571/kWh reflects upper-tier Peninsular Malaysia residential TNB tariff.",
    )
    co2_factor = st.slider(
        "Grid Emission Factor (kg CO₂/kWh)",
        min_value=0.500,
        max_value=0.900,
        value=0.758,
        step=0.001,
        format="%.3f",
        help="Peninsular Malaysia grid emission factor (Suruhanjaya Tenaga reference: 0.758 kg CO₂/kWh).",
    )

    st.markdown("---")
    export_df = ecm_data[
        [
            "Timestamp",
            "Temp_C",
            "Occupancy_Label",
            "Total_kWh_Used",
            "Predicted_Baseline_XGB",
            "Savings_XGB",
            "Predicted_Baseline_RF",
            "Savings_RF",
        ]
    ].rename(
        columns={
            "Occupancy_Label": "Occupancy",
            "Total_kWh_Used": "Actual_kWh",
            "Predicted_Baseline_XGB": "Baseline_XGB_kWh",
            "Savings_XGB": "Savings_XGB_kWh",
            "Predicted_Baseline_RF": "Baseline_RF_kWh",
            "Savings_RF": "Savings_RF_kWh",
        }
    )
    st.download_button(
        label="⬇️ Download Verified M&V CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="IPMVP_OptionC_Verified_Nov_MV_Report.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown(
        f"""
        <div class='side-card' style='margin-top: 14px;'>
            <strong>Dataset & Protocol</strong><br>
            • Protocol: IPMVP Option C<br>
            • Baseline (Jul–Oct): <strong>{metrics['n_baseline']:,}</strong> rows<br>
            • Validation (2/2 Split): <strong>{metrics['n_train']:,}</strong> train / <strong>{metrics['n_test']:,}</strong> test<br>
            • ECM Reporting (Nov): <strong>{metrics['n_ecm']:,}</strong> rows<br>
            • Total Clean Samples: <strong>{len(df):,}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 4. HERO BANNER & EXECUTIVE KPI STRIP
# ==========================================
st.markdown(
    """
<div class='hero-banner'>
    <div class='hero-top-row'>
        <span class='status-pill'><span class='status-dot'></span> IPMVP Option C · Verified M&V Live</span>
        <span class='student-pill'><strong>Muhamad Zaim Nazif Bin Mukharita</strong> &nbsp;|&nbsp; B112310328 &nbsp;|&nbsp; UTeM (PSM 2)</span>
    </div>
    <h1 class='hero-title'>AI Energy Measurement & Verification Command Center</h1>
    <p class='hero-sub'>Whole-Facility Residential Energy Savings Verification using Machine Learning Counterfactual Baselines (XGBoost & Random Forest)</p>
</div>
""",
    unsafe_allow_html=True,
)

# Determine displayed headline KPIs based on sidebar focus
if active_model_choice == "Random Forest":
    active_name = "Random Forest"
    active_baseline = total_baseline_rf
    active_savings = savings_rf
    active_pct = savings_pct_rf
    active_r2 = metrics["rf"]["r2"]
    active_accent = "kpi-value-violet"
elif active_model_choice == "Dual Comparison":
    active_name = "XGB / RF Avg"
    active_baseline = (total_baseline_xgb + total_baseline_rf) / 2
    active_savings = (savings_xgb + savings_rf) / 2
    active_pct = (savings_pct_xgb + savings_pct_rf) / 2
    active_r2 = metrics["xgb"]["r2"]
    active_accent = "kpi-value-cyan"
else:
    active_name = "XGBoost"
    active_baseline = total_baseline_xgb
    active_savings = savings_xgb
    active_pct = savings_pct_xgb
    active_r2 = metrics["xgb"]["r2"]
    active_accent = "kpi-value-emerald"

rm_saved = active_savings * tnb_tariff
co2_saved = active_savings * co2_factor

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-cyan'>
            <div class='kpi-label'>Predicted Baseline ({active_name})</div>
            <div class='kpi-value kpi-value-cyan'>{active_baseline:.2f} kWh</div>
            <div class='kpi-meta'>
                <span class='delta-badge delta-cyan'>XGB: {total_baseline_xgb:.2f}</span>
                <span class='delta-badge delta-violet'>RF: {total_baseline_rf:.2f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-violet'>
            <div class='kpi-label'>Actual ECM Usage (Nov)</div>
            <div class='kpi-value'>{total_actual:.2f} kWh</div>
            <div class='kpi-meta'>Metered across {metrics['n_ecm']} hourly records</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-emerald'>
            <div class='kpi-label'>Verified Energy Savings</div>
            <div class='kpi-value kpi-value-emerald'>{active_savings:.2f} kWh</div>
            <div class='kpi-meta'>
                <span class='delta-badge delta-green'>+{active_pct:.2f}% Saved</span>
                <span>R² = {active_r2:.4f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-amber'>
            <div class='kpi-label'>Est. Cost & Carbon Avoided</div>
            <div class='kpi-value kpi-value-amber'>RM {rm_saved:.2f}</div>
            <div class='kpi-meta'>
                <span class='delta-badge delta-green'>{co2_saved:.2f} kg CO₂</span>
                <span>@ RM {tnb_tariff:.3f}/kWh</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==========================================
# 5. FIVE MAIN INTERACTIVE TABS
# ==========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Overview & Side-by-Side",
        "📈 Time-Series Explorer",
        "🧠 Feature Importance & Residuals",
        "🏆 All-5-Models Benchmark",
        "🎛️ What-If Simulator & Cost",
    ]
)

# ------------------------------------------
# TAB 1: OVERVIEW & SIDE-BY-SIDE COMPARISON
# ------------------------------------------
with tab1:
    c_xgb, c_rf = st.columns(2)
    with c_xgb:
        st.markdown(
            f"""
            <div class='panel-card'>
                <div class='panel-header'>
                    <h3 class='panel-title'>XGBoost Regressor (Primary M&V)</h3>
                    <span class='panel-tag tag-emerald'>n_estimators=50 · lr=0.05</span>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>Baseline</div><div class='val' style='color:#38BDF8;'>{total_baseline_xgb:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Actual ECM</div><div class='val'>{total_actual:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Verified Savings</div><div class='val' style='color:#34D399;'>{savings_xgb:.2f} kWh ({savings_pct_xgb:.2f}%)</div></div>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>R² Score (2/2)</div><div class='val'>{metrics['xgb']['r2']:.4f}</div></div>
                    <div class='mini-box'><div class='lbl'>MAE</div><div class='val'>{metrics['xgb']['mae']:.4f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>RMSE</div><div class='val'>{metrics['xgb']['rmse']:.4f} kWh</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_rf:
        st.markdown(
            f"""
            <div class='panel-card'>
                <div class='panel-header'>
                    <h3 class='panel-title'>Random Forest Regressor (Secondary M&V)</h3>
                    <span class='panel-tag tag-violet'>n_estimators=100 · Bagging</span>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>Baseline</div><div class='val' style='color:#C4B5FD;'>{total_baseline_rf:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Actual ECM</div><div class='val'>{total_actual:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Verified Savings</div><div class='val' style='color:#34D399;'>{savings_rf:.2f} kWh ({savings_pct_rf:.2f}%)</div></div>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>R² Score (2/2)</div><div class='val'>{metrics['rf']['r2']:.4f}</div></div>
                    <div class='mini-box'><div class='lbl'>MAE</div><div class='val'>{metrics['rf']['mae']:.4f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>RMSE</div><div class='val'>{metrics['rf']['rmse']:.4f} kWh</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    diff_kwh = abs(savings_rf - savings_xgb)
    diff_pct = abs(savings_pct_rf - savings_pct_xgb)
    st.markdown(
        f"""
        <div class='insight-box'>
            <strong>IPMVP Option C Cross-Model Verification:</strong> Both interpretable tree-ensemble models converge closely on November energy savings —
            <strong>XGBoost ({savings_xgb:.2f} kWh / {savings_pct_xgb:.2f}%)</strong> and <strong>Random Forest ({savings_rf:.2f} kWh / {savings_pct_rf:.2f}%)</strong>,
            differing by only <strong>{diff_kwh:.2f} kWh ({diff_pct:.2f} percentage points)</strong>. This tight convergence confirms robust, auditable ECM verification.
        </div>
        """,
        unsafe_allow_html=True,
    )

    ch1, ch2 = st.columns([1.15, 1])
    with ch1:
        comp_df = pd.DataFrame(
            {
                "Model": ["XGBoost", "XGBoost", "Random Forest", "Random Forest"],
                "Category": ["Predicted Baseline", "Actual Usage (ECM)", "Predicted Baseline", "Actual Usage (ECM)"],
                "Energy (kWh)": [total_baseline_xgb, total_actual, total_baseline_rf, total_actual],
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Model",
            y="Energy (kWh)",
            color="Category",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={
                "Predicted Baseline": "#38BDF8",
                "Actual Usage (ECM)": "#10B981",
            },
        )
        fig_comp.update_traces(textposition="outside", marker_line_width=0)
        fig_comp.update_yaxes(range=[0, max(total_baseline_xgb, total_baseline_rf) * 1.18])
        st.plotly_chart(
            style_plotly(fig_comp, height=370, title="November Total Energy: Counterfactual Baseline vs Actual"),
            use_container_width=True,
        )

    with ch2:
        daily_ov = (
            ecm_data.assign(Day=ecm_data["Timestamp"].dt.date)
            .groupby("Day", as_index=False)[["Savings_XGB", "Savings_RF"]]
            .sum()
        )
        fig_daily_sav = go.Figure()
        fig_daily_sav.add_trace(
            go.Bar(
                x=daily_ov["Day"],
                y=daily_ov["Savings_XGB"],
                name="XGBoost Daily Savings",
                marker_color="#10B981",
                opacity=0.88,
            )
        )
        fig_daily_sav.add_trace(
            go.Scatter(
                x=daily_ov["Day"],
                y=daily_ov["Savings_RF"],
                name="Random Forest Daily Savings",
                mode="lines+markers",
                line=dict(color="#A78BFA", width=2.2),
                marker=dict(size=5),
            )
        )
        fig_daily_sav.update_yaxes(title="Energy Saved (kWh)")
        st.plotly_chart(
            style_plotly(fig_daily_sav, height=370, title="Daily Verified Energy Savings Distribution (Nov 2026)"),
            use_container_width=True,
        )

# ------------------------------------------
# TAB 2: INTERACTIVE TIME-SERIES EXPLORER
# ------------------------------------------
with tab2:
    filtered_ecm = ecm_data[
        (ecm_data["Timestamp"].dt.date >= start_d) & (ecm_data["Timestamp"].dt.date <= end_d)
    ].copy()

    if filtered_ecm.empty:
        st.warning("No records found in the selected date range. Please expand the filter in the sidebar.")
    else:
        f_actual = filtered_ecm["Total_kWh_Used"].sum()
        f_xgb_base = filtered_ecm["Predicted_Baseline_XGB"].sum()
        f_xgb_sav = f_xgb_base - f_actual
        f_rf_sav = filtered_ecm["Predicted_Baseline_RF"].sum() - f_actual

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Selected Window", f"{start_d.strftime('%d %b')} → {end_d.strftime('%d %b')}")
        sc2.metric("Window Actual Usage", f"{f_actual:.2f} kWh")
        sc3.metric("Window Savings (XGB)", f"{f_xgb_sav:.2f} kWh", f"{(f_xgb_sav/f_xgb_base*100) if f_xgb_base else 0:.2f}%")
        sc4.metric("Window Savings (RF)", f"{f_rf_sav:.2f} kWh")

        if granularity == "Daily":
            ts_df = (
                filtered_ecm.assign(Period=filtered_ecm["Timestamp"].dt.floor("D"))
                .groupby("Period", as_index=False)[
                    ["Total_kWh_Used", "Predicted_Baseline_XGB", "Predicted_Baseline_RF", "Savings_XGB", "Savings_RF"]
                ]
                .sum()
            )
            x_col = "Period"
            y_label = "Daily Energy (kWh/day)"
        else:
            ts_df = filtered_ecm.rename(columns={"Timestamp": "Period"})
            x_col = "Period"
            y_label = "Hourly Energy (kWh/hr)"

        # Chart 1: Baseline vs Actual with shaded savings band
        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df[x_col],
                y=ts_df["Predicted_Baseline_XGB"],
                name="XGBoost Predicted Baseline",
                mode="lines",
                line=dict(color="#38BDF8", width=2.4),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df[x_col],
                y=ts_df["Total_kWh_Used"],
                name="Actual ECM Usage",
                mode="lines",
                line=dict(color="#10B981", width=2.4),
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.14)",
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df[x_col],
                y=ts_df["Predicted_Baseline_RF"],
                name="Random Forest Baseline",
                mode="lines",
                line=dict(color="#A78BFA", width=1.8, dash="dot"),
            )
        )
        fig_ts.update_yaxes(title=y_label)
        fig_ts.update_xaxes(
            rangeslider=dict(visible=True, thickness=0.06),
            rangeselector=dict(
                bgcolor="#1E293B",
                activecolor="#10B981",
                buttons=[
                    dict(count=1, label="1D", step="day", stepmode="backward"),
                    dict(count=3, label="3D", step="day", stepmode="backward"),
                    dict(count=7, label="7D", step="day", stepmode="backward"),
                    dict(count=14, label="14D", step="day", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
            ),
        )
        st.plotly_chart(
            style_plotly(fig_ts, height=440, title=f"{granularity} Counterfactual Baseline vs Actual Consumption (Shaded = Verified Savings)"),
            use_container_width=True,
        )

        # Chart 2 & 3: Cumulative Savings Curve + Hourly Load Heatmap
        t_col1, t_col2 = st.columns([1.05, 1])
        with t_col1:
            cum_df = ts_df.sort_values(x_col).copy()
            cum_df["Cum_Savings_XGB"] = cum_df["Savings_XGB"].cumsum()
            cum_df["Cum_Savings_RF"] = cum_df["Savings_RF"].cumsum()

            fig_cum = go.Figure()
            fig_cum.add_trace(
                go.Scatter(
                    x=cum_df[x_col],
                    y=cum_df["Cum_Savings_XGB"],
                    name="XGBoost Cumulative Savings",
                    mode="lines",
                    line=dict(color="#10B981", width=2.8),
                    fill="tozeroy",
                    fillcolor="rgba(16, 185, 129, 0.12)",
                )
            )
            fig_cum.add_trace(
                go.Scatter(
                    x=cum_df[x_col],
                    y=cum_df["Cum_Savings_RF"],
                    name="Random Forest Cumulative Savings",
                    mode="lines",
                    line=dict(color="#A78BFA", width=2.2, dash="dash"),
                )
            )
            fig_cum.update_yaxes(title="Cumulative Savings (kWh)")
            st.plotly_chart(
                style_plotly(fig_cum, height=360, title="Cumulative Verified Energy Savings Trajectory"),
                use_container_width=True,
            )

        with t_col2:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            heat_piv = (
                filtered_ecm.pivot_table(
                    index="Day_Name",
                    columns="Plot_Hour",
                    values="Total_kWh_Used",
                    aggfunc="mean",
                )
                .reindex([d for d in day_order if d in filtered_ecm["Day_Name"].unique()])
            )
            fig_heat = px.imshow(
                heat_piv,
                labels=dict(x="Hour of Day", y="Day of Week", color="Avg kWh"),
                color_continuous_scale="Tealgrn",
                aspect="auto",
            )
            st.plotly_chart(
                style_plotly(fig_heat, height=360, title="Average Hourly Load Profile Heatmap (Nov ECM)", hovermode="closest"),
                use_container_width=True,
            )

# ------------------------------------------
# TAB 3: FEATURE IMPORTANCE & EXPLAINABILITY
# ------------------------------------------
with tab3:
    imp_xgb = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in FEATURES],
            "Importance (%)": (model_xgb.feature_importances_ / model_xgb.feature_importances_.sum()) * 100,
        }
    ).sort_values("Importance (%)", ascending=True)

    imp_rf = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in FEATURES],
            "Importance (%)": (model_rf.feature_importances_ / model_rf.feature_importances_.sum()) * 100,
        }
    ).sort_values("Importance (%)", ascending=True)

    fi1, fi2 = st.columns(2)
    with fi1:
        fig_fi_xgb = px.bar(
            imp_xgb,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            text_auto=".2f",
            color="Importance (%)",
            color_continuous_scale=["#0E7490", "#10B981"],
        )
        fig_fi_xgb.update_traces(texttemplate="%{x:.2f}%", textposition="outside")
        fig_fi_xgb.update_layout(coloraxis_showscale=False)
        fig_fi_xgb.update_xaxes(range=[0, max(imp_xgb["Importance (%)"]) * 1.18])
        st.plotly_chart(
            style_plotly(fig_fi_xgb, height=340, title="XGBoost Feature Importance (%)", hovermode="y unified"),
            use_container_width=True,
        )

    with fi2:
        fig_fi_rf = px.bar(
            imp_rf,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            text_auto=".2f",
            color="Importance (%)",
            color_continuous_scale=["#4C1D95", "#A78BFA"],
        )
        fig_fi_rf.update_traces(texttemplate="%{x:.2f}%", textposition="outside")
        fig_fi_rf.update_layout(coloraxis_showscale=False)
        fig_fi_rf.update_xaxes(range=[0, max(imp_rf["Importance (%)"]) * 1.18])
        st.plotly_chart(
            style_plotly(fig_fi_rf, height=340, title="Random Forest Feature Importance (%)", hovermode="y unified"),
            use_container_width=True,
        )

    st.markdown(
        """
        <div class='insight-box'>
            <strong>Explainability for IPMVP Option C Audits:</strong> Occupancy dominates residential HVAC electricity demand, separating the load into
            <strong>Standby (~0.02 kWh)</strong> and <strong>Active Cooling (~0.80–1.10 kWh)</strong> operational regimes, with Ambient Temperature modulating cooling load.
            Unlike black-box ANN or SVR, XGBoost and Random Forest quantify exact feature attributions for transparent M&V reporting.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Validation Scatter: Actual vs Predicted (Chronological Sep–Oct Test Set)
    v1, v2 = st.columns(2)
    with v1:
        fig_sc_xgb = px.scatter(
            test_chrono,
            x="Total_kWh_Used",
            y="Pred_XGB",
            color="Occupancy_Label",
            opacity=0.65,
            color_discrete_map={"Occupied": "#10B981", "Unoccupied": "#38BDF8"},
            labels={"Total_kWh_Used": "Actual Usage (kWh)", "Pred_XGB": "Predicted Usage (kWh)", "Occupancy_Label": "Regime"},
        )
        max_v = max(test_chrono["Total_kWh_Used"].max(), test_chrono["Pred_XGB"].max()) * 1.05
        fig_sc_xgb.add_trace(
            go.Scatter(
                x=[0, max_v],
                y=[0, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#F59E0B", dash="dash", width=1.8),
            )
        )
        st.plotly_chart(
            style_plotly(fig_sc_xgb, height=370, title=f"Validation Fit: XGBoost (Sep–Oct Test, R² = {metrics['xgb']['r2']:.4f})", hovermode="closest"),
            use_container_width=True,
        )

    with v2:
        fig_temp = px.scatter(
            baseline_data,
            x="Temp_C",
            y="Total_kWh_Used",
            color="Occupancy_Label",
            opacity=0.55,
            color_discrete_map={"Occupied": "#10B981", "Unoccupied": "#A78BFA"},
            labels={"Temp_C": "Ambient Temperature (°C)", "Total_kWh_Used": "Hourly Energy (kWh)", "Occupancy_Label": "State"},
        )
        st.plotly_chart(
            style_plotly(fig_temp, height=370, title="Baseline Behavioral Clusters: Standby vs Active Cooling", hovermode="closest"),
            use_container_width=True,
        )

# ------------------------------------------
# TAB 4: ALL-5-MODELS BENCHMARK (FYP TABLE 4.11)
# ------------------------------------------
with tab4:
    benchmark_df = pd.DataFrame(
        [
            {
                "Rank": 1,
                "Model": "Linear Regression",
                "Paradigm": "Linear",
                "Optimal Config": "Default OLS",
                "R²": 0.9004,
                "RMSE (kWh)": 0.1397,
                "MAE (kWh)": 0.0481,
                "Feature Importance": "Linear Coef.",
                "M&V Role": "Baseline Benchmark",
            },
            {
                "Rank": 2,
                "Model": "ANN (MLP)",
                "Paradigm": "Neural Network",
                "Optimal Config": "hidden_layers=(64, 32)",
                "R²": 0.8978,
                "RMSE (kWh)": 0.1415,
                "MAE (kWh)": 0.0542,
                "Feature Importance": "No (Black-Box)",
                "M&V Role": "Non-linear Benchmark",
            },
            {
                "Rank": 3,
                "Model": "SVR (RBF)",
                "Paradigm": "Kernel-based",
                "Optimal Config": "C = 1.0",
                "R²": 0.8823,
                "RMSE (kWh)": 0.1518,
                "MAE (kWh)": 0.0813,
                "Feature Importance": "No (Black-Box)",
                "M&V Role": "Kernel Benchmark",
            },
            {
                "Rank": 4,
                "Model": "XGBoost",
                "Paradigm": "Gradient Boosting",
                "Optimal Config": "n_estimators=50, lr=0.05",
                "R²": 0.8787,
                "RMSE (kWh)": 0.1541,
                "MAE (kWh)": 0.0790,
                "Feature Importance": "Yes (Native Gain)",
                "M&V Role": "Selected Primary M&V",
            },
            {
                "Rank": 5,
                "Model": "Random Forest",
                "Paradigm": "Bagging Ensemble",
                "Optimal Config": "n_estimators=100",
                "R²": 0.8437,
                "RMSE (kWh)": 0.1750,
                "MAE (kWh)": 0.0565,
                "Feature Importance": "Yes (Native Gini)",
                "M&V Role": "Selected Secondary M&V",
            },
        ]
    )

    st.markdown(
        """
        <div class='insight-box'>
            <strong>Why XGBoost & Random Forest Were Selected (FYP Chapter 4):</strong> Although Linear Regression achieved the highest raw R² (0.9004)
            due to the bimodal Standby vs Active Cooling clusters, <strong>XGBoost (R² = 0.8787)</strong> and <strong>Random Forest (R² = 0.8437)</strong>
            were selected for the final IPMVP Option C M&V framework because they capture non-linear weather-occupancy interactions while providing
            native feature importance (unlike ANN and SVR).
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2 = st.columns(2)
    with b1:
        fig_r2 = px.bar(
            benchmark_df.sort_values("R²", ascending=True),
            x="R²",
            y="Model",
            orientation="h",
            text_auto=".4f",
            color="M&V Role",
            color_discrete_map={
                "Selected Primary M&V": "#10B981",
                "Selected Secondary M&V": "#A78BFA",
                "Baseline Benchmark": "#38BDF8",
                "Non-linear Benchmark": "#64748B",
                "Kernel Benchmark": "#475569",
            },
        )
        fig_r2.update_traces(textposition="outside")
        fig_r2.update_xaxes(range=[0.78, 0.94])
        st.plotly_chart(
            style_plotly(fig_r2, height=350, title="5-Model R² Score Ranking (Chronological 2/2 Validation)", hovermode="y unified"),
            use_container_width=True,
        )

    with b2:
        err_long = benchmark_df.melt(
            id_vars=["Model"],
            value_vars=["RMSE (kWh)", "MAE (kWh)"],
            var_name="Metric",
            value_name="Error (kWh)",
        )
        fig_err = px.bar(
            err_long,
            x="Model",
            y="Error (kWh)",
            color="Metric",
            barmode="group",
            text_auto=".4f",
            color_discrete_map={"RMSE (kWh)": "#F59E0B", "MAE (kWh)": "#38BDF8"},
        )
        fig_err.update_traces(textposition="outside")
        fig_err.update_yaxes(range=[0, 0.21])
        st.plotly_chart(
            style_plotly(fig_err, height=350, title="Error Comparison: RMSE vs MAE (Lower is Better)"),
            use_container_width=True,
        )

    st.markdown("#### 📋 Complete Model Evaluation Summary (FYP Table 4.11)")
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

    st.markdown("#### 🔧 Hyperparameter Tuning Curves (FYP Chapter 4)")
    ht1, ht2 = st.columns(2)
    with ht1:
        xgb_tune = pd.DataFrame(
            {
                "n_estimators": [50, 100, 200, 300, 500],
                "R²": [0.8787, 0.8514, 0.8214, 0.8057, 0.7921],
                "RMSE": [0.1541, 0.1706, 0.1870, 0.1951, 0.2018],
            }
        )
        fig_ht_xgb = go.Figure()
        fig_ht_xgb.add_trace(
            go.Scatter(
                x=xgb_tune["n_estimators"],
                y=xgb_tune["R²"],
                name="XGBoost R²",
                mode="lines+markers",
                line=dict(color="#10B981", width=2.5),
                marker=dict(size=8),
            )
        )
        fig_ht_xgb.add_vline(x=50, line_dash="dash", line_color="#F59E0B", annotation_text="Optimal (50)")
        fig_ht_xgb.update_xaxes(title="n_estimators")
        fig_ht_xgb.update_yaxes(title="R² Score", range=[0.77, 0.90])
        st.plotly_chart(
            style_plotly(fig_ht_xgb, height=300, title="XGBoost Tuning: n_estimators vs R² (Overfitting Control)"),
            use_container_width=True,
        )

    with ht2:
        rf_tune = pd.DataFrame(
            {
                "n_estimators": [50, 100, 200, 300],
                "R²": [0.8430, 0.8437, 0.8479, 0.8480],
                "RMSE": [0.1753, 0.1750, 0.1726, 0.1725],
            }
        )
        fig_ht_rf = go.Figure()
        fig_ht_rf.add_trace(
            go.Scatter(
                x=rf_tune["n_estimators"],
                y=rf_tune["R²"],
                name="Random Forest R²",
                mode="lines+markers",
                line=dict(color="#A78BFA", width=2.5),
                marker=dict(size=8),
            )
        )
        fig_ht_rf.add_vline(x=100, line_dash="dash", line_color="#38BDF8", annotation_text="Selected (100)")
        fig_ht_rf.update_xaxes(title="n_estimators")
        fig_ht_rf.update_yaxes(title="R² Score", range=[0.835, 0.855])
        st.plotly_chart(
            style_plotly(fig_ht_rf, height=300, title="Random Forest Tuning: n_estimators vs R²"),
            use_container_width=True,
        )

# ------------------------------------------
# TAB 5: WHAT-IF SIMULATOR & COST CALCULATOR
# ------------------------------------------
with tab5:
    sim_left, sim_right = st.columns([1, 1.15])

    with sim_left:
        st.markdown(
            """
            <div class='panel-card'>
                <div class='panel-header'>
                    <h3 class='panel-title'>Live AI Counterfactual Predictor</h3>
                    <span class='panel-tag tag-cyan'>Real-Time Inference</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sim_temp = st.slider("Ambient Temperature (°C)", min_value=20.0, max_value=36.0, value=28.0, step=0.5)
        sim_occ_label = st.radio("Room Occupancy Status", ["Occupied (Ada Orang)", "Unoccupied (Tiada Orang)"], horizontal=True)
        sim_occ = 1 if "Occupied" in sim_occ_label else 0

        day_map = {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        }
        sim_day_name = st.selectbox("Day of Week", list(day_map.keys()), index=2)
        sim_dow = day_map[sim_day_name]
        sim_is_weekend = 1 if sim_dow >= 5 else 0

        sim_input = pd.DataFrame(
            [
                {
                    "Temp_C": sim_temp,
                    "Occupancy": sim_occ,
                    "Hour": 0,
                    "Is_Weekend": sim_is_weekend,
                    "Day_of_Week": sim_dow,
                }
            ]
        )
        pred_hr_xgb = float(model_xgb.predict(sim_input)[0])
        pred_hr_rf = float(model_rf.predict(sim_input)[0])

        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                f"""
                <div class='kpi-glass kpi-accent-emerald'>
                    <div class='kpi-label'>XGBoost Hourly Forecast</div>
                    <div class='kpi-value kpi-value-emerald'>{pred_hr_xgb:.3f} kWh</div>
                    <div class='kpi-meta'>Est. Cost: RM {pred_hr_xgb * tnb_tariff:.3f} / hr</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"""
                <div class='kpi-glass kpi-accent-violet'>
                    <div class='kpi-label'>RF Hourly Forecast</div>
                    <div class='kpi-value kpi-value-violet'>{pred_hr_rf:.3f} kWh</div>
                    <div class='kpi-meta'>Est. Cost: RM {pred_hr_rf * tnb_tariff:.3f} / hr</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with sim_right:
        st.markdown(
            """
            <div class='panel-card'>
                <div class='panel-header'>
                    <h3 class='panel-title'>Annualized Bill & Carbon Impact Projector</h3>
                    <span class='panel-tag tag-emerald'>TNB & ESG Impact</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        num_units = st.slider("Number of Residential Units Scaled", min_value=1, max_value=200, value=1, step=1)
        ecm_target_pct = st.slider(
            "Target ECM Savings Efficiency (%)",
            min_value=2.00,
            max_value=25.00,
            value=round(savings_pct_xgb, 2),
            step=0.01,
            format="%.2f%%",
            help="Defaults to verified XGBoost ECM savings (7.02%).",
        )

        monthly_kwh_saved = total_baseline_xgb * (ecm_target_pct / 100.0) * num_units
        annual_kwh_saved = monthly_kwh_saved * 12
        annual_rm_saved = annual_kwh_saved * tnb_tariff
        annual_co2_saved = annual_kwh_saved * co2_factor
        trees_equiv = annual_co2_saved / 21.0  # ~21 kg CO2 absorbed per mature tree/year

        st.markdown(
            f"""
            <div class='mini-grid'>
                <div class='mini-box'>
                    <div class='lbl'>Annual Energy Saved</div>
                    <div class='val' style='color:#34D399;'>{annual_kwh_saved:,.1f} kWh</div>
                </div>
                <div class='mini-box'>
                    <div class='lbl'>Annual Bill Savings</div>
                    <div class='val' style='color:#FBBF24;'>RM {annual_rm_saved:,.2f}</div>
                </div>
                <div class='mini-box'>
                    <div class='lbl'>Annual CO₂ Avoided</div>
                    <div class='val' style='color:#38BDF8;'>{annual_co2_saved:,.1f} kg</div>
                </div>
            </div>
            <div class='insight-box' style='margin-top:14px;'>
                Scaling a <strong>{ecm_target_pct:.1f}%</strong> ECM reduction across <strong>{num_units} unit(s)</strong> saves
                <strong>{monthly_kwh_saved:,.2f} kWh/month</strong> (<strong>RM {monthly_kwh_saved * tnb_tariff:,.2f}/month</strong>),
                equivalent to planting approximately <strong>{trees_equiv:,.1f} mature trees</strong> per year.
            </div>
            """,
            unsafe_allow_html=True,
        )

        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        cum_rm = [monthly_kwh_saved * tnb_tariff * (i + 1) for i in range(12)]
        fig_proj = go.Figure(
            go.Bar(
                x=months,
                y=cum_rm,
                marker_color="#10B981",
                text=[f"RM {v:,.0f}" for v in cum_rm],
                textposition="outside",
            )
        )
        fig_proj.update_yaxes(title="Cumulative Savings (RM)", range=[0, max(cum_rm) * 1.18 if max(cum_rm) > 0 else 10])
        st.plotly_chart(
            style_plotly(fig_proj, height=270, title="12-Month Projected Cumulative Bill Savings (RM)"),
            use_container_width=True,
        )

# ==========================================
# 6. FOOTER
# ==========================================
st.markdown(
    """
<div class='footer-bar'>
    <strong>AI-M&V Command Center</strong> · IPMVP Option C Framework · XGBoost & Random Forest<br>
    Bachelor Degree Project (PSM 2) — Universiti Teknikal Malaysia Melaka (UTeM) · Muhamad Zaim Nazif Bin Mukharita (B112310328)
</div>
""",
    unsafe_allow_html=True,
)
