import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ==========================================
# 1. PAGE SETUP & MODERN DARK THEME CSS
# ==========================================
st.set_page_config(
    page_title="AI Energy Savings Dashboard (M&V)",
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

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1120 0%, #070B14 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1380px;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(12, 34, 48, 0.88) 55%, rgba(10, 42, 38, 0.88) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 20px;
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
    }
    .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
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
        letter-spacing: 0.4px;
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
        font-size: 29px;
        font-weight: 800;
        letter-spacing: -0.4px;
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
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        height: 100%;
    }
    .kpi-accent-emerald { border-top: 3px solid #10B981; }
    .kpi-accent-cyan { border-top: 3px solid #38BDF8; }
    .kpi-accent-violet { border-top: 3px solid #A78BFA; }
    .kpi-accent-amber { border-top: 3px solid #F59E0B; }

    .kpi-label {
        color: #94A3B8;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: clamp(21px, 2.1vw, 26px);
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
        margin-bottom: 6px;
        white-space: nowrap;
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

    /* Section Cards */
    .panel-card {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        overflow: hidden;
    }
    .panel-card-compact {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 14px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        overflow: hidden;
    }
    .panel-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    }
    .panel-title {
        font-size: 16.5px !important;
        font-weight: 700 !important;
        color: #F1F5F9 !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.3 !important;
    }
    .panel-tag {
        font-size: 11px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .chart-title {
        font-size: 15px;
        font-weight: 700;
        color: #F1F5F9;
        margin: 12px 0 4px 2px;
    }
    .tag-emerald { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .tag-violet { background: rgba(167, 139, 250, 0.16); color: #C4B5FD; border: 1px solid rgba(167, 139, 250, 0.35); }
    .tag-cyan { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }

    .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-top: 10px;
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
        text-transform: uppercase;
    }
    .mini-box .val {
        font-family: 'JetBrains Mono', monospace;
        color: #F8FAFC;
        font-size: 16.5px;
        font-weight: 700;
        margin-top: 3px;
    }

    /* Simple Explanation Box */
    .note-box {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.10) 0%, rgba(56, 189, 248, 0.06) 100%);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 14px 18px;
        color: #E2E8F0;
        font-size: 14px;
        line-height: 1.6;
        margin: 12px 0 18px 0;
    }
    .note-box strong { color: #34D399; }

    /* Tabs */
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
        padding: 10px 20px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 14px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(56, 189, 248, 0.20)) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
    }

    .side-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px;
        font-size: 12.5px;
        color: #CBD5E1;
        line-height: 1.6;
    }
    .side-card strong { color: #38BDF8; }

    .footer-bar {
        text-align: center;
        padding: 16px 12px 6px 12px;
        margin-top: 26px;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        color: #64748B;
        font-size: 12.5px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 2. LOAD DATA & TRAIN MODELS (EXACT FYP REPORT RESULTS)
# ==========================================
FEATURES = ["Temp_C", "Occupancy", "Hour", "Is_Weekend", "Day_of_Week"]
FEATURE_LABELS = {
    "Occupancy": "Room Occupancy",
    "Temp_C": "Room Temperature (°C)",
    "Day_of_Week": "Day of Week",
    "Is_Weekend": "Weekend / Weekday",
    "Hour": "Time Feature",
}


@st.cache_data
def load_data():
    df = pd.read_csv("FYP_Real_Behavior_Jul_Nov_Noisy_V3.csv")
    df = df.dropna().copy()

    # Exact timestamp for clean line charts
    df["Timestamp"] = pd.to_datetime(
        df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip()
    )
    df["Occupancy_Label"] = df["Occupancy"].map(
        {"Ada Orang": "Occupied", "Tiada Orang": "Empty"}
    )

    # Exact feature pipeline from FYP report so all numbers stay 100% identical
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

    # Final M&V models trained on Jul–Oct baseline (AC at 20°C)
    model_xgb = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    model_xgb.fit(baseline_data[FEATURES], baseline_data["Total_kWh_Used"])
    model_rf.fit(baseline_data[FEATURES], baseline_data["Total_kWh_Used"])

    ecm_data["Predicted_Baseline_XGB"] = model_xgb.predict(ecm_data[FEATURES])
    ecm_data["Predicted_Baseline_RF"] = model_rf.predict(ecm_data[FEATURES])
    ecm_data["Savings_XGB"] = ecm_data["Predicted_Baseline_XGB"] - ecm_data["Total_kWh_Used"]
    ecm_data["Savings_RF"] = ecm_data["Predicted_Baseline_RF"] - ecm_data["Total_kWh_Used"]

    # Model accuracy test (Chronological 2/2 split: Train Jul–Aug, Test Sep–Oct)
    train_chrono = baseline_data[baseline_data["Date"].dt.month.isin([7, 8])]
    test_chrono = baseline_data[baseline_data["Date"].dt.month.isin([9, 10])].copy()

    model_xgb_val = XGBRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
    model_rf_val = RandomForestRegressor(n_estimators=100, random_state=42)
    model_xgb_val.fit(train_chrono[FEATURES], train_chrono["Total_kWh_Used"])
    model_rf_val.fit(train_chrono[FEATURES], train_chrono["Total_kWh_Used"])

    pred_xgb_val = model_xgb_val.predict(test_chrono[FEATURES])
    pred_rf_val = model_rf_val.predict(test_chrono[FEATURES])

    metrics = {
        "xgb": {
            "r2": r2_score(test_chrono["Total_kWh_Used"], pred_xgb_val),
            "mae": mean_absolute_error(test_chrono["Total_kWh_Used"], pred_xgb_val),
            "rmse": float(np.sqrt(mean_squared_error(test_chrono["Total_kWh_Used"], pred_xgb_val))),
        },
        "rf": {
            "r2": r2_score(test_chrono["Total_kWh_Used"], pred_rf_val),
            "mae": mean_absolute_error(test_chrono["Total_kWh_Used"], pred_rf_val),
            "rmse": float(np.sqrt(mean_squared_error(test_chrono["Total_kWh_Used"], pred_rf_val))),
        },
        "n_train": len(train_chrono),
        "n_test": len(test_chrono),
        "n_baseline": len(baseline_data),
        "n_ecm": len(ecm_data),
    }

    return model_xgb, model_rf, baseline_data, ecm_data, metrics


df = load_data()
model_xgb, model_rf, baseline_data, ecm_data, metrics = train_models_and_evaluate()

# Verified November Savings KPIs (exact match with FYP Table 4.12)
total_actual = float(ecm_data["Total_kWh_Used"].sum())
total_baseline_xgb = float(ecm_data["Predicted_Baseline_XGB"].sum())
savings_xgb = total_baseline_xgb - total_actual
savings_pct_xgb = (savings_xgb / total_baseline_xgb) * 100

total_baseline_rf = float(ecm_data["Predicted_Baseline_RF"].sum())
savings_rf = total_baseline_rf - total_actual
savings_pct_rf = (savings_rf / total_baseline_rf) * 100


def style_plotly(fig, height=380, hovermode="x unified", bottom_margin=82, legend_y=-0.25):
    fig.update_layout(
        title=None,
        height=height,
        paper_bgcolor="rgba(17, 24, 39, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=16, r=28, t=22, b=bottom_margin),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", size=12),
        ),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            automargin=True,
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
            automargin=True,
        ),
        hovermode=hovermode,
    )
    return fig


PLOT_CONFIG = {"displaylogo": False}


# ==========================================
# 3. SIMPLE SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("### ⚡ Dashboard Settings")
    selected_model = st.radio(
        "Select AI Model",
        ["XGBoost (Main)", "Random Forest"],
        index=0,
        help="Switch the top summary cards between XGBoost and Random Forest.",
    )

    st.markdown("---")
    st.markdown("#### 💰 Electricity Tariff (TNB)")
    tnb_tariff = st.slider(
        "TNB Rate (RM per kWh)",
        min_value=0.218,
        max_value=0.650,
        value=0.571,
        step=0.001,
        format="RM %.3f",
        help="Used to estimate how much money (RM) was saved in November.",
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
        label="⬇️ Download November Results (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="November_Energy_Savings_Results.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown(
        f"""
        <div class='side-card' style='margin-top: 14px;'>
            <strong>Project Summary</strong><br>
            • Method: <strong>IPMVP Option C</strong><br>
            • Action (ECM): AC raised <strong>20°C → 24°C</strong><br>
            • Baseline Period: <strong>Jul – Oct</strong> ({metrics['n_baseline']:,} hrs)<br>
            • Reporting Period: <strong>Nov</strong> ({metrics['n_ecm']:,} hrs)<br>
            • Model Test: <strong>2/2 Split</strong> (Jul–Aug / Sep–Oct)
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 4. HEADER & 4 SIMPLE KPI CARDS
# ==========================================
st.markdown(
    """
<div class='hero-banner'>
    <div class='hero-top-row'>
        <span class='status-pill'><span class='status-dot'></span> IPMVP Option C · AC Retrofit: 20°C → 24°C</span>
        <span class='student-pill'><strong>Muhamad Zaim Nazif Bin Mukharita</strong> &nbsp;|&nbsp; B112310328 &nbsp;|&nbsp; UTeM (PSM 2)</span>
    </div>
    <h1 class='hero-title'>AI Energy Savings Dashboard (M&V)</h1>
    <p class='hero-sub'>Measuring November electricity savings by comparing AI predicted baseline (AC at 20°C) vs actual usage (AC at 24°C)</p>
</div>
""",
    unsafe_allow_html=True,
)

if selected_model == "Random Forest":
    model_name = "Random Forest"
    active_baseline = total_baseline_rf
    active_savings = savings_rf
    active_pct = savings_pct_rf
    active_r2 = metrics["rf"]["r2"]
else:
    model_name = "XGBoost"
    active_baseline = total_baseline_xgb
    active_savings = savings_xgb
    active_pct = savings_pct_xgb
    active_r2 = metrics["xgb"]["r2"]

rm_saved = active_savings * tnb_tariff

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-cyan'>
            <div class='kpi-label'>Predicted Baseline ({model_name})</div>
            <div class='kpi-value kpi-value-cyan'>{active_baseline:.2f} kWh</div>
            <div class='kpi-meta'>Expected usage if AC stayed at 20°C</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-violet'>
            <div class='kpi-label'>Actual Usage (November)</div>
            <div class='kpi-value'>{total_actual:.2f} kWh</div>
            <div class='kpi-meta'>Real usage after raising AC to 24°C</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class='kpi-glass kpi-accent-emerald'>
            <div class='kpi-label'>Total Energy Saved</div>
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
            <div class='kpi-label'>Estimated Bill Savings</div>
            <div class='kpi-value kpi-value-amber'>RM {rm_saved:.2f}</div>
            <div class='kpi-meta'>Based on TNB rate RM {tnb_tariff:.3f} / kWh</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==========================================
# 5. THREE CLEAN, VIVA-READY TABS
# ==========================================
tab1, tab2, tab3 = st.tabs(
    [
        "📊 Energy Savings (M&V)",
        "🏆 Model Comparison & Factors",
        "🎛️ Live Energy Predictor",
    ]
)

# ------------------------------------------
# TAB 1: ENERGY SAVINGS VERIFICATION (M&V)
# ------------------------------------------
with tab1:
    c_xgb, c_rf = st.columns(2)
    with c_xgb:
        st.markdown(
            f"""
            <div class='panel-card'>
                <div class='panel-header'>
                    <div class='panel-title'>XGBoost Results</div>
                    <span class='panel-tag tag-emerald'>Main Model</span>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>Baseline</div><div class='val' style='color:#38BDF8;'>{total_baseline_xgb:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Actual</div><div class='val'>{total_actual:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Energy Saved</div><div class='val' style='color:#34D399;'>{savings_xgb:.2f} kWh ({savings_pct_xgb:.2f}%)</div></div>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>R² Score</div><div class='val'>{metrics['xgb']['r2']:.4f}</div></div>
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
                    <div class='panel-title'>Random Forest Results</div>
                    <span class='panel-tag tag-violet'>Comparison Model</span>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>Baseline</div><div class='val' style='color:#C4B5FD;'>{total_baseline_rf:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Actual</div><div class='val'>{total_actual:.2f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>Energy Saved</div><div class='val' style='color:#34D399;'>{savings_rf:.2f} kWh ({savings_pct_rf:.2f}%)</div></div>
                </div>
                <div class='mini-grid'>
                    <div class='mini-box'><div class='lbl'>R² Score</div><div class='val'>{metrics['rf']['r2']:.4f}</div></div>
                    <div class='mini-box'><div class='lbl'>MAE</div><div class='val'>{metrics['rf']['mae']:.4f} kWh</div></div>
                    <div class='mini-box'><div class='lbl'>RMSE</div><div class='val'>{metrics['rf']['rmse']:.4f} kWh</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class='note-box'>
            <strong>Key Finding:</strong> Raising the air-conditioner temperature from <strong>20°C to 24°C</strong> in November reduced electricity use
            from about <strong>207 kWh</strong> down to <strong>{total_actual:.2f} kWh</strong>. Both models agree very closely —
            <strong>XGBoost saved {savings_xgb:.2f} kWh ({savings_pct_xgb:.2f}%)</strong> and
            <strong>Random Forest saved {savings_rf:.2f} kWh ({savings_pct_rf:.2f}%)</strong>, with a tiny difference of only
            <strong>{abs(savings_rf - savings_xgb):.2f} kWh</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clean Baseline vs Actual Chart (matches Thesis Figures 4.19 & 4.20)
    ctrl_col1, ctrl_col2 = st.columns([1, 1.35])
    with ctrl_col1:
        chart_model = st.radio(
            "Model to show in chart:",
            ["XGBoost", "Random Forest", "Both Models"],
            horizontal=True,
        )
    with ctrl_col2:
        view_mode = st.radio(
            "Chart view:",
            ["Daily Line (Full Nov)", "Weekly Bar (4 Weeks)", "Hourly Line (First 7 Days)"],
            horizontal=True,
        )

    if view_mode == "Weekly Bar (4 Weeks)":
        weekly_tmp = ecm_data.copy()
        weekly_tmp["Week"] = pd.cut(
            weekly_tmp["Timestamp"].dt.day,
            bins=[0, 7, 14, 21, 31],
            labels=["Week 1 (1–7 Nov)", "Week 2 (8–14 Nov)", "Week 3 (15–21 Nov)", "Week 4 (22–30 Nov)"],
        )
        week_df = weekly_tmp.groupby("Week", observed=False, as_index=False)[
            ["Total_kWh_Used", "Predicted_Baseline_XGB", "Predicted_Baseline_RF"]
        ].sum()

        fig_mv = go.Figure()
        if chart_model in ("XGBoost", "Both Models"):
            fig_mv.add_trace(
                go.Bar(
                    x=week_df["Week"].astype(str),
                    y=week_df["Predicted_Baseline_XGB"],
                    name="Predicted Baseline (XGBoost)",
                    marker_color="#38BDF8",
                    text=[f"{v:.1f}" for v in week_df["Predicted_Baseline_XGB"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
        if chart_model in ("Random Forest", "Both Models"):
            fig_mv.add_trace(
                go.Bar(
                    x=week_df["Week"].astype(str),
                    y=week_df["Predicted_Baseline_RF"],
                    name="Predicted Baseline (Random Forest)",
                    marker_color="#A78BFA",
                    text=[f"{v:.1f}" for v in week_df["Predicted_Baseline_RF"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
        fig_mv.add_trace(
            go.Bar(
                x=week_df["Week"].astype(str),
                y=week_df["Total_kWh_Used"],
                name="Actual Usage (AC at 24°C)",
                marker_color="#10B981",
                text=[f"{v:.1f}" for v in week_df["Total_kWh_Used"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        max_w = float(week_df[["Total_kWh_Used", "Predicted_Baseline_XGB", "Predicted_Baseline_RF"]].max().max())
        fig_mv.update_layout(barmode="group")
        fig_mv.update_yaxes(title="Weekly Energy (kWh)", range=[0, max_w * 1.24])
        fig_mv.update_xaxes(title="")
        st.markdown("<div class='chart-title'>Baseline vs Actual Usage (Weekly Comparison — November)</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#94A3B8; font-size:12.5px; margin:-2px 0 8px 2px;'>Comparing total weekly electricity if AC stayed at 20°C (Baseline) vs actual usage at 24°C.</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            style_plotly(fig_mv, height=400, bottom_margin=78),
            use_container_width=True,
            config=PLOT_CONFIG,
        )
    else:
        if view_mode == "Daily Line (Full Nov)":
            plot_df = (
                ecm_data.assign(Period=ecm_data["Timestamp"].dt.floor("D"))
                .groupby("Period", as_index=False)[
                    ["Total_kWh_Used", "Predicted_Baseline_XGB", "Predicted_Baseline_RF"]
                ]
                .sum()
            )
            y_axis_title = "Daily Energy (kWh)"
            chart_title = "Baseline vs Actual Usage (Daily — Full November)"
        else:
            plot_df = ecm_data.head(168).rename(columns={"Timestamp": "Period"})
            y_axis_title = "Hourly Energy (kWh)"
            chart_title = "Baseline vs Actual Usage (Hourly — First 7 Days of November)"

        fig_mv = go.Figure()
        if chart_model == "Random Forest":
            fig_mv.add_trace(
                go.Scatter(
                    x=plot_df["Period"],
                    y=plot_df["Predicted_Baseline_RF"],
                    name="Predicted Baseline (RF, 20°C)",
                    mode="lines",
                    line=dict(color="#A78BFA", width=2.4, dash="dash"),
                )
            )
            fig_mv.add_trace(
                go.Scatter(
                    x=plot_df["Period"],
                    y=plot_df["Total_kWh_Used"],
                    name="Actual Usage (24°C) — Shaded = Saved",
                    mode="lines",
                    line=dict(color="#10B981", width=2.6),
                    fill="tonexty",
                    fillcolor="rgba(16, 185, 129, 0.22)",
                )
            )
        else:
            fig_mv.add_trace(
                go.Scatter(
                    x=plot_df["Period"],
                    y=plot_df["Predicted_Baseline_XGB"],
                    name="Predicted Baseline (XGB, 20°C)",
                    mode="lines",
                    line=dict(color="#38BDF8", width=2.4, dash="dash"),
                )
            )
            fig_mv.add_trace(
                go.Scatter(
                    x=plot_df["Period"],
                    y=plot_df["Total_kWh_Used"],
                    name="Actual Usage (24°C) — Shaded = Saved",
                    mode="lines",
                    line=dict(color="#10B981", width=2.6),
                    fill="tonexty",
                    fillcolor="rgba(16, 185, 129, 0.22)",
                )
            )
            if chart_model == "Both Models":
                fig_mv.add_trace(
                    go.Scatter(
                        x=plot_df["Period"],
                        y=plot_df["Predicted_Baseline_RF"],
                        name="Predicted Baseline (RF, 20°C)",
                        mode="lines",
                        line=dict(color="#A78BFA", width=2.0, dash="dot"),
                    )
                )

        fig_mv.update_yaxes(title=y_axis_title)
        st.markdown(f"<div class='chart-title'>{chart_title}</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='color:#94A3B8; font-size:12.5px; margin:-2px 0 8px 2px;'>Dashed line = Predicted Baseline (AC at 20°C) &nbsp;·&nbsp; Solid green line = Actual Usage (AC at 24°C) &nbsp;·&nbsp; Shaded green area = Energy Saved</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            style_plotly(fig_mv, height=410, bottom_margin=78),
            use_container_width=True,
            config=PLOT_CONFIG,
        )

    # Simple Bar Chart comparing total Baseline vs Actual
    comp_df = pd.DataFrame(
        {
            "Model": ["XGBoost", "XGBoost", "Random Forest", "Random Forest"],
            "Type": ["Predicted Baseline (20°C)", "Actual Usage (24°C)", "Predicted Baseline (20°C)", "Actual Usage (24°C)"],
            "Energy (kWh)": [total_baseline_xgb, total_actual, total_baseline_rf, total_actual],
        }
    )
    fig_bar = px.bar(
        comp_df,
        x="Model",
        y="Energy (kWh)",
        color="Type",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "Predicted Baseline (20°C)": "#38BDF8",
            "Actual Usage (24°C)": "#10B981",
        },
    )
    fig_bar.update_traces(textposition="outside", cliponaxis=False)
    fig_bar.update_yaxes(range=[0, max(total_baseline_xgb, total_baseline_rf) * 1.24])
    fig_bar.update_xaxes(title="")
    st.markdown("<div class='chart-title'>Total November Energy: Baseline vs Actual (kWh)</div>", unsafe_allow_html=True)
    st.plotly_chart(
        style_plotly(fig_bar, height=360, bottom_margin=72),
        use_container_width=True,
        config=PLOT_CONFIG,
    )

# ------------------------------------------
# TAB 2: ALL 5 MODELS COMPARISON & IMPORTANT FACTORS
# ------------------------------------------
with tab2:
    benchmark_df = pd.DataFrame(
        [
            {"Rank": 1, "Model": "Linear Regression", "R² Score": 0.9004, "RMSE (kWh)": 0.1397, "MAE (kWh)": 0.0481, "Shows Key Factors?": "Yes (Basic)", "Used for Final M&V?": "No (Benchmark)"},
            {"Rank": 2, "Model": "ANN (Neural Network)", "R² Score": 0.8978, "RMSE (kWh)": 0.1415, "MAE (kWh)": 0.0542, "Shows Key Factors?": "No (Black-Box)", "Used for Final M&V?": "No (Benchmark)"},
            {"Rank": 3, "Model": "SVR", "R² Score": 0.8823, "RMSE (kWh)": 0.1518, "MAE (kWh)": 0.0813, "Shows Key Factors?": "No (Black-Box)", "Used for Final M&V?": "No (Benchmark)"},
            {"Rank": 4, "Model": "XGBoost", "R² Score": 0.8787, "RMSE (kWh)": 0.1541, "MAE (kWh)": 0.0790, "Shows Key Factors?": "Yes (Clear)", "Used for Final M&V?": "Yes (Main Model)"},
            {"Rank": 5, "Model": "Random Forest", "R² Score": 0.8437, "RMSE (kWh)": 0.1750, "MAE (kWh)": 0.0565, "Shows Key Factors?": "Yes (Clear)", "Used for Final M&V?": "Yes (Comparison)"},
        ]
    )

    st.markdown(
        """
        <div class='note-box'>
            <strong>Why XGBoost & Random Forest Were Chosen:</strong> Five AI models were tested using July–August data for training and September–October data for testing.
            Although Linear Regression had the highest R² (0.9004), <strong>XGBoost (0.8787)</strong> and <strong>Random Forest (0.8437)</strong> were chosen for final M&V
            because they handle complex weather patterns and clearly show <strong>which factors affect energy use</strong> (ANN and SVR cannot explain this).
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns([1.08, 1])
    with m1:
        r2_plot_df = benchmark_df.sort_values("R² Score", ascending=True).copy()
        r2_plot_df["Role"] = r2_plot_df["Used for Final M&V?"].map(
            {
                "Yes (Main Model)": "Main Model",
                "Yes (Comparison)": "Comparison",
                "No (Benchmark)": "Benchmark",
            }
        )
        fig_r2 = px.bar(
            r2_plot_df,
            x="R² Score",
            y="Model",
            orientation="h",
            text_auto=".4f",
            color="Role",
            color_discrete_map={
                "Main Model": "#10B981",
                "Comparison": "#A78BFA",
                "Benchmark": "#475569",
            },
        )
        fig_r2.update_traces(textposition="outside", cliponaxis=False)
        fig_r2.update_xaxes(title="R² Score", range=[0.78, 0.945])
        fig_r2.update_yaxes(title="")
        st.markdown("<div class='chart-title'>Accuracy of All 5 Models (R² Score — Higher is Better)</div>", unsafe_allow_html=True)
        st.plotly_chart(
            style_plotly(fig_r2, height=370, hovermode="y unified", bottom_margin=78),
            use_container_width=True,
            config=PLOT_CONFIG,
        )

    with m2:
        imp_df = pd.DataFrame(
            {
                "Factor": [FEATURE_LABELS[f] for f in FEATURES],
                "XGBoost (%)": (model_xgb.feature_importances_ / model_xgb.feature_importances_.sum()) * 100,
                "Random Forest (%)": (model_rf.feature_importances_ / model_rf.feature_importances_.sum()) * 100,
            }
        ).sort_values("XGBoost (%)", ascending=True)

        fig_imp = go.Figure()
        fig_imp.add_trace(
            go.Bar(
                y=imp_df["Factor"],
                x=imp_df["XGBoost (%)"],
                name="XGBoost",
                orientation="h",
                marker_color="#10B981",
                text=[f"{v:.1f}%" for v in imp_df["XGBoost (%)"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_imp.add_trace(
            go.Bar(
                y=imp_df["Factor"],
                x=imp_df["Random Forest (%)"],
                name="Random Forest",
                orientation="h",
                marker_color="#A78BFA",
                text=[f"{v:.1f}%" for v in imp_df["Random Forest (%)"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_imp.update_layout(barmode="group")
        fig_imp.update_xaxes(title="Importance (%)", range=[0, 118])
        fig_imp.update_yaxes(title="")
        st.markdown("<div class='chart-title'>What Affects Energy Usage Most? (Feature Importance)</div>", unsafe_allow_html=True)
        st.plotly_chart(
            style_plotly(fig_imp, height=370, hovermode="y unified", bottom_margin=78),
            use_container_width=True,
            config=PLOT_CONFIG,
        )

    st.markdown("#### 📋 5-Model Test Results Table (FYP Table 4.11)")
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

# ------------------------------------------
# TAB 3: SIMPLE LIVE ENERGY PREDICTOR
# ------------------------------------------
with tab3:
    st.markdown(
        """
        <div class='note-box'>
            <strong>Live AI Demo:</strong> Change the room conditions below to see how much electricity (kWh) and cost (RM) the AI models predict for <strong>1 hour</strong> under normal baseline usage (AC at 20°C).
        </div>
        """,
        unsafe_allow_html=True,
    )

    in_col, out_col = st.columns([1, 1.1])
    with in_col:
        st.markdown(
            """
            <div class='panel-card-compact'>
                <div class='panel-title'>Room Condition Inputs</div>
                <span class='panel-tag tag-cyan'>Interactive Demo</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sim_temp = st.slider("Room / Outside Temperature (°C)", min_value=20.0, max_value=36.0, value=28.0, step=0.5)
        sim_occ_label = st.radio("Is anyone in the room?", ["Occupied (Yes)", "Empty (No)"], horizontal=True)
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
        sim_day = st.selectbox("Day of Week", list(day_map.keys()), index=2)
        sim_dow = day_map[sim_day]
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

    with out_col:
        st.markdown(
            """
            <div class='panel-card-compact'>
                <div class='panel-title'>Predicted Hourly Usage & Cost</div>
                <span class='panel-tag tag-emerald'>Live AI Output</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                f"""
                <div class='kpi-glass kpi-accent-emerald'>
                    <div class='kpi-label'>XGBoost (1 Hour)</div>
                    <div class='kpi-value kpi-value-emerald'>{pred_hr_xgb:.3f} kWh</div>
                    <div class='kpi-meta'>Cost: RM {pred_hr_xgb * tnb_tariff:.3f} / hour</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"""
                <div class='kpi-glass kpi-accent-violet'>
                    <div class='kpi-label'>Random Forest (1 Hour)</div>
                    <div class='kpi-value kpi-value-violet'>{pred_hr_rf:.3f} kWh</div>
                    <div class='kpi-meta'>Cost: RM {pred_hr_rf * tnb_tariff:.3f} / hour</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        state_text = "active cooling (AC running)" if sim_occ == 1 else "standby mode (very low power)"
        st.info(
            f"When the room is **{'occupied' if sim_occ == 1 else 'empty'}** at **{sim_temp:.1f}°C** on **{sim_day}**, "
            f"the room is in **{state_text}**, using around **{pred_hr_xgb:.3f} kWh/hour** (~**RM {pred_hr_xgb * tnb_tariff:.3f}/hr**)."
        )

# ==========================================
# 6. FOOTER
# ==========================================
st.markdown(
    """
<div class='footer-bar'>
    <strong>AI Energy Savings Dashboard (M&V)</strong> · IPMVP Option C · XGBoost & Random Forest<br>
    Final Year Project (PSM 2) — Universiti Teknikal Malaysia Melaka (UTeM) · Muhamad Zaim Nazif Bin Mukharita (B112310328)
</div>
""",
    unsafe_allow_html=True,
)
