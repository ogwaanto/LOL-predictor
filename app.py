"""
Esports Early-Game Match Predictor
Streamlit Deployment App — Phase 12

Run with: streamlit run app.py
Requires: models/ folder with trained artifacts from the capstone notebook
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page configuration ───────────────────────────────────────────────
st.set_page_config(
    page_title="LoL Early-Game Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        border: 1px solid #2a2a4a;
    }
    .win-box {
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 1rem 0;
    }
    .blue-win  { background: linear-gradient(135deg, #1a3a6e, #2a5298); color: #90c0ff; }
    .red-win   { background: linear-gradient(135deg, #6e1a1a, #982a2a); color: #ffa0a0; }
    .uncertain { background: linear-gradient(135deg, #2e2e2e, #4e4e4e); color: #cccccc; }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        border-bottom: 2px solid #4444aa;
        padding-bottom: 0.4rem;
        margin: 1.5rem 0 1rem;
    }
    .feature-tag {
        display: inline-block;
        background: #2a2a4a;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.8rem;
        margin: 2px;
        color: #aaaacc;
    }
    div[data-testid="stMetricValue"] { font-size: 1.6rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Load models and artifacts ────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Load trained models and metadata. Cached so they load only once."""
    artifacts = {}

    model_dir = "models"
    if not os.path.exists(model_dir):
        return None

    # Load all trained models
    model_files = {
        "Gradient Boosting":    "gradient_boosting_tuned.pkl",
        "Random Forest":        "random_forest_tuned.pkl",
        "Logistic Regression":  "logistic_regression_tuned.pkl",
        "Decision Tree":        "decision_tree_tuned.pkl",
    }
    artifacts["models"] = {}
    for name, fname in model_files.items():
        fpath = os.path.join(model_dir, fname)
        if os.path.exists(fpath):
            artifacts["models"][name] = joblib.load(fpath)

    # Load feature names
    feat_path = os.path.join(model_dir, "feature_names.json")
    if os.path.exists(feat_path):
        with open(feat_path) as f:
            artifacts["feature_names"] = json.load(f)

    # Load optimal threshold
    thresh_path = os.path.join(model_dir, "optimal_threshold.json")
    if os.path.exists(thresh_path):
        with open(thresh_path) as f:
            artifacts["threshold"] = json.load(f).get("threshold", 0.5)
    else:
        artifacts["threshold"] = 0.5

    return artifacts


artifacts = load_artifacts()


# ── Sidebar: model selection and settings ───────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    if artifacts and artifacts.get("models"):
        available_models = list(artifacts["models"].keys())
        selected_model = st.selectbox(
            "Prediction model",
            available_models,
            index=0,
            help="Gradient Boosting has the highest test AUC (≈0.855)"
        )
        st.markdown(f"**Model accuracy benchmark:**")
        model_metrics = {
            "Gradient Boosting":   ("~77.4%", "~0.855"),
            "Random Forest":       ("~76.2%", "~0.843"),
            "Logistic Regression": ("~73.6%", "~0.814"),
            "Decision Tree":       ("~71.2%", "~0.774"),
        }
        acc, auc = model_metrics.get(selected_model, ("N/A", "N/A"))
        col1, col2 = st.columns(2)
        col1.metric("Accuracy", acc)
        col2.metric("ROC-AUC", auc)
    else:
        selected_model = None
        st.warning(
            "No models found.\n\n"
            "Run the capstone notebook first to generate:\n"
            "`models/gradient_boosting_tuned.pkl`"
        )

    st.markdown("---")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.30,
        max_value=0.70,
        value=float(artifacts["threshold"]) if artifacts else 0.50,
        step=0.01,
        help="Probability cutoff for predicting blue win. "
             "Default is optimized for F1 score.",
    )

    st.markdown("---")
    st.markdown(
        "**About this app**\n\n"
        "Predicts League of Legends match outcomes from "
        "10-minute early-game statistics.\n\n"
        "Dataset: Diamond Ranked (Kaggle)\n\n"
        "Phase 12 of the Esports ML Capstone"
    )


# ── Main layout ──────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎮 LoL Early-Game Match Predictor</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Enter 10-minute stats → get win probability</div>',
    unsafe_allow_html=True
)

# ── Input form ───────────────────────────────────────────────────────
st.markdown('<div class="section-header">📊 Match Statistics at 10 Minutes</div>',
            unsafe_allow_html=True)

with st.form("match_input_form"):
    tab_eco, tab_combat, tab_obj, tab_vision = st.tabs([
        "💰 Economy", "⚔️ Combat", "🐉 Objectives", "👁️ Vision"
    ])

    # ── Economy tab ─────────────────────────────────────────────────
    with tab_eco:
        st.caption("Gold and experience advantage are the strongest predictors.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🔵 Blue team**")
            blue_gold_diff = st.number_input(
                "Gold difference (blue − red)", -6000, 6000, 0, 50,
                help="Positive = blue team gold lead. "
                     "Most important feature in the model."
            )
            blue_exp_diff = st.number_input(
                "Experience difference (blue − red)", -4000, 4000, 0, 50,
                help="Positive = blue team XP lead."
            )
            blue_minions = st.number_input(
                "Total minions killed (blue)", 0, 500, 145, 5,
                help="Sum of CS for all 5 blue players at 10 min."
            )
        with c2:
            st.markdown("**🔴 Red team**")
            st.info("Gold diff and Exp diff already encode both sides.\n\n"
                    "Remaining fields are absolute red-team stats.")
            red_minions = st.number_input(
                "Total minions killed (red)", 0, 500, 145, 5
            )
            blue_avg_level = st.number_input(
                "Blue avg champion level", 1.0, 10.0, 6.0, 0.1,
                help="Average level across 5 blue players (typically 5–8 at 10 min)."
            )

    # ── Combat tab ──────────────────────────────────────────────────
    with tab_combat:
        st.caption("Kills matter less than economy — but first blood can snowball.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🔵 Blue team**")
            blue_kills   = st.slider("Blue kills",   0, 20, 3)
            blue_deaths  = st.slider("Blue deaths",  0, 20, 3)
            blue_assists = st.slider("Blue assists",  0, 30, 5)
            blue_fb = st.radio(
                "First blood",
                options=[0, 1],
                format_func=lambda x: "Blue team drew first blood" if x == 1
                                      else "Red team drew first blood",
                horizontal=True
            )
        with c2:
            st.markdown("**🔴 Red team**")
            red_kills   = st.slider("Red kills",   0, 20, 3)
            red_deaths  = st.slider("Red deaths",  0, 20, 3)
            red_assists = st.slider("Red assists",  0, 30, 5)

    # ── Objectives tab ───────────────────────────────────────────────
    with tab_obj:
        st.caption("Dragon and herald control — especially combined with a gold lead.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🔵 Blue team**")
            blue_dragons = st.selectbox("Dragons killed (blue)", [0, 1, 2], 0)
            blue_heralds = st.selectbox("Heralds killed (blue)", [0, 1], 0)
            blue_towers  = st.selectbox("Towers destroyed (blue)", [0, 1, 2, 3], 0)
        with c2:
            st.markdown("**🔴 Red team**")
            red_dragons = st.selectbox("Dragons killed (red)", [0, 1, 2], 0)
            red_heralds = st.selectbox("Heralds killed (red)", [0, 1], 0)
            red_towers  = st.selectbox("Towers destroyed (red)", [0, 1, 2, 3], 0)

    # ── Vision tab ──────────────────────────────────────────────────
    with tab_vision:
        st.caption(
            "Vision metrics are weak at 10 min (ranked low by feature importance), "
            "but are included for completeness."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🔵 Blue team**")
            blue_wards_placed    = st.slider("Wards placed (blue)",    0, 30, 10)
            blue_wards_destroyed = st.slider("Wards destroyed (blue)", 0, 20, 3)
            blue_vision_score    = st.slider("Vision score (blue)",    0, 80, 25)
        with c2:
            st.markdown("**🔴 Red team**")
            red_wards_placed    = st.slider("Wards placed (red)",    0, 30, 10)
            red_wards_destroyed = st.slider("Wards destroyed (red)", 0, 20, 3)
            red_vision_score    = st.slider("Vision score (red)",    0, 80, 25)

    submitted = st.form_submit_button(
        "🔮 Predict match outcome",
        use_container_width=True,
        type="primary"
    )


# ── Feature construction (mirrors Phase 5 engineering) ──────────────
def build_features(inputs: dict) -> dict:
    """Reconstruct all engineered features from raw form inputs."""
    f = {}

    # Raw inputs still present after Phase 5 drops
    f["blueGoldDiff"]         = inputs["blue_gold_diff"]
    f["blueExperienceDiff"]   = inputs["blue_exp_diff"]
    f["blueTotalMinionsKilled"] = inputs["blue_minions"]
    f["redTotalMinionsKilled"]  = inputs["red_minions"]
    f["blueDeaths"]   = inputs["blue_deaths"]
    f["redDeaths"]    = inputs["red_deaths"]
    f["blueAssists"]  = inputs["blue_assists"]
    f["redAssists"]   = inputs["red_assists"]
    f["blueFirstBlood"] = inputs["blue_fb"]

    # Vision
    f["blueWardsDestroyed"] = inputs["blue_wards_destroyed"]
    f["redWardsPlaced"]     = inputs["red_wards_placed"]
    f["redWardsDestroyed"]  = inputs["red_wards_destroyed"]
    f["blueVisionScore"]    = inputs["blue_vision_score"]
    f["redVisionScore"]     = inputs["red_vision_score"]

    # Engineered: kill ratio
    total_kills = inputs["blue_kills"] + inputs["red_kills"]
    f["blueKillRatio"] = (inputs["blue_kills"] / total_kills
                          if total_kills > 0 else 0.5)

    # Engineered: vision dominance
    total_wards = inputs["blue_wards_placed"] + inputs["red_wards_placed"]
    f["blueVisionDominance"] = (inputs["blue_wards_placed"] / total_wards
                                 if total_wards > 0 else 0.5)

    # Engineered: CS dominance
    total_cs = inputs["blue_minions"] + inputs["red_minions"]
    f["blueCSDominance"] = (inputs["blue_minions"] / total_cs
                             if total_cs > 0 else 0.5)

    # Engineered: objective dominance
    f["blueObjectiveDominance"] = (
        (inputs["blue_dragons"] - inputs["red_dragons"])  * 2.0 +
        (inputs["blue_heralds"] - inputs["red_heralds"])  * 1.5 +
        (inputs["blue_towers"]  - inputs["red_towers"])   * 3.0
    )

    # Engineered: kill participation
    f["blueKillParticipation"] = (
        (inputs["blue_kills"] + inputs["blue_assists"]) /
        (inputs["blue_kills"] * 5)
        if inputs["blue_kills"] > 0 else 0
    )

    # Engineered: interaction terms
    f["blueGoldDragonInteraction"]   = (inputs["blue_gold_diff"] *
                                         inputs["blue_dragons"])
    f["blueFirstBloodGoldSynergy"]   = (inputs["blue_fb"] *
                                         inputs["blue_gold_diff"])

    return f


# ── Probability gauge chart ──────────────────────────────────────────
def draw_gauge(probability: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 2.8),
                           subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#0e1117")

    # Full arc background
    theta = np.linspace(np.pi, 0, 200)
    ax.fill_between(theta, 0.7, 1.0, alpha=0.15, color="gray")

    # Colored fill up to probability
    end_angle = np.pi - probability * np.pi
    theta_fill = np.linspace(np.pi, end_angle, 200)

    if probability >= threshold:
        color = "#4488ff"
    elif probability <= (1 - threshold):
        color = "#ff4444"
    else:
        color = "#aaaaaa"

    ax.fill_between(theta_fill, 0.7, 1.0, alpha=0.85, color=color)

    # Needle
    needle_angle = np.pi - probability * np.pi
    ax.plot([needle_angle, needle_angle], [0, 0.65],
            color="white", linewidth=2.5, solid_capstyle="round")
    ax.scatter([needle_angle], [0], s=60, color="white", zorder=5)

    # Label
    ax.text(np.pi / 2, 0.35, f"{probability:.1%}",
            ha="center", va="center", fontsize=18, fontweight="bold",
            color="white")
    ax.text(np.pi / 2, 0.10, "blue win probability",
            ha="center", va="center", fontsize=9, color="#888888")

    # Axis formatting
    ax.set_ylim(0, 1.1)
    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_xlim(0, np.pi)
    ax.axis("off")

    # Tick labels
    for angle, label in [(np.pi, "0%"), (np.pi/2, "50%"), (0, "100%")]:
        ax.text(angle, 1.12, label, ha="center", va="center",
                fontsize=8, color="#666666")

    plt.tight_layout(pad=0)
    return fig


# ── Prediction results ───────────────────────────────────────────────
if submitted and artifacts and selected_model:
    user_inputs = {
        "blue_gold_diff":      blue_gold_diff,
        "blue_exp_diff":       blue_exp_diff,
        "blue_minions":        blue_minions,
        "red_minions":         red_minions,
        "blue_avg_level":      blue_avg_level,
        "blue_kills":          blue_kills,
        "blue_deaths":         blue_deaths,
        "blue_assists":        blue_assists,
        "blue_fb":             blue_fb,
        "red_kills":           red_kills,
        "red_deaths":          red_deaths,
        "red_assists":         red_assists,
        "blue_dragons":        blue_dragons,
        "blue_heralds":        blue_heralds,
        "blue_towers":         blue_towers,
        "red_dragons":         red_dragons,
        "red_heralds":         red_heralds,
        "red_towers":          red_towers,
        "blue_wards_placed":   blue_wards_placed,
        "blue_wards_destroyed":blue_wards_destroyed,
        "blue_vision_score":   blue_vision_score,
        "red_wards_placed":    red_wards_placed,
        "red_wards_destroyed": red_wards_destroyed,
        "red_vision_score":    red_vision_score,
    }

    features_dict = build_features(user_inputs)
    feature_names_loaded = artifacts.get("feature_names", list(features_dict.keys()))

    # Build a row aligned to training feature order
    row = {k: features_dict.get(k, 0.0) for k in feature_names_loaded}
    X_input = pd.DataFrame([row])[feature_names_loaded]

    model = artifacts["models"][selected_model]

    try:
        prob_blue = model.predict_proba(X_input)[0][1]
        prob_red  = 1.0 - prob_blue
        prediction = 1 if prob_blue >= threshold else 0

        st.markdown("---")
        st.markdown('<div class="section-header">🔮 Prediction Result</div>',
                    unsafe_allow_html=True)

        col_gauge, col_verdict = st.columns([1, 1])

        with col_gauge:
            fig_gauge = draw_gauge(prob_blue)
            st.pyplot(fig_gauge, use_container_width=True)
            plt.close(fig_gauge)

        with col_verdict:
            if prob_blue >= threshold:
                verdict_class = "blue-win"
                verdict_text  = "🔵 Blue team wins"
                conf_label    = "Confidence"
                conf_value    = f"{prob_blue:.1%}"
            elif prob_blue <= (1 - threshold):
                verdict_class = "red-win"
                verdict_text  = "🔴 Red team wins"
                conf_label    = "Confidence"
                conf_value    = f"{prob_red:.1%}"
            else:
                verdict_class = "uncertain"
                verdict_text  = "⚪ Uncertain"
                conf_label    = "Margin"
                conf_value    = f"±{abs(prob_blue - 0.5):.1%}"

            st.markdown(
                f'<div class="win-box {verdict_class}">{verdict_text}</div>',
                unsafe_allow_html=True
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Blue win %", f"{prob_blue:.1%}")
            m2.metric("Red win %",  f"{prob_red:.1%}")
            m3.metric("Threshold",  f"{threshold:.2f}")

            st.caption(
                f"Model: **{selected_model}** · "
                f"Threshold: {threshold:.2f} (F1-optimized)"
            )

        # ── All model comparison ─────────────────────────────────────
        st.markdown('<div class="section-header">📈 All Models Comparison</div>',
                    unsafe_allow_html=True)

        comparison_data = []
        for mname, mmodel in artifacts["models"].items():
            try:
                p = mmodel.predict_proba(X_input)[0][1]
                comparison_data.append({
                    "Model": mname,
                    "Blue win %": f"{p:.1%}",
                    "Red win %":  f"{1-p:.1%}",
                    "Prediction": "🔵 Blue" if p >= threshold else "🔴 Red",
                    "Confidence": f"{max(p, 1-p):.1%}",
                })
            except Exception:
                pass

        if comparison_data:
            comp_df = pd.DataFrame(comparison_data).set_index("Model")
            st.dataframe(comp_df, use_container_width=True)

        # ── Key feature contribution summary ────────────────────────
        st.markdown('<div class="section-header">🔍 Feature Snapshot</div>',
                    unsafe_allow_html=True)

        snapshot_cols = st.columns(4)
        snapshot_items = [
            ("💰 Gold diff",      blue_gold_diff,
             "positive favors blue" if blue_gold_diff >= 0 else "red gold lead"),
            ("📈 Exp diff",       blue_exp_diff,
             "positive favors blue" if blue_exp_diff >= 0 else "red XP lead"),
            ("🐉 Obj score",
             (blue_dragons - red_dragons)*2 + (blue_heralds - red_heralds)*1.5 +
             (blue_towers  - red_towers)*3.0,
             "blue objective lead" if
             (blue_dragons - red_dragons)*2 + (blue_heralds - red_heralds)*1.5 +
             (blue_towers  - red_towers)*3.0 > 0 else "red objective lead"),
            ("⚔️ Kill ratio",
             f"{features_dict.get('blueKillRatio', 0.5):.2f}",
             "blue kill dominance" if
             features_dict.get("blueKillRatio", 0.5) > 0.5 else "red kill dominance"),
        ]
        for col, (label, value, note) in zip(snapshot_cols, snapshot_items):
            col.metric(label, value, note)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info(
            "Make sure the feature names in your saved model match those "
            "generated by the capstone notebook. Check `models/feature_names.json`."
        )

elif submitted and not artifacts:
    st.error(
        "Models not found. "
        "Run the capstone notebook (Phases 1–11) first to generate the `models/` folder."
    )

# ── Footer ───────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Esports Early-Game Match Predictor · "
    "League of Legends Diamond Ranked Games (10 min) · "
    "Capstone Project Phase 12"
)
