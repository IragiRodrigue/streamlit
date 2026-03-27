import streamlit as st
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import get_experiment_count, get_model_list, get_active_model_record, get_all_experiments


# traduction fr to en for textes ui

def _card(col, label, val, cls="info"):
    col.markdown(
        f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
        unsafe_allow_html=True
    )


def show():
    st.title("🧵 ElectroSpin Lab")
    st.markdown("**ML Platform for Predicting Nanofiber Diameter**")
    st.markdown("---")

    n_exp    = get_experiment_count()
    models   = get_model_list()
    active   = get_active_model_record()
    df       = get_all_experiments()

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    _card(c1, "Experiments", n_exp, "info")

    n_poly = df["polymer_1"].nunique() if "polymer_1" in df.columns and not df.empty else "—"
    _card(c2, "Polymers", n_poly, "info")
    _card(c3, "Trained Models", len(models), "info")

    if active:
        r2  = active.get("r2_test")
        cls = "good" if r2 and r2 > 0.80 else "warn" if r2 and r2 > 0.60 else "bad"
        _card(c4, "Active Model R²", f"{r2:.3f}" if r2 else "—", cls)
    else:
        _card(c4, "Active Model", "None", "bad")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 🚀 Recommended Workflow")
        steps = [
            ("📥", "Data Entry",  "Enter your experiments or import a CSV"),
            ("📊", "Dataset",         "Check the quality and distribution"),
            ("🤖", "Training",    "Launch an ML model (Random Forest recommended)"),
            ("🔮", "Predictions",     "Predict the diameter before each experiment"),
            ("📈", "Analysis",         "Compare the runs and analyze the features"),
        ]
        for icon, title, desc in steps:
            st.markdown(f"""
            <div class="highlight" style="margin-bottom:0.5rem;display:flex;gap:0.8rem;align-items:flex-start;">
              <span style="font-size:1.3rem">{icon}</span>
              <div><b style="color:#e6edf3">{title}</b><br>
              <span style="color:#8b949e;font-size:0.9rem">{desc}</span></div>
            </div>""", unsafe_allow_html=True)

    with col_right:
        st.markdown("### 📋 Latest Experiments")
        if df.empty:
            st.info("No experiments recorded. Start by entering some data.")
        else:
            show_cols = [c for c in ["sample_id","polymer_1","solvent_1",
                                     "voltage_kv","diameter_um","created_at"]
                         if c in df.columns]
            st.dataframe(df[show_cols].head(8), width="stretch", hide_index=True)

    # ── Modèle actif détails ──────────────────────────────────────────────────
    if active:
        st.markdown("---")
        st.markdown("### 🤖 Active Model — Details")
        c1,c2,c3,c4,c5 = st.columns(5)
        _card(c1, "Algorithm",    active.get("algorithm","—").upper())
        _card(c2, "R² Test",       f"{active['r2_test']:.4f}" if active.get("r2_test") else "—",
              "good" if active.get("r2_test",0)>0.8 else "warn")
        _card(c3, "RMSE test",     f"{active['rmse_test']:.4f}" if active.get("rmse_test") else "—")
        _card(c4, "CV R²",         f"{active['cv_r2_mean']:.4f}" if active.get("cv_r2_mean") else "—")
        _card(c5, "Samples",  f"{active.get('n_train','?')} / {active.get('n_test','?')}")