"""
pages/predictions.py — Outil principal du labo.
Prédire le diamètre AVANT de faire l'expérience.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import (load_active_pipeline, get_all_experiments,
                log_prediction, get_predictions_log,
                get_active_model_record, POLYMER_OPTIONS, SOLVENT_OPTIONS)
from ml.features import build_prediction_input, FEATURES
from ml.framework import MLFramework
from db import MODELS_DIR

# traduction fr to en for textes ui

def _card(col, label, val, cls="info"):
    col.markdown(f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
                 unsafe_allow_html=True)


def show():
    st.title(" Predictions")

    pipeline, features, rec = load_active_pipeline()
    if pipeline is None:
        st.warning("No active model. Please train a model first (Training page).")
        return

    m = rec or {}
    c1,c2,c3,c4 = st.columns(4)
    r2t = m.get("r2_test")
    _card(c1, "Active Model",   (m.get("algorithm","—") or "—").upper())
    _card(c2, "R² Test",        f"{r2t:.4f}" if r2t else "—",
          "good" if r2t and r2t>0.8 else "warn")
    _card(c3, "RMSE test",      f"{m.get('rmse_test',0):.4f}" if m.get("rmse_test") else "—")
    _card(c4, "Trained on",   f"{m.get('n_train','?')} experiments")

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "🔮 Single Prediction",
        "📊 Sensitivity Analysis",
        "🗂️ Predictions History",
    ])

    fw = MLFramework(models_dir=MODELS_DIR)

    with tab1: _single(pipeline, features, fw, m)
    with tab2: _sensitivity(pipeline, features, fw)
    with tab3: _history()


# ─────────────────────────────────────────────────────────────────────────────
def _single(pipeline, features, fw, rec):
    st.markdown("### Enter the parameters for your next experiment and predict the fiber diameter.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🧪 Formulation**")
        p1  = st.selectbox("Polymer 1",  POLYMER_OPTIONS, key="s_p1")
        p1r = st.number_input("Ratio P1 (%w/w)", 0.1, 100.0, 10.0, 0.5, key="s_p1r")
        p2  = st.selectbox("Polymer 2",  ["NONE"]+POLYMER_OPTIONS, key="s_p2")
        p2r = st.number_input("Ratio P2 (%w/w)", 0.0, 100.0, 0.0, 0.5, key="s_p2r")
        s1  = st.selectbox("Solvent 1",   SOLVENT_OPTIONS, key="s_s1")
        s1r = st.number_input("Fraction solvent 1", 0.0, 1.0, 1.0, 0.05, key="s_s1r")
        s2  = st.selectbox("Solvent 2",   ["NONE"]+SOLVENT_OPTIONS, key="s_s2")
        s2r = st.number_input("Fraction solvent 2", 0.0, 1.0, 0.0, 0.05, key="s_s2r")

    with c2:
        st.markdown("**⚡ Process**")
        voltage  = st.number_input("Voltage (kV)",     0.1, 50.0, 15.0, 0.5, key="s_v")
        flow     = st.number_input("Flow Rate (mL/h)",     0.01, 10.0, 0.5, 0.05, key="s_f")
        distance = st.number_input("Distance (cm)",    1.0, 50.0, 15.0, 0.5, key="s_d")
        st.markdown("**🔬 Solution Properties (Optional)**")
        sol_visc = st.number_input("Viscosity (cP)",        0.0, value=0.0, key="s_sv")
        sol_cond = st.number_input("Conductivity",          0.0, value=0.0, key="s_sc")
        sol_st   = st.number_input("Surface Tension (mN/m)",0.0, value=0.0, key="s_ss")
        operator = st.text_input("Operator", key="s_op")

    if not st.button("🔮 Predict Fiber Diameter", type="primary"):
        return

    params = {
        "polymer_1":          p1.upper().strip(),
        "polymer_2":          (p2 or "NONE").upper().strip(),
        "polymer_1_ratio_ww": p1r,
        "polymer_2_ratio_ww": p2r,
        "solvent_1":          s1.upper().strip(),
        "solvent_2":          (s2 or "NONE").upper().strip(),
        "solvent_ratio_1":    s1r,
        "solvent_ratio_2":    s2r,
        "voltage_kv":         voltage,
        "distance_cm":        distance,
        "flow_rate_ml_hr":    flow,
        "solution_viscosity": sol_visc or None,
        "solution_conductivity": sol_cond or None,
        "solution_surface_tension": sol_st or None,
    }

    try:
        X_in = build_prediction_input(params)
        d_pred, log_pred = fw.predict_diameter(pipeline, features, X_in)
        d = float(d_pred[0])

        log_prediction(rec.get("name","?"), params, d, operator or None)

        st.markdown("---")
        st.markdown("###  Expected Result")

        _, mid, _ = st.columns([1,2,1])
        with mid:
            r2t = rec.get("r2_test")
            cls_color = "#3fb950" if r2t and r2t>0.8 else "#d29922"
            st.markdown(f"""
            <div style="text-align:center;padding:2rem 1rem;
                background:#161b22;border-radius:14px;
                border:2px solid {cls_color};">
              <div style="color:#8b949e;font-size:0.9rem;text-transform:uppercase;letter-spacing:.08em;">
                Predicted Diameter
              </div>
              <div style="color:#e6edf3;font-size:3.8rem;font-weight:700;line-height:1.1;margin:.4rem 0 .2rem;">
                {d:.4f}
              </div>
              <div style="color:{cls_color};font-size:1.3rem;font-weight:500;">µm</div>
              <div style="color:#484f58;font-size:0.8rem;margin-top:.5rem;">
                log(d) = {float(log_pred[0]):.4f}
              </div>
            </div>""", unsafe_allow_html=True)

        # Contexte dataset
        df_exp = get_all_experiments()
        if "diameter_um" in df_exp.columns and not df_exp.empty:
            diam_all = df_exp["diameter_um"].dropna()
            pct = float((diam_all < d).mean() * 100)
            st.markdown(f"""
            <div class="highlight" style="margin-top:1rem;">
              The predicted value <b>{d:.4f} µm</b> is higher than <b>{pct:.0f}%</b>
              of the recorded experiments
              (min {diam_all.min():.4f} — mean {diam_all.mean():.4f} — max {diam_all.max():.4f} µm).
            </div>""", unsafe_allow_html=True)

            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=d,
                number={"suffix":" µm","font":{"color":"#e6edf3","size":28}},
                gauge={
                    "axis":{"range":[float(diam_all.min()), float(diam_all.max())],
                            "tickcolor":"#8b949e"},
                    "bar":{"color":cls_color},
                    "bgcolor":"#161b22",
                    "steps":[
                        {"range":[float(diam_all.min()), float(diam_all.quantile(.33))],
                         "color":"#0d1117"},
                        {"range":[float(diam_all.quantile(.33)), float(diam_all.quantile(.66))],
                         "color":"#161b22"},
                        {"range":[float(diam_all.quantile(.66)), float(diam_all.max())],
                         "color":"#1c2128"},
                    ],
                    "threshold":{"line":{"color":"#f85149","width":3},
                                 "thickness":0.75,"value":d},
                },
                title={"text":"Position in the dataset","font":{"color":"#8b949e","size":13}}
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#c9d1d9",height=260)
            st.plotly_chart(fig, width="stretch")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        import traceback; st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
def _sensitivity(pipeline, features, fw):
    st.markdown("### Sensitivity Analysis")
    st.markdown("Vary a parameter to see its effect on the predicted fiber diameter.")

    c1,c2 = st.columns(2)
    with c1:
        p1  = st.selectbox("Polymer 1",  POLYMER_OPTIONS, key="sens_p1")
        p1r = st.number_input("Ratio P1 (%w/w)", 0.1, 100.0, 10.0, key="sens_p1r")
        s1  = st.selectbox("Solvent 1",   SOLVENT_OPTIONS, key="sens_s1")
        s1r = st.number_input("Fraction solvent 1", 0.0, 1.0, 1.0, key="sens_s1r")
    with c2:
        voltage  = st.number_input("Voltage (kV)",  0.1, 50.0, 15.0, key="sens_v")
        flow     = st.number_input("Flow Rate (mL/h)",  0.01, 10.0, 0.5,  key="sens_f")
        distance = st.number_input("Distance (cm)", 1.0, 50.0, 15.0, key="sens_d")

    st.markdown("---")
    PARAM_LABELS = {
        "voltage_kv":         "Voltage (kV)",
        "flow_rate_ml_hr":    "Flow Rate (mL/h)",
        "distance_cm":        "Distance (cm)",
        "polymer_1_ratio_ww": "Ratio Polymer (%w/w)",
        "solvent_ratio_1":    "Fraction solvent 1",
    }
    vary = st.selectbox("Parameter to vary",
                        list(PARAM_LABELS.keys()),
                        format_func=lambda x: PARAM_LABELS[x])

    cr1,cr2,cr3 = st.columns(3)
    with cr1: vmin = st.number_input("Min", value=5.0, key="sv_min")
    with cr2: vmax = st.number_input("Max", value=25.0, key="sv_max")
    with cr3: npts = st.slider("Points", 5, 60, 20)

    # Multi-paramètre optionnel
    with st.expander("🔁 Compare two conditions (optional)"):
        compare = st.checkbox("Activate comparison", key="compare_cond")
        if compare:
            vary2 = st.selectbox("Second parameter to vary",
                                  list(PARAM_LABELS.keys()),
                                  format_func=lambda x: PARAM_LABELS[x], key="sv2")
            val2  = st.number_input("Value of the second condition", value=10.0, key="sv2v")
        else:
            vary2 = val2 = None

    if not st.button("Generate", type="primary"):
        return

    base = {
        "polymer_1":          p1.upper(),
        "polymer_2":          "NONE",
        "polymer_1_ratio_ww": p1r,
        "polymer_2_ratio_ww": 0.0,
        "solvent_1":          s1.upper(),
        "solvent_2":          "NONE",
        "solvent_ratio_1":    s1r,
        "solvent_ratio_2":    0.0,
        "voltage_kv":         voltage,
        "flow_rate_ml_hr":    flow,
        "distance_cm":        distance,
        "solution_viscosity": None,
        "solution_conductivity": None,
        "solution_surface_tension": None,
    }

    vals = np.linspace(vmin, vmax, npts)

    def _run_curve(params_base, vary_key, values):
        results = []
        for v in values:
            row = {**params_base, vary_key: v}
            try:
                X_in = build_prediction_input(row)
                d, _ = fw.predict_diameter(pipeline, features, X_in)
                results.append(float(d[0]))
            except Exception:
                results.append(np.nan)
        return results

    with st.spinner("Calcul en cours…"):
        diams = _run_curve(base, vary, vals)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=vals, y=diams, mode="lines+markers",
        name="Condition 1",
        line=dict(color="#388bfd", width=2),
        marker=dict(size=7),
        hovertemplate=f"{PARAM_LABELS[vary]}: %{{x:.2f}}<br>Diameter: %{{y:.4f}} µm<extra></extra>",
    ))

    if compare and vary2:
        base2 = {**base, vary2: val2}
        diams2 = _run_curve(base2, vary, vals)
        fig.add_trace(go.Scatter(
            x=vals, y=diams2, mode="lines+markers",
            name=f"Condition 2 ({PARAM_LABELS[vary2]}={val2})",
            line=dict(color="#f85149", width=2, dash="dash"),
            marker=dict(size=7),
        ))

    fig.update_layout(
        title=f"Effect of « {PARAM_LABELS[vary]} » on the predicted diameter",
        xaxis_title=PARAM_LABELS[vary],
        yaxis_title="Predicted Diameter (µm)",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", height=430,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, width="stretch")

    # Résumé
    valid = [d for d in diams if not np.isnan(d)]
    if valid:
        c1,c2,c3 = st.columns(3)
        imin = int(np.nanargmin(diams))
        imax = int(np.nanargmax(diams))
        c1.metric("Min Predicted", f"{min(valid):.4f} µm",
                  f"at {PARAM_LABELS[vary]} = {vals[imin]:.2f}")
        c2.metric("Max Predicted", f"{max(valid):.4f} µm",
                  f"at {PARAM_LABELS[vary]} = {vals[imax]:.2f}")
        c3.metric("Variation", f"{max(valid)-min(valid):.4f} µm")

        df_export = pd.DataFrame({PARAM_LABELS[vary]:vals, "diameter_um_pred":diams})
        st.download_button("📥 Export", df_export.to_csv(index=False).encode(),
                           "sensitivity.csv","text/csv")


# ─────────────────────────────────────────────────────────────────────────────
def _history():
    st.markdown("### History of Predictions")
    df = get_predictions_log()
    if df.empty:
        st.info("No predictions recorded.")
        return

    st.dataframe(df[["id","created_at","model_name","predicted_um","operator"]
                   ].rename(columns={
                       "id":"ID","created_at":"Date","model_name":"Model",
                       "predicted_um":"Predicted Diameter (µm)","operator":"Operator",
                   }), width="stretch", hide_index=True)

    if "predicted_um" in df.columns and len(df) > 1:
        fig = px.line(df.sort_values("id"), x="created_at", y="predicted_um",
                      title="Evolution of Predictions Over Time",
                      labels={"created_at":"Date","predicted_um":"Predicted Diameter (µm)"},
                      markers=True)
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font_color="#c9d1d9")
        st.plotly_chart(fig, width="stretch")

    st.download_button("📥 Export", df.to_csv(index=False).encode(),
                       "predictions_log.csv","text/csv")