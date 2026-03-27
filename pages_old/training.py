import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import (experiments_to_ml_df, register_model, get_model_list,
                set_active_model, get_active_model_record, MODELS_DIR)
from ml.framework import MLFramework, ALGORITHM_NAMES, RECOMMENDED_CONFIGS
from ml.features import preprocess_for_training

# traduction fr to en for textes ui
def _card(col, label, val, cls="info"):
    col.markdown(f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
                 unsafe_allow_html=True)


def show():
    st.title("🤖 Training")
    tab1, tab2 = st.tabs(["🚀 New Run", "📋 History"])
    with tab1: _new_run()
    with tab2: _history()


# ─────────────────────────────────────────────────────────────────────────────
def _new_run():
    df_raw = experiments_to_ml_df()
    if df_raw.empty:
        st.warning("No experiments available. Please add data first.")
        return

    st.markdown(f"**Dataset : {len(df_raw)} experiments available**")
    st.markdown("---")

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### Configuration")
        algorithm = st.selectbox(
            "Algorithm",
            list(ALGORITHM_NAMES.keys()),
            format_func=lambda x: ALGORITHM_NAMES[x],
            index=0,
        )
        scaler = st.selectbox("Scaler",
            ["standard","minmax","robust","power","quantile","none"])
        test_size = st.slider("Test set (%)", 15, 35, 20, 5) / 100

    with c2:
        st.markdown("#### Hyperparameter search")
        cv_folds = st.slider("Folds GroupKFold", 3, 8, 5)
        n_iter   = st.slider("Iterations RandomizedSearch", 10, 100, 30)
        run_name = st.text_input("Run Name (optional)",
            value=f"{algorithm}_{datetime.now().strftime('%d%m_%H%M')}")

    with st.expander("Recommended Configs"):
        for cfg in RECOMMENDED_CONFIGS:
            st.markdown(
                f"- **{ALGORITHM_NAMES[cfg['algorithm']]}** "
                f"+ `{cfg['scaler']}` + test `{int(cfg['test_size']*100)}%`"
            )

    st.markdown("---")

    if not st.button("🚀 Launch Training", type="primary"):
        return

    # ── Preprocessing
    log_container = st.empty()
    logs = []

    def log(msg):
        logs.append(msg)
        log_container.code("\n".join(logs[-20:]))

    with st.spinner("Preprocessing…"):
        try:
            log("▶ Data Preprocessing…")
            df_clean, X, y, groups, features = preprocess_for_training(df_raw)
            log(f"  ✓ {len(df_clean)} samples | {len(features)} features | {groups.nunique()} groups")
            print(f" Shapes: X={X.shape} y={y.shape} groups={groups.shape}")
        except Exception as e:
            st.error(f"Preprocessing error : {e}")
            return

    # ── Training
    with st.spinner("Training in progress… This may take a while for hyperparameter search."):
        try:
            fw = MLFramework(models_dir=MODELS_DIR)
            pipeline, metrics, preds = fw.train(
                df_clean, X, y, groups, features,
                algorithm=algorithm, scaler_type=scaler,
                test_size=test_size, cv_folds=cv_folds,
                n_iter=n_iter, progress_cb=log,
            )
            log("Completed !")
        except Exception as e:
            st.error(f"Training error : {e}")
            import traceback; st.code(traceback.format_exc())
            return

    # ── Save
    model_name = run_name.strip() or f"{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    name, ppath, mpath = fw.save(pipeline, metrics, features, model_name)
    register_model(name, ppath, mpath, metrics, features)
    set_active_model(name)
    st.success(f"Model **{name}** saved and activated !")

    _show_results(metrics, preds)


# ─────────────────────────────────────────────────────────────────────────────
def _show_results(metrics, preds):
    st.markdown("---")
    st.markdown("### 📊 RResults")

    c1,c2,c3,c4,c5 = st.columns(5)
    r2t = metrics["r2_test"]
    cls = "good" if r2t>0.8 else "warn" if r2t>0.6 else "bad"
    _card(c1, "R² train",  f"{metrics['r2_train']:.4f}")
    _card(c2, "R² test",   f"{r2t:.4f}", cls)
    _card(c3, "RMSE",      f"{metrics['rmse_test']:.4f}")
    _card(c4, "CV R²",     f"{metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")
    gap = metrics["overfitting_gap"]
    _card(c5, "Gap overfit", f"{gap:.4f}", "good" if gap<0.1 else "warn" if gap<0.2 else "bad")

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=preds["y_train"], y=preds["y_pred_train"],
            mode="markers", name="Train", opacity=0.45,
            marker=dict(color="#388bfd", size=5)))
        fig.add_trace(go.Scatter(x=preds["y_test"], y=preds["y_pred_test"],
            mode="markers", name="Test", opacity=0.9,
            marker=dict(color="#f85149", size=7)))
        mn = min(preds["y_train"]+preds["y_test"])
        mx = max(preds["y_train"]+preds["y_test"])
        fig.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode="lines",
            name="Parfait",line=dict(dash="dash",color="#8b949e")))
        fig.update_layout(title="Predicted vs True (log-diameter)",
            xaxis_title="True",yaxis_title="Predicted",
            plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, width="stretch")

    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=preds["diameter_true"], y=preds["diameter_pred"],
            mode="markers", marker=dict(color="#3fb950", size=8),
            text=[f"True: {t:.4f} µm<br>Predicted: {p:.4f} µm"
                  for t,p in zip(preds["diameter_true"],preds["diameter_pred"])],
            hovertemplate="%{text}<extra></extra>",
        ))
        mn2 = min(preds["diameter_true"]+preds["diameter_pred"])
        mx2 = max(preds["diameter_true"]+preds["diameter_pred"])
        fig2.add_trace(go.Scatter(x=[mn2,mx2],y=[mn2,mx2],mode="lines",
            name="Parfait",line=dict(dash="dash",color="#8b949e")))
        fig2.update_layout(title="Diameter Predicted vs True (µm)",
            xaxis_title="True (µm)",yaxis_title="Predicted (µm)",
            plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",showlegend=False)
        st.plotly_chart(fig2, width="stretch")

    residuals = [p-t for p,t in zip(preds["y_pred_test"],preds["y_test"])]
    fig3 = px.histogram(x=residuals, nbins=20, title="RResiduals (test set)",
                        labels={"x":"RResidual (log-µm)"},
                        color_discrete_sequence=["#a371f7"])
    fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                       font_color="#c9d1d9",showlegend=False)
    st.plotly_chart(fig3, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
def _history():
    st.markdown("### History of runs")
    models = get_model_list()
    if not models:
        st.info("No run recorded.")
        return

    rows = []
    for m in models:
        rows.append({
            "Nom":        (m.get("name","—") or "")[:30],
            "Algo":       m.get("algorithm","—"),
            "R² test":    round(m.get("r2_test") or 0, 4),
            "RMSE":       round(m.get("rmse_test") or 0, 4),
            "CV R²":      f"{m.get('cv_r2_mean',0):.4f} ± {m.get('cv_r2_std',0):.4f}",
            "Gap":        round(m.get("overfitting_gap") or 0, 4),
            "N train/test":f"{m.get('n_train','?')}/{m.get('n_test','?')}",
            "Date":       (m.get("registered_at","") or "")[:16],
            "Actif":      "✅" if m.get("is_active") else "",
        })

    df_h = pd.DataFrame(rows).sort_values("R² test", ascending=False)
    st.dataframe(df_h, width="stretch", hide_index=True)

    # Chart comparatif
    if len(rows) > 1:
        fig = go.Figure()
        fig.add_trace(go.Bar(name="R² train",
            x=[r["Nom"] for r in rows], y=[m.get("r2_train",0) for m in models],
            marker_color="#388bfd", opacity=0.6))
        fig.add_trace(go.Bar(name="R² test",
            x=[r["Nom"] for r in rows], y=[m.get("r2_test",0) for m in models],
            marker_color="#3fb950"))
        fig.update_layout(barmode="group",title="Comparaison R²",
            plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",xaxis_tickangle=-30,
            legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig, width="stretch")

    # Activation
    
    print(models)
    names = [m["name"] for m in models]
    sel = st.selectbox("Activate a model",names)
    if st.button("✅ Activate this model", type="secondary"):
        set_active_model(sel)
        st.success(f"Model **{sel}** activated.")
        st.rerun()