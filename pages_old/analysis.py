import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import get_model_list, load_active_pipeline, get_all_experiments, experiments_to_ml_df

# traduction fr to en for textes ui

def _card(col, label, val, cls="info"):
    col.markdown(f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
                 unsafe_allow_html=True)


def show():
    st.title("📈 Analyse")
    tab1, tab2, tab3 = st.tabs([
        "📊 Comparison of Runs",
        "🔍 Feature Importance",
        "📐 Groups & LOPO",
    ])
    with tab1: _compare()
    with tab2: _importance()
    with tab3: _groups()


# ─────────────────────────────────────────────────────────────────────────────
def _compare():
    st.markdown("### Comparison of All Runs")
    models = get_model_list()
    if not models:
        st.info("No runs recorded.")
        return

    rows = []
    for m in models:
        rows.append({
            "Nom":      (m.get("name","") or "")[:30],
            "Algo":     m.get("algorithm","—"),
            "Scaler":   m.get("scaler","—"),
            "R² train": round(m.get("r2_train") or 0, 4),
            "R² test":  round(m.get("r2_test")  or 0, 4),
            "RMSE":     round(m.get("rmse_test") or 0, 4),
            "MAE":      round(m.get("mae_test")  or 0, 4),
            "CV R²":    f"{m.get('cv_r2_mean',0):.4f} ± {m.get('cv_r2_std',0):.4f}",
            "Gap":      round(m.get("overfitting_gap") or 0, 4),
            "N tr/te":  f"{m.get('n_train','?')}/{m.get('n_test','?')}",
            "Date":     (m.get("registered_at","") or "")[:16],
            "Actif":    "✅" if m.get("is_active") else "",
        })

    df = pd.DataFrame(rows).sort_values("R² test", ascending=False)

    def _style(val):
        if not isinstance(val, float): return ""
        if val > 0.85: return "background-color:#1a3a2a;color:#3fb950"
        if val > 0.70: return "background-color:#2e2200;color:#d29922"
        return "background-color:#2e0e0e;color:#f85149"

    st.dataframe(df.style.applymap(_style, subset=["R² test"]),
                 width="stretch", hide_index=True)

    if len(models) > 1:
        c1,c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            names = [r["Nom"] for r in rows]
            fig.add_trace(go.Bar(name="R² train",x=names,
                y=[m.get("r2_train",0) for m in models],
                marker_color="#388bfd",opacity=0.6))
            fig.add_trace(go.Bar(name="R² test",x=names,
                y=[m.get("r2_test",0) for m in models],
                marker_color="#3fb950"))
            fig.update_layout(barmode="group",title="R² par run",
                plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9",xaxis_tickangle=-30,
                legend=dict(bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig, width="stretch")

        with c2:
            fig2 = px.scatter(df, x="R² train", y="R² test",
                text="Algo", color="Gap",
                color_continuous_scale="RdYlGn_r",
                title="Overfitting : train vs test")
            mn = min(df["R² train"].min(), df["R² test"].min()) - 0.05
            mx = max(df["R² train"].max(), df["R² test"].max()) + 0.05
            fig2.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode="lines",
                showlegend=False,line=dict(dash="dash",color="#8b949e")))
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",font_color="#c9d1d9")
            st.plotly_chart(fig2, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
def _importance():
    st.markdown("### Feature Importance — Active Model")
    pipeline, features, rec = load_active_pipeline()
    if pipeline is None:
        st.info("No active model.")
        return

    try:
        model_step = pipeline.named_steps.get("model")
        importances = None

        if hasattr(model_step, "feature_importances_"):
            raw = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            raw = np.abs(np.atleast_1d(model_step.coef_))
        else:
            st.info(f"The algorithm **{rec.get('algorithm','—')}** does not provide native importance.")
            st.markdown("""
            > 💡 For SVR, KRR and MLP, use `sklearn.inspection.permutation_importance`
            > on an external Python script to obtain importance by permutation.
            """)
            return

        n = min(len(raw), len(features))
        df_imp = pd.DataFrame({
            "Feature":    features[:n],
            "Importance": raw[:n],
        }).sort_values("Importance", ascending=True)

        fig = px.bar(df_imp, x="Importance", y="Feature", orientation="h",
                     title=f"Feature Importance — {rec.get('algorithm','').upper()}",
                     color="Importance", color_continuous_scale="Blues")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font_color="#c9d1d9", height=max(380, n*22), showlegend=False)
        st.plotly_chart(fig, width="stretch")

        top5 = df_imp.sort_values("Importance", ascending=False).head(5)
        st.markdown("**Top 5 :**")
        total = df_imp["Importance"].sum()
        for _,row in top5.iterrows():
            pct = row["Importance"]/total*100 if total>0 else 0
            st.markdown(f"- **{row['Feature']}** : {row['Importance']:.5f} ({pct:.1f}%)")

        # Best params
        bp = rec.get("best_params") or "{}"
        if isinstance(bp, str):
            try: bp = json.loads(bp)
            except: bp = {}
        if bp:
            with st.expander("🔧 Optimal Hyperparameters"):
                for k,v in bp.items():
                    st.markdown(f"- `{k}` = **{v}**")

    except Exception as e:
        st.error(f"Error : {e}")
        import traceback; st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
def _groups():
    st.markdown("### Analysis by Polymer/Solvent Group")
    df_raw = experiments_to_ml_df()
    if df_raw.empty:
        st.info("No experiments recorded.")
        return

    # Calcul group_key
    for col in ["polymer_1","polymer_2","a_type_of_solvent1","a_type_of_solvent2"]:
        if col not in df_raw.columns: df_raw[col] = "NONE"
    df_raw["group_key"] = (
        df_raw["polymer_1"].astype(str) + "|"
        + df_raw["polymer_2"].astype(str) + "|"
        + df_raw["a_type_of_solvent1"].astype(str) + "|"
        + df_raw["a_type_of_solvent2"].astype(str)
    )

    gs = df_raw.groupby("group_key").agg(
        N=("diameter_um","count"),
        Moy=("diameter_um","mean"),
        Std=("diameter_um","std"),
        Min=("diameter_um","min"),
        Max=("diameter_um","max"),
    ).reset_index().sort_values("N",ascending=False).round(4)

    gs.columns = ["Groupe","N","Diam. moy (µm)","Std","Min","Max"]

    n_ok  = int((gs["N"]>=5).sum())
    n_nok = len(gs) - n_ok

    c1,c2,c3 = st.columns(3)
    _card(c1, "Total Groups",       len(gs))
    _card(c2, "Groups ≥5 (valid for CV)", n_ok, "good")
    _card(c3, "Groups <5 (excluded)", n_nok, "warn" if n_nok>0 else "good")

    st.dataframe(gs, width="stretch", hide_index=True)

    if n_nok > 0:
        st.warning(
            f"⚠️ {n_nok} groups have less than 5 samples and are excluded from "
            "the GroupKFold CV. Add more experiments for these combinations."
        )

    # Boxplot top groupes
    top_g = gs.nlargest(8,"N")["Groupe"].tolist()
    df_top = df_raw[df_raw["group_key"].isin(top_g)]
    if not df_top.empty and "diameter_um" in df_top.columns:
        fig = px.box(df_top, x="group_key", y="diameter_um",
                     title="Diameter distribution for top 8 groups",
                     labels={"group_key":"Groupe","diameter_um":"Diamètre (µm)"},
                     color="group_key")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font_color="#c9d1d9", showlegend=False,
                          xaxis_tickangle=-25, height=420)
        st.plotly_chart(fig, width="stretch")

    # Heatmap comptage
    if "polymer_1" in df_raw.columns and "a_type_of_solvent1" in df_raw.columns:
        pivot = df_raw.groupby(
            ["polymer_1","a_type_of_solvent1"]
        ).size().reset_index(name="N")
        pivot_wide = pivot.pivot(index="polymer_1", columns="a_type_of_solvent1", values="N").fillna(0)
        fig2 = px.imshow(pivot_wide, text_auto=True,
                         title="Heatmap : Polymer × Solvent (nb experiments)",
                         color_continuous_scale="Blues", aspect="auto")
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           font_color="#c9d1d9", height=380)
        st.plotly_chart(fig2, width="stretch")