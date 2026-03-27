import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import get_all_experiments

# traduction fr to en for textes ui

def _card(col, label, val, cls="info"):
    col.markdown(f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
                 unsafe_allow_html=True)


def show():
    st.title("📊 Dataset")
    df = get_all_experiments()
    if df.empty:
        st.info("No experiments recorded. Start by entering some data.")
        return

    # ── KPIs
    c1,c2,c3,c4 = st.columns(4)
    _card(c1, "Experiments", len(df))
    _card(c2, "Unique Polymers", df["polymer_1"].nunique() if "polymer_1" in df.columns else "—")
    _card(c3, "Unique Solvents",  df["solvent_1"].nunique()  if "solvent_1" in df.columns else "—")
    diam = df["diameter_um"].dropna() if "diameter_um" in df.columns else pd.Series(dtype=float)
    _card(c4, "Average Diameter", f"{diam.mean():.4f} µm" if not diam.empty else "—")

    st.markdown("---")

    # ── Filtres
    with st.expander("🔧 Filters", expanded=False):
        fc1,fc2,fc3 = st.columns(3)
        with fc1:
            polys = ["All"] + sorted(df["polymer_1"].dropna().unique().tolist()) if "polymer_1" in df.columns else ["All"]
            fp = st.selectbox("Polymer", polys)
        with fc2:
            solvs = ["All"] + sorted(df["solvent_1"].dropna().unique().tolist()) if "solvent_1" in df.columns else ["All"]
            fs = st.selectbox("Solvent", solvs)
        with fc3:
            if "diameter_um" in df.columns and not diam.empty:
                fd = st.slider("Diameter (µm)",
                               float(diam.min()), float(max(diam.max(), diam.min()+0.01)),
                               (float(diam.min()), float(diam.max())), step=0.001)
            else:
                fd = None

    df_f = df.copy()
    if fp != "All" and "polymer_1" in df_f.columns:
        df_f = df_f[df_f["polymer_1"] == fp]
    if fs != "All" and "solvent_1" in df_f.columns:
        df_f = df_f[df_f["solvent_1"] == fs]
    if fd and "diameter_um" in df_f.columns:
        df_f = df_f[df_f["diameter_um"].between(*fd)]

    st.caption(f"**{len(df_f)}** experiments displayed. Adjust filters to refine.")

    tab1, tab2, tab3 = st.tabs(["📋 Table", "📈 Distributions", "🔗 Correlations"])

    with tab1:
        cols = [c for c in ["sample_id","polymer_1","polymer_2","solvent_1","solvent_2",
                             "voltage_kv","flow_rate_ml_hr","distance_cm",
                             "polymer_1_ratio_ww","diameter_um","bead","created_at"]
                if c in df_f.columns]
        st.dataframe(df_f[cols], width="stretch", hide_index=True)
        st.download_button("📥 Export CSV", df_f.to_csv(index=False).encode(),
                           "dataset.csv", "text/csv")

    with tab2:
        _distributions(df_f)

    with tab3:
        _correlations(df_f)


def _distributions(df):
    c1,c2 = st.columns(2)
    with c1:
        if "diameter_um" in df.columns:
            fig = px.histogram(df, x="diameter_um", nbins=30,
                               title="Distribution diameter (µm)",
                               color_discrete_sequence=["#388bfd"],
                               labels={"diameter_um":"Diameter (µm)"})
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", showlegend=False)
            st.plotly_chart(fig, width="stretch")
    with c2:
        if "polymer_1" in df.columns:
            cnt = df["polymer_1"].value_counts().reset_index()
            cnt.columns = ["Polymer","N"]
            fig = px.bar(cnt, x="Polymer", y="N", title="Experiments by Polymer",
                         color_discrete_sequence=["#3fb950"])
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9")
            st.plotly_chart(fig, width="stretch")

    c3,c4 = st.columns(2)
    with c3:
        if "voltage_kv" in df.columns and "diameter_um" in df.columns:
            fig = px.scatter(df, x="voltage_kv", y="diameter_um",
                             color="polymer_1" if "polymer_1" in df.columns else None,
                             title="Tension vs Diameter",
                             labels={"voltage_kv":"Tension (kV)","diameter_um":"Diameter (µm)"},
                             opacity=0.7)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9")
            st.plotly_chart(fig, width="stretch")
    with c4:
        if "flow_rate_ml_hr" in df.columns and "diameter_um" in df.columns:
            fig = px.scatter(df, x="flow_rate_ml_hr", y="diameter_um",
                             color="solvent_1" if "solvent_1" in df.columns else None,
                             title="Flow Rate vs Diameter",
                             labels={"flow_rate_ml_hr":"Flow Rate (mL/h)","diameter_um":"Diameter (µm)"},
                             opacity=0.7)
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9")
            st.plotly_chart(fig, width="stretch")


def _correlations(df):
    num_cols = [c for c in ["voltage_kv","flow_rate_ml_hr","distance_cm",
                             "polymer_1_ratio_ww","polymer_2_ratio_ww",
                             "solution_viscosity","solution_conductivity",
                             "solution_surface_tension","diameter_um"]
                if c in df.columns]
    if len(num_cols) < 3:
        st.info("Not enough numerical columns.")
        return
    corr = df[num_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", title="Correlation Matrix",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font_color="#c9d1d9", height=480)
    st.plotly_chart(fig, width="stretch")

    if "diameter_um" in corr.columns:
        cr = corr["diameter_um"].drop("diameter_um").abs().sort_values(ascending=False)
        fig2 = px.bar(x=cr.values, y=cr.index, orientation="h",
                      title="|Correlation| with Diameter",
                      color=cr.values, color_continuous_scale="Blues",
                      labels={"x":"|r|","y":"Variable"})
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                           font_color="#c9d1d9", height=320, showlegend=False)
        st.plotly_chart(fig2, width="stretch")