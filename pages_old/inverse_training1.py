"""
pages/inverse_training.py — Entraînement du modèle inverse dédié.

Contenu :
  Tab 1 — Entraînement (config + lancement)
  Tab 2 — Analyse des données (distributions, Berry, corrélations)
  Tab 3 — Résultats du modèle (scatter, résidus, feature importance, learning curve)
  Tab 4 — Validation LOPO
  Tab 5 — Historique des modèles inverses
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import sys, os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import (experiments_to_ml_df, get_all_experiments,
                get_active_model_record, MODELS_DIR)
from ml.inverse_model1 import (
    InverseMLModel, prepare_inverse_dataset, build_inverse_features,
    compute_berry, INVERSE_FEATURES, FEATURE_LABELS, FEATURE_UNITS,
)

INVERSE_RUNS_JSON = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "inverse_runs.json")


# translate texts in english ui to french for inverse training page

def _card(col, label, val, cls="info"):
    col.markdown(
        f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
        unsafe_allow_html=True
    )


def _save_inverse_run(run: dict):
    runs = _load_inverse_runs()
    runs.append(run)
    os.makedirs(os.path.dirname(INVERSE_RUNS_JSON), exist_ok=True)
    with open(INVERSE_RUNS_JSON, "w") as f:
        json.dump(runs, f, indent=2)


def _load_inverse_runs() -> list:
    if os.path.exists(INVERSE_RUNS_JSON):
        with open(INVERSE_RUNS_JSON) as f:
            return json.load(f)
    return []


def _set_active_inverse(name: str):
    runs = _load_inverse_runs()
    for r in runs:
        r["active"] = (r.get("model_name") == name)
    with open(INVERSE_RUNS_JSON, "w") as f:
        json.dump(runs, f, indent=2)


def _get_active_inverse():
    import joblib
    runs = _load_inverse_runs()
    active = [r for r in runs if r.get("active")]
    if not active:
        return None, None, None
    rec = active[-1]
    try:
        pipeline = joblib.load(rec["pipeline_path"])
        return pipeline, rec.get("features", INVERSE_FEATURES), rec
    except Exception:
        return None, None, None


# ─────────────────────────────────────────────────────────────────────────────
def show():
    st.title("Inverse Model — Training & Analysis")
    st.markdown(
        "Dedicated with **5 physical features** : "
        "`CON` (concentration), `VOL` (tension), `FEE` (flow rate), "
        "`DIS` (distance), `Berry` (Berry number)."
    )

    df_raw = experiments_to_ml_df()
    if df_raw.empty:
        st.warning("No experiments available. Please add data first.")
        return

    # Construire le df features
    df_feat = build_inverse_features(df_raw)
    df_valid = df_feat.dropna(subset=INVERSE_FEATURES + ["diameter_um"])

    c1, c2, c3, c4 = st.columns(4)
    _card(c1, "Total Experiments",  len(df_raw))
    _card(c2, "With All Features", len(df_valid))
    _card(c3, "Polymer/Solvent Groups",
          df_valid["group_key"].nunique() if "group_key" in df_valid.columns else "—")
    _card(c4, "Berry average",
          f"{df_valid['Berry'].mean():.3f}" if "Berry" in df_valid.columns else "—")

    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Training",
        "Data Analysis",
        "Model Results",
        "Validation LOPO",
        "Historique",
    ])

    with tab1: _tab_train(df_raw, df_valid)
    with tab2: _tab_data_analysis(df_feat, df_valid)
    with tab3: _tab_results()
    with tab4: _tab_lopo(df_raw)
    with tab5: _tab_history()


# ─────────────────────────────────────────────────────────────────────────────
def _tab_train(df_raw, df_valid):
    st.markdown("### Model configuration")

    if len(df_valid) < 15:
        st.error(f"Only {len(df_valid)} valid samples (min 15). "
                 "Check that your data has: concentration, voltage, flow rate, distance, diameter.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Algorithme")
        algo_map = {
            "rf":           "Random Forest",
            "xgb":          "XGBoost",
            "gradientboost":"Gradient Boosting",
            "svr":          "SVR (kernel RBF)",
            "krr":          "Kernel Ridge",
            "mlp":          "MLP Neural Net",
            "ridge":        "Ridge Regression",
            "elasticnet":   "Elastic Net",
        }
        algorithm = st.selectbox(
            "Algorithme",
            list(algo_map.keys()),
            format_func=lambda x: algo_map[x],
            key="inverse_algo_sel", 
            index=0,
        )
        scaler = st.selectbox("Scaler", ["standard", "robust", "minmax"], key="inverse_scaler_sel")
        test_size = st.slider("Test set (%)", 15, 35, 20, 5) / 100

    with col2:
        st.markdown("#### Hyperparameters tuning")
        cv_folds = st.slider("Folds GroupKFold", 3, 8, 5)
        n_iter   = st.slider(" RandomizedSearch Iterations", 10, 100, 40)
        run_name = st.text_input(
            "Run name (for history)",
            value=f"inverse_{algorithm}_{datetime.now().strftime('%d%m_%H%M')}"
        )

    # Aperçu Berry
    with st.expander("🫐 Preview of Berry Count", expanded=True):
        st.markdown("""
        The **Berry Count** (Be = c·[η]) characterizes the entanglement of polymer chains :

        | Value | Interpretation |
        |--------|----------------|
        | Be < 1 |  Pearls or absence of fibers |
        | 1 ≤ Be ≤ 3 | Fibers with a few beads |
        | Be > 3 | Continous and smooth fibers |

        *Approximation used here: Be ≈ CON × solution_viscosity / 1000 (or CON × flow rate if no viscosity)*
        """)
        if "Berry" in df_valid.columns and len(df_valid) > 0:
            be = df_valid["Berry"]
            cb1, cb2, cb3 = st.columns(3)
            cb1.metric("Be < 1 (pears)", f"{(be < 1).sum()} ({(be < 1).mean()*100:.0f}%)")
            cb2.metric("1 ≤ Be ≤ 3",      f"{((be >= 1) & (be <= 3)).sum()}")
            cb3.metric("Be > 3 (fibers)",  f"{(be > 3).sum()} ({(be > 3).mean()*100:.0f}%)")

    st.markdown("---")

    if not st.button("Train the inverse model", type="primary"):
        return

    # ── Preprocessing
    log_box = st.empty()
    logs    = []

    def cb(msg):
        logs.append(msg)
        log_box.code("\n".join(logs[-20:]))

    with st.spinner("Preprocessing…"):
        try:
            df_clean, X, y, groups = prepare_inverse_dataset(df_raw)
            cb(f"✓ {len(df_clean)} samples | {groups.nunique()} groups")
        except Exception as e:
            st.error(f"Error during preprocessing : {e}")
            return

    # ── Training
    with st.spinner("Training ..."):
        try:
            iml = InverseMLModel(models_dir=MODELS_DIR)
            pipeline, metrics, preds = iml.train(
                X, y, groups,
                algorithm=algorithm, scaler_type=scaler,
                test_size=test_size, cv_folds=cv_folds,
                n_iter=n_iter, progress_cb=cb,
            )
        except Exception as e:
            st.error(f"Error during training: {e}")
            import traceback; st.code(traceback.format_exc())
            return

    # ── Learning curve
    cb("Calculating the learning curve…")
    lc = iml.compute_learning_curve(pipeline, X, y, groups, cv_folds)

    # ── Feature importance
    fi = iml.feature_importance(pipeline)

    # ── Save
    name, ppath, mpath = iml.save(pipeline, metrics, run_name)
    _save_inverse_run({
        "model_name":    name,
        "pipeline_path": ppath,
        "meta_path":     mpath,
        "algorithm":     algorithm,
        "metrics":       metrics,
        "learning_curve":lc,
        "feature_importance": fi,
        "predictions":   {k:v for k,v in preds.items() if k != "X_test_df"},
        "created_at":    datetime.now().isoformat(),
        "active":        True,
        "features":      INVERSE_FEATURES,
    })
    # Désactiver les anciens
    _set_active_inverse(name)

    st.success(f"Inverse model **{name}** trained and activated!")

    # Stocker pour les autres tabs
    st.session_state["_inv_metrics"] = metrics
    st.session_state["_inv_preds"]   = preds
    st.session_state["_inv_lc"]      = lc
    st.session_state["_inv_fi"]      = fi

    _show_quick_metrics(metrics)


def _show_quick_metrics(m):
    st.markdown("---")
    st.markdown("### 📊 Quick Results")
    c1, c2, c3, c4, c5 = st.columns(5)
    r2t = m["r2_test"]
    cls = "good" if r2t > 0.80 else "warn" if r2t > 0.60 else "bad"
    _card(c1, "R² train",     f"{m['r2_train']:.4f}", "info")
    _card(c2, "R² test",      f"{r2t:.4f}", cls)
    _card(c3, "RMSE (log)",   f"{m['rmse_test']:.4f}")
    _card(c4, "RMSE (µm)",    f"{m['rmse_um']:.4f}", "info")
    _card(c5, "CV R²",        f"{m['cv_r2_mean']:.4f} ± {m['cv_r2_std']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
def _tab_data_analysis(df_feat, df_valid):
    st.markdown("### 📊 Exploratory Data Analysis of the 5 Features")

    if df_valid.empty:
        st.info("No valid data available.")
        return

    # ── Distributions
    st.markdown("#### Distributions of the features")
    cols = st.columns(3)
    for i, feat in enumerate(INVERSE_FEATURES):
        col = cols[i % 3]
        if feat in df_valid.columns:
           
            with col:
                vals = df_valid[feat].dropna()
                fig = px.histogram(
                    x=vals, nbins=25,
                    title=f"{FEATURE_LABELS[feat]}",
                    labels={"x": f"{feat} ({FEATURE_UNITS[feat]})"},
                    color_discrete_sequence=["#0D9488"],
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", showlegend=False, height=220,
                    margin=dict(t=30, b=20, l=20, r=10),
                )
                st.plotly_chart(fig, width="content")

    # ── Berry number analysis
    st.markdown("---")
    st.markdown("#### 🫐 Analysis of the Berry Number")

    col1, col2 = st.columns(2)
    with col1:
        # Berry vs diamètre
        if "Berry" in df_valid.columns and "diameter_um" in df_valid.columns:
            fig = px.scatter(
                df_valid, x="Berry", y="diameter_um",
                color="group_key" if "group_key" in df_valid.columns else None,
                title="Berry vs Diameter",
                labels={"Berry": "Berry Number", "diameter_um": "Diameter (µm)"},
                opacity=0.7,
                trendline="lowess",
            )
            fig.add_vline(x=1, line_dash="dash", line_color="#F59E0B",
                          annotation_text="Be=1", annotation_font_color="#F59E0B")
            fig.add_vline(x=3, line_dash="dash", line_color="#3fb950",
                          annotation_text="Be=3", annotation_font_color="#3fb950")
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", showlegend=False, height=340,
            )
            st.plotly_chart(fig, width="content")

    with col2:
        # Distribution Berry par zone
        if "Berry" in df_valid.columns:
            be = df_valid["Berry"]
            zones = pd.cut(be, bins=[0, 1, 3, float("inf")],
                           labels=["Be < 1\n(balls)", "1 ≤ Be ≤ 3\n(mixed)", "Be > 3\n(fibers)"])
            cnt = zones.value_counts().reset_index()
            cnt.columns = ["Zone", "N"]
            fig = px.bar(
                cnt, x="Zone", y="N",
                title="Distribution by Berry Zone",
                color="Zone",
                color_discrete_sequence=["#EF4444", "#F59E0B", "#22C55E"],
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", showlegend=False, height=340,
            )
            st.plotly_chart(fig, width="content")

    # ── Matrice de corrélation 5×5
    st.markdown("---")
    st.markdown("#### Correlation Matrix — Physical Features + Diameter")

    corr_cols = [f for f in INVERSE_FEATURES + ["diameter_um"] if f in df_valid.columns]
    if len(corr_cols) >= 3:
        corr = df_valid[corr_cols].corr()
        labels = [FEATURE_LABELS.get(c, c) for c in corr_cols]
        fig = px.imshow(
            corr, x=labels, y=labels,
            text_auto=".2f", title="Correlation features × diameter",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", height=420,
        )
        st.plotly_chart(fig, width="content")

    # ── Scatter matrix des 5 features vs diamètre
    st.markdown("#### Scatter — each feature vs diameter")
    col_scatter = st.columns(3)
    for i, feat in enumerate(INVERSE_FEATURES):
        col = col_scatter[i % 3]
        if feat in df_valid.columns and "diameter_um" in df_valid.columns:
            with col:
                r_val = df_valid[[feat, "diameter_um"]].corr().iloc[0, 1]
                fig = px.scatter(
                    df_valid, x=feat, y="diameter_um",
                    title=f"{feat}  (r={r_val:.2f})",
                    labels={"x": FEATURE_LABELS.get(feat, feat),
                            "diameter_um": "Ø (µm)"},
                    opacity=0.6, trendline="ols",
                    color_discrete_sequence=["#14B8A6"],
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", showlegend=False, height=230,
                    margin=dict(t=30, b=20, l=20, r=10),
                )
                st.plotly_chart(fig, width="content")

    # ── Stats descriptives
    st.markdown("---")
    st.markdown("#### Descriptive Statistics")
    desc_cols = [f for f in INVERSE_FEATURES + ["diameter_um"] if f in df_valid.columns]
    desc = df_valid[desc_cols].describe().round(4)
    desc.index = ["N", "Mean", "Std", "Min", "Q25", "Median", "Q75", "Max"]
    desc.columns = [FEATURE_LABELS.get(c, c) for c in desc.columns]
    st.dataframe(desc, width="content")


# ─────────────────────────────────────────────────────────────────────────────
def _tab_results():
    st.markdown("### Results of the Active Inverse Model")

    pipeline, features, rec = _get_active_inverse()

    # Essayer session_state en premier (juste après entraînement)
    metrics = st.session_state.get("_inv_metrics") or (rec or {}).get("metrics", {})
    preds   = st.session_state.get("_inv_preds")
    lc      = st.session_state.get("_inv_lc")
    fi      = st.session_state.get("_inv_fi")

    if not metrics:
        # Charger depuis le run actif
        runs = _load_inverse_runs()
        active = [r for r in runs if r.get("active")]
        if not active:
            st.info("No active inverse model trained. Go to the Training tab.")
            return
        rec2  = active[-1]
        metrics = rec2.get("metrics", {})
        preds   = preds or rec2.get("predictions", {})
        lc      = lc or rec2.get("learning_curve", {})
        fi      = fi or rec2.get("feature_importance", {})

    if not metrics:
        st.info("No metrics available.")
        return

    # ── KPIs
    c1,c2,c3,c4,c5 = st.columns(5)
    r2t = metrics.get("r2_test", 0)
    cls = "good" if r2t > 0.80 else "warn" if r2t > 0.60 else "bad"
    _card(c1, "R² train",     f"{metrics.get('r2_train',0):.4f}", "info")
    _card(c2, "R² test",      f"{r2t:.4f}", cls)
    _card(c3, "RMSE log",     f"{metrics.get('rmse_test',0):.4f}")
    _card(c4, "RMSE µm",      f"{metrics.get('rmse_um',0):.4f}", "info")
    _card(c5, "Gap overfit",  f"{metrics.get('overfitting_gap',0):.4f}",
          "good" if metrics.get("overfitting_gap",1) < 0.10 else "warn")

    st.markdown("---")

    # ── Row 1 : Scatter prédit vs réel (log + µm)
    col1, col2 = st.columns(2)

    with col1:
        if preds and "y_test" in preds:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=preds["y_train"], y=preds["y_pred_train"],
                mode="markers", name="Train", opacity=0.4,
                marker=dict(color="#388bfd", size=5),
            ))
            fig.add_trace(go.Scatter(
                x=preds["y_test"], y=preds["y_pred_test"],
                mode="markers", name="Test", opacity=0.85,
                marker=dict(color="#f85149", size=7),
            ))
            mn = min(preds["y_train"] + preds["y_test"])
            mx = max(preds["y_train"] + preds["y_test"])
            fig.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
                showlegend=False, line=dict(dash="dash", color="#8b949e")))
            fig.update_layout(
                title="Predicted vs Actual (log-diameter)",
                xaxis_title="log(Ø actual)", yaxis_title="log(Ø predicted)",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", height=360,
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig, width="content")

    with col2:
        if preds and "diameter_true" in preds:
            dt = preds["diameter_true"]
            dp = preds["diameter_pred"]
            pct_err = [abs(p-t)/(t+1e-9)*100 for t,p in zip(dt,dp)]
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=dt, y=dp, mode="markers",
                marker=dict(color=pct_err, colorscale="RdYlGn_r",
                            size=8, colorbar=dict(title="Error %", thickness=12)),
                text=[f"Actual: {t:.4f} µm<br>Predicted: {p:.4f} µm<br>Error: {e:.2f}%"
                      for t,p,e in zip(dt,dp,pct_err)],
                hovertemplate="%{text}<extra></extra>",
            ))
            mn2 = min(dt+dp); mx2 = max(dt+dp)
            fig2.add_trace(go.Scatter(x=[mn2,mx2], y=[mn2,mx2], mode="lines",
                showlegend=False, line=dict(dash="dash", color="#8b949e")))
            fig2.update_layout(
                title="Predicted vs Actual (µm)",
                xaxis_title="Actual (µm)", yaxis_title="Predicted (µm)",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", height=360, showlegend=False,
            )
            st.plotly_chart(fig2, width="content")

    # ── Row 2 : Résidus + Erreur %
    col3, col4 = st.columns(2)

    with col3:
        if preds and "y_test" in preds:
            residuals = [p-t for p,t in zip(preds["y_pred_test"], preds["y_test"])]
            fig3 = px.histogram(
                x=residuals, nbins=20,
                title="Distribution des résidus (log-espace, test set)",
                labels={"x": "Résidu = log(pred) − log(réel)"},
                color_discrete_sequence=["#a371f7"],
            )
            fig3.add_vline(x=0, line_dash="dash", line_color="#3fb950",
                           annotation_text="0", annotation_font_color="#3fb950")
            fig3.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", showlegend=False, height=320,
            )
            st.plotly_chart(fig3, width="content")

    with col4:
        if preds and "diameter_true" in preds:
            dt = np.array(preds["diameter_true"])
            dp = np.array(preds["diameter_pred"])
            pct = np.abs(dp - dt) / (dt + 1e-9) * 100
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(
                x=list(range(len(pct))), y=sorted(pct),
                mode="lines+markers",
                line=dict(color="#0D9488", width=2),
                marker=dict(size=6, color="#14B8A6"),
                name="Erreur %",
            ))
            fig4.add_hline(y=5, line_dash="dash", line_color="#F59E0B",
                           annotation_text="5%", annotation_font_color="#F59E0B")
            fig4.add_hline(y=10, line_dash="dash", line_color="#EF4444",
                           annotation_text="10%", annotation_font_color="#EF4444")
            fig4.update_layout(
                title=f"Erreur % triée (test set) — {(pct <= 5).mean()*100:.0f}% sous 5%",
                xaxis_title="Échantillon (trié)", yaxis_title="Erreur (%)",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", showlegend=False, height=320,
            )
            st.plotly_chart(fig4, width="content")

    # ── Row 3 : Feature importance + Learning curve
    st.markdown("---")
    col5, col6 = st.columns(2)

    with col5:
        st.markdown("#### Importance des 5 features")
        if fi:
            valid_fi = {k: v for k, v in fi.items() if v is not None}
            if valid_fi:
                df_fi = pd.DataFrame([
                    {"Feature": FEATURE_LABELS.get(k, k),
                     "Importance": v["importance"],
                     "Pct": v["pct"]}
                    for k, v in sorted(valid_fi.items(),
                                       key=lambda x: x[1]["importance"], reverse=True)
                ])
                color_map = {
                    FEATURE_LABELS["CON"]:   "#F59E0B",
                    FEATURE_LABELS["VOL"]:   "#0D9488",
                    FEATURE_LABELS["FEE"]:   "#388bfd",
                    FEATURE_LABELS["DIS"]:   "#a371f7",
                    FEATURE_LABELS["Berry"]: "#22C55E",
                }
                fig5 = go.Figure()
                for _, row in df_fi.iterrows():
                    fig5.add_trace(go.Bar(
                        x=[row["Pct"]], y=[row["Feature"]],
                        orientation="h",
                        marker_color=color_map.get(row["Feature"], "#888"),
                        text=[f'{row["Pct"]:.1f}%'],
                        textposition="outside",
                        name=row["Feature"],
                    ))
                fig5.update_layout(
                    title="Importance relative (% contribution)",
                    xaxis_title="Importance (%)", yaxis_title="",
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#c9d1d9", showlegend=False, height=300,
                    bargap=0.25,
                )
                st.plotly_chart(fig5, width="content")

                # Interprétation
                top = df_fi.iloc[0]["Feature"]
                st.markdown(f"""
                <div class="highlight">
                Feature dominante : <b style="color:#14B8A6">{top}</b><br>
                Le nombre de Berry capture l'enchevêtrement des chaînes —
                variable clé pour prédire si les fibres seront continues.
                </div>""", unsafe_allow_html=True)
            else:
                st.info("Importance non disponible pour cet algorithme.")

    with col6:
        st.markdown("#### Courbe d'apprentissage")
        if lc and "train_sizes" in lc:
            ts = lc["train_sizes"]
            fig6 = go.Figure()
            fig6.add_trace(go.Scatter(
                x=ts, y=lc["train_mean"],
                mode="lines+markers", name="Train R²",
                line=dict(color="#388bfd", width=2),
                fill="tozerox",
                fillcolor="rgba(56,139,253,0.08)",
            ))
            # Bande train ±std
            fig6.add_trace(go.Scatter(
                x=ts + ts[::-1],
                y=[m+s for m,s in zip(lc["train_mean"], lc["train_std"])] +
                  [m-s for m,s in zip(lc["train_mean"][::-1], lc["train_std"][::-1])],
                fill="toself", fillcolor="rgba(56,139,253,0.12)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=False,
            ))
            fig6.add_trace(go.Scatter(
                x=ts, y=lc["val_mean"],
                mode="lines+markers", name="Val R² (CV)",
                line=dict(color="#3fb950", width=2),
            ))
            # Bande val ±std
            fig6.add_trace(go.Scatter(
                x=ts + ts[::-1],
                y=[m+s for m,s in zip(lc["val_mean"], lc["val_std"])] +
                  [m-s for m,s in zip(lc["val_mean"][::-1], lc["val_std"][::-1])],
                fill="toself", fillcolor="rgba(63,185,80,0.10)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=False,
            ))
            fig6.update_layout(
                title="Courbe d'apprentissage (R² vs nb échantillons)",
                xaxis_title="Taille du set d'entraînement",
                yaxis_title="R²",
                yaxis=dict(range=[max(0, min(lc["val_mean"])-0.1), 1.02]),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#c9d1d9", height=300,
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig6, width="content")
        else:
            st.info("Courbe d'apprentissage non disponible (calculée à l'entraînement).")

    # ── Tableau X_test
    if preds and "X_test_df" in preds:
        st.markdown("---")
        st.markdown("#### Détail test set — features + prédictions")
        x_df = pd.DataFrame(preds["X_test_df"])
        x_df.columns = [FEATURE_LABELS.get(c,c) for c in x_df.columns]
        x_df["Ø Réel (µm)"]  = [f"{v:.4f}" for v in preds.get("diameter_true", [])]
        x_df["Ø Prédit (µm)"]= [f"{v:.4f}" for v in preds.get("diameter_pred", [])]
        if preds.get("diameter_true") and preds.get("diameter_pred"):
            x_df["Erreur %"] = [
                f"{abs(p-t)/(t+1e-9)*100:.2f}%"
                for t,p in zip(preds["diameter_true"], preds["diameter_pred"])
            ]
        st.dataframe(x_df.head(30), width="content", hide_index=True)
        st.download_button(
            "📥 Exporter test set",
            x_df.to_csv(index=False).encode(),
            "inverse_test_set.csv", "text/csv",
        )


# ─────────────────────────────────────────────────────────────────────────────
def _tab_lopo(df_raw):
    st.markdown("### Validation Leave-One-Group-Out (LOPO)")
    st.markdown(
        "Train and test the model by leaving out one polymer/solvent group at a time. "
        "Evaluate the model's generalization to new polymer/solvent combinations."
    )

    runs = _load_inverse_runs()
    active = [r for r in runs if r.get("active")]
    if not active:
        st.info("Train a inverse model first.")
        return

    rec = active[-1]
    algorithm = rec.get("algorithm", "rf")
    scaler    = rec.get("metrics", {}).get("scaler", "standard")

    col1, col2 = st.columns(2)
    with col1:
        lopo_algo = st.selectbox("Algorithm for LOPO",
            ["rf","xgb","gradientboost","svr","ridge"],
            key="lopo_algo",
            index=["rf","xgb","gradientboost","svr","ridge"].index(algorithm)
                  if algorithm in ["rf","xgb","gradientboost","svr","ridge"] else 0,
            format_func=lambda x: {"rf":"Random Forest","xgb":"XGBoost",
                "gradientboost":"Gradient Boosting","svr":"SVR","ridge":"Ridge"}[x])
    with col2:
        lopo_scaler = st.selectbox("Scaler", ["standard","robust","minmax"],
                                    key="lopo_scaler",
                                    index=["standard","robust","minmax"].index(scaler)
                                          if scaler in ["standard","robust","minmax"] else 0)

    if not st.button("Launch LOPO Validation", type="primary"):
        return

    log_box = st.empty(); logs = []
    def cb(msg): logs.append(msg); log_box.code("\n".join(logs[-15:]))

    with st.spinner("LOPO validation in progress…"):
        try:
            df_clean, X, y, groups = prepare_inverse_dataset(df_raw)
            iml = InverseMLModel(MODELS_DIR)
            lopo_res = iml.lopo_validation(X, y, groups,
                algorithm=lopo_algo, scaler_type=lopo_scaler, progress_cb=cb)
        except Exception as e:
            st.error(f" Error : {e}"); return

    log_box.empty()

    # Résumé
    c1, c2, c3 = st.columns(3)
    _card(c1, "R² LOPO mean",  f"{lopo_res.get('mean_r2', 0):.4f}",
          "good" if (lopo_res.get("mean_r2") or 0) > 0.75 else "warn")
    _card(c2, "RMSE LOPO mean", f"{lopo_res.get('mean_rmse', 0):.4f}")
    _card(c3, "MAPE LOPO mean", f"{lopo_res.get('mean_mape', 0):.1f}%")

    # Tableau
    valid_rows = [r for r in lopo_res["results"] if "r2" in r]
    if valid_rows:
        df_lopo = pd.DataFrame(valid_rows)
        df_lopo.columns = [{"group":"Group","n":"N","r2":"R²",
                             "rmse":"RMSE","mape_pct":"MAPE (%)"}.get(c,c)
                           for c in df_lopo.columns]
        st.dataframe(df_lopo.round(4), width="content", hide_index=True)

        # Chart
        df_lopo_sorted = df_lopo.sort_values("R²", ascending=False)
        fig = go.Figure()
        colors = ["#3fb950" if v > 0.80 else "#d29922" if v > 0.65 else "#f85149"
                  for v in df_lopo_sorted["R²"]]
        fig.add_trace(go.Bar(
            x=df_lopo_sorted["Group"], y=df_lopo_sorted["R²"],
            marker_color=colors,
            text=[f"{v:.3f}" for v in df_lopo_sorted["R²"]],
            textposition="outside",
        ))
        fig.add_hline(y=lopo_res.get("mean_r2", 0), line_dash="dash",
                      line_color="#c9d1d9",
                      annotation_text=f"Moy={lopo_res.get('mean_r2',0):.3f}",
                      annotation_font_color="#c9d1d9")
        fig.update_layout(
            title="R² LOPO by group",
            xaxis_title="Group (polymer|solvent)", yaxis_title="R²",
            yaxis=dict(range=[0, 1.05]),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", height=380, showlegend=False,
            xaxis_tickangle=-35,
        )
        st.plotly_chart(fig, width="content")

        # MAPE chart
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=df_lopo_sorted["Group"], y=df_lopo_sorted["MAPE (%)"],
            marker_color=["#3fb950" if v < 10 else "#d29922" if v < 20 else "#f85149"
                          for v in df_lopo_sorted["MAPE (%)"]],
            text=[f"{v:.1f}%" for v in df_lopo_sorted["MAPE (%)"]],
            textposition="outside",
        ))
        fig2.add_hline(y=10, line_dash="dash", line_color="#F59E0B",
                       annotation_text="10%")
        fig2.update_layout(
            title="MAPE % LOPO by group",
            xaxis_title="Group", yaxis_title="Mean Absolute Error (%)",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", height=320, showlegend=False,
            xaxis_tickangle=-35,
        )
        st.plotly_chart(fig2, width="content")


# ─────────────────────────────────────────────────────────────────────────────
def _tab_history():
    st.markdown("### History of Inverse Models")
    runs = _load_inverse_runs()
    if not runs:
        st.info("No inverse model trained.")
        return

    rows = []
    for r in runs:
        m = r.get("metrics", {})
        rows.append({
            "Nom":       r.get("model_name","—")[:30],
            "Algo":      m.get("algorithm","—"),
            "R² test":   round(m.get("r2_test",   0), 4),
            "RMSE µm":   round(m.get("rmse_um",   0), 4),
            "CV R²":     f"{m.get('cv_r2_mean',0):.4f} ± {m.get('cv_r2_std',0):.4f}",
            "Gap":       round(m.get("overfitting_gap",0), 4),
            "N tr/te":   f"{m.get('n_train','?')}/{m.get('n_test','?')}",
            "Date":      r.get("created_at","")[:16],
            "Actif":     "✅" if r.get("active") else "",
        })

    df_h = pd.DataFrame(rows).sort_values("R² test", ascending=False)
    st.dataframe(df_h, width="content", hide_index=True)

    # Comparison R² test + CV R²
    if len(rows) > 1:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="R² test",
            x=[r["Nom"] for r in rows],
            y=[m.get("r2_test",0) for m in [r.get("metrics",{}) for r in runs]],
            marker_color="#0D9488",
        ))
        fig.add_trace(go.Bar(
            name="CV R²",
            x=[r["Nom"] for r in rows],
            y=[m.get("cv_r2_mean",0) for m in [r.get("metrics",{}) for r in runs]],
            marker_color="#F59E0B", opacity=0.7,
        ))
        fig.update_layout(
            barmode="group", title="Comparaison R² — modèles inverses",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", xaxis_tickangle=-25,
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig, width="content")

    # Activation
    names = [r.get("model_name","?") for r in runs]
    sel = st.selectbox("Activer un modèle inverse", names, key="inv_sel")
    if st.button("✅ Activer", key="inv_activate"):
        _set_active_inverse(sel)
        st.success(f"Modèle **{sel}** activé !")
        st.rerun()