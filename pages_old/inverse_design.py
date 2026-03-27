"""
pages/inverse_design.py — Design Inverse

L'utilisateur entre un diamètre cible, le système trouve les paramètres
d'électrospinning qui permettent de l'obtenir.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db import (load_active_pipeline, get_all_experiments,
                get_active_model_record, POLYMER_OPTIONS, SOLVENT_OPTIONS,
                log_prediction, MODELS_DIR)
from ml.inverse_design import InverseDesignEngine, DesignConstraints, InverseResult
from ml.inverse_model1 import (
    InverseMLModel, INVERSE_FEATURES, FEATURE_LABELS, build_inverse_features, compute_berry,
)
from ml.framework import MLFramework
import json as _json

INVERSE_RUNS_JSON = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'data', 'inverse_runs.json')

def _load_inverse_model():
    import joblib
    if not os.path.exists(INVERSE_RUNS_JSON):
        return None, None
    try:
        with open(INVERSE_RUNS_JSON) as f:
            runs = _json.load(f)
        active = [r for r in runs if r.get('active')]
        if not active:
            return None, None
        rec = active[-1]
        pipeline = joblib.load(rec['pipeline_path'])
        return pipeline, rec
    except Exception:
        return None, None


def _card(col, label, val, cls="info"):
    col.markdown(
        f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
        unsafe_allow_html=True,
    )


def show():
    st.title("🎯 Design Inverse")
    st.markdown(
        "**Entrez un diamètre cible → le système trouve les paramètres d'électrospinning optimaux.**"
    )

    # ── Choisir quel moteur utiliser
    inv_pipeline, inv_rec = _load_inverse_model()
    fwd_pipeline, fwd_features, fwd_rec = load_active_pipeline()

    # Priorité : modèle inverse dédié si dispo, sinon forward
    use_dedicated = inv_pipeline is not None
    if use_dedicated:
        m = (inv_rec or {}).get("metrics", {})
        st.success("✅ Modèle inverse dédié actif (5 features : CON, VOL, FEE, DIS, Berry)")
    elif fwd_pipeline is not None:
        m = fwd_rec or {}
        st.info("ℹ️ Utilisation du modèle forward pour l'inverse. Entraînez un modèle inverse dédié pour de meilleures performances.")
    else:
        st.warning("⚠️ Aucun modèle disponible. Allez dans Entraînement ou Modèle Inverse.")
        return

    c1, c2, c3, c4 = st.columns(4)
    if use_dedicated:
        _card(c1, "Modèle inverse",  m.get("algorithm","—").upper())
        r2t = m.get("r2_test")
        _card(c2, "R² test",     f"{r2t:.4f}" if r2t else "—",
              "good" if r2t and r2t > 0.8 else "warn")
        _card(c3, "RMSE (µm)",   f"{m.get('rmse_um',0):.4f}" if m.get("rmse_um") else "—")
        _card(c4, "Features",    "CON · VOL · FEE · DIS · Berry")
    else:
        r2t = m.get("r2_test")
        _card(c1, "Modèle forward", m.get("algorithm","—").upper())
        _card(c2, "R² test",    f"{r2t:.4f}" if r2t else "—",
              "good" if r2t and r2t > 0.8 else "warn")
        _card(c3, "RMSE",       f"{m.get('rmse_test',0):.4f}" if m.get("rmse_test") else "—")
        _card(c4, "Précision",  f"±{m.get('rmse_test',0):.4f} µm" if m.get("rmse_test") else "—")

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "🎯 Design inverse",
        "🔭 Exploration multi-conditions",
        "📖 Guide d'interprétation",
    ])

    df_exp = get_all_experiments()

    if use_dedicated:
        iml    = InverseMLModel(models_dir=MODELS_DIR)
        engine = None   # pas utilisé en mode dédié
    else:
        iml    = None
        engine = InverseDesignEngine(fwd_pipeline, fwd_features)

    with tab1:
        _inverse_tab(engine, iml, inv_pipeline, df_exp, m, use_dedicated)
    with tab2:
        if use_dedicated:
            _exploration_tab_dedicated(iml, inv_pipeline)
        else:
            _exploration_tab(engine)
    with tab3:
        _guide_tab(m, use_dedicated)



# ─────────────────────────────────────────────────────────────────────────────
def _inverse_tab_dedicated(iml, inv_pipeline, df_exp, rec):
    """Interface design inverse avec le modèle dédié 5 features."""
    from ml.inverse_model1 import INVERSE_FEATURES, FEATURE_LABELS, FEATURE_UNITS

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### Diamètre cible")
        target = st.number_input(
            "Diamètre désiré (µm)", min_value=0.01, max_value=50.0,
            value=0.50, step=0.01, format="%.4f",
        )
        tolerance = st.slider("Tolérance (±µm)", 0.005, 1.0, 0.05, 0.005, format="%.3f")
        n_solutions = st.slider("Nombre de solutions", 3, 20, 10)

    with col_right:
        st.markdown("#### Contraintes physiques")
        c = {}
        cr1, cr2 = st.columns(2)
        with cr1:
            c["CON_min"] = st.number_input("CON min (%w/w)", 1.0, 30.0, 3.0, 0.5, key="inv_con_min")
            c["VOL_min"] = st.number_input("VOL min (kV)",   1.0, 40.0, 5.0, 0.5, key="inv_vol_min")
            c["FEE_min"] = st.number_input("FEE min (mL/h)", 0.01, 5.0, 0.05, 0.01, key="inv_fee_min", format="%.2f")
            c["DIS_min"] = st.number_input("DIS min (cm)",   1.0, 30.0, 5.0, 0.5, key="inv_dis_min")
        with cr2:
            c["CON_max"] = st.number_input("CON max (%w/w)", 1.0, 40.0, 25.0, 0.5, key="inv_con_max")
            c["VOL_max"] = st.number_input("VOL max (kV)",   1.0, 50.0, 30.0, 0.5, key="inv_vol_max")
            c["FEE_max"] = st.number_input("FEE max (mL/h)", 0.05, 10.0, 3.0, 0.1, key="inv_fee_max")
            c["DIS_max"] = st.number_input("DIS max (cm)",   1.0, 40.0, 25.0, 0.5, key="inv_dis_max")

    st.markdown("---")
    if not st.button("🚀 Lancer le design inverse", type="primary", key="inv_ded_btn"):
        return

    with st.spinner("Optimisation en cours (évolution différentielle)…"):
        solutions = iml.find_parameters(
            inv_pipeline, target_um=target,
            constraints=c, n_solutions=n_solutions,
        )

    if not solutions:
        st.error("Aucune solution trouvée. Élargissez les contraintes.")
        return

    st.success(f"✅ {len(solutions)} solutions trouvées")

    # Tableau résultats
    st.markdown(f"### Solutions pour Ø = {target:.4f} µm")
    df_res = pd.DataFrame(solutions)

    def _style_row(row):
        err = row.get("error_um", 999)
        if isinstance(err, (int, float)):
            if err <= tolerance:
                return ["background-color:#1a3a2a;color:#3fb950"] * len(row)
            elif row.get("error_pct", 999) <= 10:
                return ["background-color:#2e2200;color:#d29922"] * len(row)
        return [""] * len(row)

    display_cols = ["rank","CON","VOL","FEE","DIS","Berry","diameter_pred","target","error_um","error_pct","converged"]
    display_cols = [c for c in display_cols if c in df_res.columns]
    col_labels = {
        "rank":"Rang","CON":"CON (%w/w)","VOL":"VOL (kV)","FEE":"FEE (mL/h)",
        "DIS":"DIS (cm)","Berry":"Berry","diameter_pred":"Ø prédit (µm)",
        "target":"Ø cible (µm)","error_um":"Erreur (µm)","error_pct":"Erreur (%)","converged":"Convergé",
    }
    df_display = df_res[display_cols].rename(columns=col_labels)
    st.dataframe(df_display.style.apply(_style_row, axis=1),
                 use_container_width=True, hide_index=True)

    n_ok = sum(1 for s in solutions if s.get("error_um", 999) <= tolerance)
    if n_ok > 0:
        st.success(f"🎯 {n_ok} solution(s) dans la tolérance ±{tolerance:.3f} µm")

    st.download_button(
        "📥 Exporter les solutions",
        df_res.to_csv(index=False).encode(),
        f"design_inverse_{target:.4f}um.csv", "text/csv",
    )

    # Meilleure solution
    best = solutions[0]
    st.markdown("---")
    st.markdown("### 🥇 Meilleure solution")
    bc1,bc2,bc3,bc4,bc5 = st.columns(5)
    def _card(col, label, val, cls="info"):
        col.markdown(f'<div class="metric-card {cls}"><h3>{label}</h3><h2>{val}</h2></div>',
                     unsafe_allow_html=True)
    _card(bc1, "CON",   f"{best['CON']:.1f} %w/w", "info")
    _card(bc2, "VOL",   f"{best['VOL']:.1f} kV",   "info")
    _card(bc3, "FEE",   f"{best['FEE']:.3f} mL/h", "info")
    _card(bc4, "DIS",   f"{best['DIS']:.1f} cm",   "info")
    _card(bc5, "Berry", f"{best['Berry']:.3f}",     "good" if best["Berry"] > 1 else "warn")

    bc6,bc7,bc8 = st.columns(3)
    err_cls = "good" if best["error_um"] <= tolerance else "warn" if best["error_pct"] <= 10 else "bad"
    _card(bc6, "Ø prédit",  f"{best['diameter_pred']:.4f} µm", err_cls)
    _card(bc7, "Erreur",    f"{best['error_um']:.4f} µm ({best['error_pct']:.2f}%)", err_cls)
    _card(bc8, "Berry zone",
          "✅ Fibres continues" if best["Berry"] > 3 else "⚠️ Mixte" if best["Berry"] > 1 else "❌ Perles",
          "good" if best["Berry"] > 3 else "warn" if best["Berry"] > 1 else "bad")

    # Radar
    import plotly.graph_objects as go2
    ctr = c  # constraints
    def norm(val, feat):
        mn = ctr.get(f"{feat}_min", 0)
        mx = ctr.get(f"{feat}_max", 1)
        return (val - mn) / max(mx - mn, 1e-9)

    feats_radar = ["CON","VOL","FEE","DIS","Berry"]
    bounds_max = {"Berry": 15.0}
    cats = [FEATURE_LABELS[f] for f in feats_radar] + [FEATURE_LABELS[feats_radar[0]]]
    for s in solutions[:min(4, len(solutions))]:
        vals = [norm(s.get(f, 0), f) if f != "Berry"
                else s.get("Berry",0)/bounds_max.get("Berry",15)
                for f in feats_radar]
        vals += [vals[0]]
        st.session_state.setdefault("_inv_radar_traces", [])

    fig_radar = go.Figure()
    colors_radar = ["#388bfd","#f85149","#d29922","#3fb950"]
    for idx, s in enumerate(solutions[:4]):
        vals = [norm(s.get(f,0), f) if f != "Berry"
                else min(s.get("Berry",0)/15, 1)
                for f in feats_radar]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=cats,
            fill="toself" if idx == 0 else None,
            fillcolor="rgba(56,139,253,0.18)" if idx == 0 else None,
            line=dict(color=colors_radar[idx], width=2 if idx==0 else 1,
                      dash="solid" if idx==0 else "dot"),
            name=f"#{s['rank']} Ø={s['diameter_pred']:.4f}µm",
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,1], color="#8b949e"),
                   angularaxis=dict(color="#c9d1d9"), bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#c9d1d9",
        legend=dict(bgcolor="rgba(0,0,0,0)"), height=380,
        title="Paramètres normalisés — top 4 solutions",
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _inverse_tab(engine, iml, inv_pipeline, df_exp, rec, use_dedicated=False):
    st.markdown("### 🎯 Trouver les paramètres pour un diamètre cible")

    # ── Mode dédié (5 features) ────────────────────────────────────────────────
    if use_dedicated and iml is not None and inv_pipeline is not None:
        _inverse_tab_dedicated(iml, inv_pipeline, df_exp, rec)
        return

    # ── Mode forward (fallback) ────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### Diamètre cible")
        target = st.number_input(
            "Diamètre désiré (µm)", min_value=0.01, max_value=50.0,
            value=0.50, step=0.01, format="%.4f",
            help="Diamètre moyen de la nanofibre que vous voulez obtenir",
        )
        tolerance = st.slider(
            "Tolérance acceptable (±µm)", 0.005, 1.0, 0.05, 0.005,
            format="%.3f",
            help="Résultats avec |erreur| ≤ tolérance seront surlignés",
        )

        st.markdown("#### Système chimique")
        use_all_polymers = st.checkbox("Tester tous les polymères disponibles", value=False)
        if use_all_polymers:
            polymers = [p for p in POLYMER_OPTIONS if p != "Autre"]
        else:
            polymers = st.multiselect(
                "Polymère(s)", [p for p in POLYMER_OPTIONS if p != "Autre"],
                default=["PCL"],
            )

        use_all_solvents = st.checkbox("Tester tous les solvants disponibles", value=False)
        if use_all_solvents:
            solvents = [s for s in SOLVENT_OPTIONS if s not in ("NONE","Autre")]
        else:
            solvents = st.multiselect(
                "Solvant(s)", [s for s in SOLVENT_OPTIONS if s not in ("NONE","Autre")],
                default=["CHF"],
            )

    with col_right:
        st.markdown("#### Contraintes procédé")
        c = DesignConstraints()
        cv1, cv2 = st.columns(2)
        with cv1:
            c.voltage_min  = st.number_input("Tension min (kV)",  0.1, 50.0, 5.0,  0.5)
            c.flow_min     = st.number_input("Débit min (mL/h)",  0.01, 5.0,  0.05, 0.01, format="%.2f")
            c.distance_min = st.number_input("Distance min (cm)", 1.0, 30.0, 5.0,  0.5)
            c.ratio_min    = st.number_input("Ratio poly. min (%w/w)", 1.0, 50.0, 3.0, 0.5)
        with cv2:
            c.voltage_max  = st.number_input("Tension max (kV)",  0.1, 50.0, 30.0, 0.5)
            c.flow_max     = st.number_input("Débit max (mL/h)",  0.05, 10.0, 3.0,  0.1)
            c.distance_max = st.number_input("Distance max (cm)", 1.0, 50.0, 25.0, 0.5)
            c.ratio_max    = st.number_input("Ratio poly. max (%w/w)", 1.0, 50.0, 25.0, 0.5)

        st.markdown("#### Méthode d'optimisation")
        method = st.selectbox("Méthode", [
            "differential_evolution",
            "grid_search",
            "nearest_neighbor",
            "pareto",
        ], format_func=lambda x: {
            "differential_evolution": "🧬 Évolution différentielle (recommandé, global)",
            "grid_search":            "🔲 Grid Search (exhaustif)",
            "nearest_neighbor":       "🔍 Nearest Neighbor (rapide, basé sur dataset)",
            "pareto":                 "⚖️ Pareto multi-objectif",
        }[x])

        n_results = st.slider("Nombre de solutions à retourner", 3, 20, 8)

        if method == "differential_evolution":
            maxiter = st.slider("Itérations max", 50, 500, 200)
        elif method == "grid_search":
            n_grid = st.slider("Résolution grille (par paramètre)", 5, 15, 8,
                               help="8 → 8⁴ = 4096 combinaisons")
        elif method == "pareto":
            st.markdown("**Objectif secondaire à minimiser :**")
            minimize_voltage = st.checkbox("Minimiser la tension", value=True)
            minimize_flow    = st.checkbox("Minimiser le débit",   value=False)
            n_grid_pareto    = st.slider("Résolution grille", 5, 12, 8)

    st.markdown("---")

    if not polymers or not solvents:
        st.warning("Sélectionnez au moins un polymère et un solvant.")
        return

    total_combos = len(polymers) * len(solvents)
    st.info(f"**{total_combos}** combinaison(s) à tester — {total_combos * (2 if method=='differential_evolution' else 1)} run(s) d'optimisation")

    if not st.button("🚀 Lancer le design inverse", type="primary"):
        return

    # ── Exécution
    engine.constraints = c
    logs   = []
    log_box = st.empty()
    prog_bar = st.progress(0)
    t0       = time.time()

    def cb(msg):
        logs.append(msg)
        log_box.code("\n".join(logs[-15:]))

    kwargs = {}
    if method == "differential_evolution": kwargs["maxiter"] = maxiter
    elif method == "grid_search":          kwargs["n_grid"]  = n_grid
    elif method == "pareto":
        kwargs["n_grid"]           = n_grid_pareto
        kwargs["minimize_voltage"] = minimize_voltage
        kwargs["minimize_flow"]    = minimize_flow

    with st.spinner("Optimisation en cours…"):
        results = engine.run_full_search(
            target_um       = target,
            polymers        = polymers,
            solvents        = solvents,
            method          = method,
            n_top_per_combo = max(2, n_results // max(1, total_combos)),
            n_top_total     = n_results,
            df_experiments  = df_exp,
            progress_cb     = cb,
            **kwargs,
        )

    elapsed = time.time() - t0
    prog_bar.progress(1.0)
    log_box.empty()

    if not results:
        st.error("Aucun résultat trouvé. Essayez d'élargir les contraintes ou de changer de méthode.")
        return

    st.success(f"✅ {len(results)} solutions trouvées en {elapsed:.1f}s")

    _display_results(results, target, tolerance, features, pipeline)


# ─────────────────────────────────────────────────────────────────────────────
def _display_results(results: list[InverseResult], target: float,
                     tolerance: float, features, pipeline):
    st.markdown("---")
    st.markdown(f"### 📋 Solutions pour Ø = {target:.4f} µm")

    df_res = pd.DataFrame([r.to_dict() for r in results])

    # Surlignage
    def _style_row(row):
        if row["Erreur (µm)"] <= tolerance:
            return ["background-color: #1a3a2a; color: #3fb950"] * len(row)
        elif row["Erreur (%)"] <= 10:
            return ["background-color: #2e2200; color: #d29922"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_res.style.apply(_style_row, axis=1),
        use_container_width=True, hide_index=True,
    )

    n_ok = sum(1 for r in results if r.error_um <= tolerance)
    if n_ok > 0:
        st.success(f"🎯 **{n_ok} solution(s)** dans la tolérance ±{tolerance:.3f} µm")

    # ── Export
    st.download_button(
        "📥 Exporter les solutions (CSV)",
        df_res.to_csv(index=False).encode(),
        f"inverse_design_{target:.4f}um.csv", "text/csv",
    )

    # ── Graphiques
    col1, col2 = st.columns(2)

    with col1:
        # Scatter : tension vs débit, coloré par erreur
        df_plot = pd.DataFrame({
            "Tension (kV)":   [r.voltage_kv   for r in results],
            "Débit (mL/h)":   [r.flow_ml_hr   for r in results],
            "Distance (cm)":  [r.distance_cm  for r in results],
            "Ratio (%)":      [r.polymer_ratio_ww for r in results],
            "Ø prédit (µm)":  [r.predicted_diameter for r in results],
            "Erreur (%)":     [r.error_pct    for r in results],
            "Polymère":       [r.polymer_1    for r in results],
            "Solvant":        [r.solvent_1    for r in results],
            "Rang":           [r.rank         for r in results],
        })
        fig = px.scatter(
            df_plot, x="Tension (kV)", y="Débit (mL/h)",
            color="Erreur (%)", size="Ø prédit (µm)",
            color_continuous_scale="RdYlGn_r",
            symbol="Polymère",
            hover_data=["Distance (cm)","Ratio (%)","Ø prédit (µm)","Rang"],
            title=f"Espace paramètres — Ø cible = {target:.4f} µm",
        )
        fig.add_hline(y=0, line_width=0)
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Bar chart erreur par rang
        fig2 = go.Figure()
        colors = ["#3fb950" if r.error_um <= tolerance
                  else "#d29922" if r.error_pct <= 10
                  else "#f85149"
                  for r in results]
        fig2.add_trace(go.Bar(
            x=[f"#{r.rank} {r.polymer_1}/{r.solvent_1}" for r in results],
            y=[r.error_pct for r in results],
            marker_color=colors,
            text=[f"{r.error_pct:.2f}%" for r in results],
            textposition="outside",
        ))
        fig2.add_hline(y=tolerance/target*100, line_dash="dash",
                       line_color="#3fb950",
                       annotation_text=f"Tolérance {tolerance/target*100:.1f}%")
        fig2.update_layout(
            title="Erreur (%) par solution",
            xaxis_title="Solution",
            yaxis_title="Erreur (%)",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", showlegend=False,
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Détail de la meilleure solution
    best = results[0]
    st.markdown("---")
    st.markdown("### 🥇 Meilleure solution — Fiche protocole")

    bc1, bc2, bc3, bc4 = st.columns(4)
    _card(bc1, "Polymère / Solvant", f"{best.polymer_1} / {best.solvent_1}")
    _card(bc2, "Tension",     f"{best.voltage_kv:.1f} kV",  "info")
    _card(bc3, "Débit",       f"{best.flow_ml_hr:.3f} mL/h","info")
    _card(bc4, "Distance",    f"{best.distance_cm:.1f} cm",  "info")

    bc5, bc6, bc7, bc8 = st.columns(4)
    _card(bc5, "Ratio polymère", f"{best.polymer_ratio_ww:.1f} %w/w", "info")
    _card(bc6, "Ø prédit",       f"{best.predicted_diameter:.4f} µm",
          "good" if best.error_um <= tolerance else "warn")
    _card(bc7, "Erreur",         f"{best.error_um:.4f} µm ({best.error_pct:.2f}%)",
          "good" if best.error_um <= tolerance else "warn")
    _card(bc8, "Méthode",        best.method)

    # Radar chart — visualisation multidimensionnelle de la meilleure solution
    st.markdown("#### Radar — Paramètres normalisés")
    c = engine.constraints
    params_norm = {
        "Tension":  (best.voltage_kv   - c.voltage_min)  / (c.voltage_max  - c.voltage_min),
        "Débit":    (best.flow_ml_hr   - c.flow_min)     / (c.flow_max     - c.flow_min),
        "Distance": (best.distance_cm  - c.distance_min) / (c.distance_max - c.distance_min),
        "Ratio":    (best.polymer_ratio_ww - c.ratio_min)/ (c.ratio_max    - c.ratio_min),
    }
    categories = list(params_norm.keys()) + [list(params_norm.keys())[0]]
    vals_radar  = list(params_norm.values()) + [list(params_norm.values())[0]]

    fig_radar = go.Figure(go.Scatterpolar(
        r=vals_radar, theta=categories,
        fill="toself", fillcolor="rgba(56,139,253,0.2)",
        line=dict(color="#388bfd", width=2),
        name=f"{best.polymer_1}/{best.solvent_1}",
    ))

    # Ajouter les autres solutions en grisé
    for r in results[1:min(4, len(results))]:
        rn = {
            "Tension":  (r.voltage_kv  - c.voltage_min)  / (c.voltage_max  - c.voltage_min),
            "Débit":    (r.flow_ml_hr  - c.flow_min)     / (c.flow_max     - c.flow_min),
            "Distance": (r.distance_cm - c.distance_min) / (c.distance_max - c.distance_min),
            "Ratio":    (r.polymer_ratio_ww - c.ratio_min)/(c.ratio_max    - c.ratio_min),
        }
        vr = list(rn.values()) + [list(rn.values())[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vr, theta=categories, fill="toself",
            fillcolor="rgba(139,148,158,0.1)",
            line=dict(color="#8b949e", width=1, dash="dot"),
            name=f"#{r.rank} {r.polymer_1}/{r.solvent_1}",
        ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0,1], color="#8b949e"),
            angularaxis=dict(color="#c9d1d9"),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#c9d1d9",
        legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#c9d1d9"),
        height=380,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Vérification croisée : courbe de sensibilité autour de la meilleure solution
    st.markdown("---")
    st.markdown("#### 🔬 Sensibilité locale autour de la solution optimale")
    _local_sensitivity(best, engine, features, pipeline)


def _local_sensitivity(best: InverseResult, engine, features, pipeline):
    """Courbes de sensibilité ±20% autour de la meilleure solution trouvée."""
    c = engine.constraints
    params = {
        "Tension (kV)":   (best.voltage_kv,    "voltage_kv",         c.voltage_min,  c.voltage_max),
        "Débit (mL/h)":   (best.flow_ml_hr,    "flow_rate_ml_hr",    c.flow_min,     c.flow_max),
        "Distance (cm)":  (best.distance_cm,   "distance_cm",        c.distance_min, c.distance_max),
        "Ratio poly (%)": (best.polymer_ratio_ww,"polymer_1_ratio_ww",c.ratio_min,   c.ratio_max),
    }

    from ml.features import build_prediction_input
    from ml.framework import MLFramework

    fig = go.Figure()
    colors_map = {
        "Tension (kV)":   "#388bfd",
        "Débit (mL/h)":   "#3fb950",
        "Distance (cm)":  "#d29922",
        "Ratio poly (%)": "#a371f7",
    }

    for label, (base_val, param_key, pmin, pmax) in params.items():
        delta = max((pmax - pmin) * 0.3, base_val * 0.3)
        sweep = np.linspace(
            max(pmin, base_val - delta),
            min(pmax, base_val + delta),
            20,
        )
        diams = []
        for v in sweep:
            row = {
                "polymer_1":          best.polymer_1,
                "polymer_2":          "NONE",
                "polymer_1_ratio_ww": best.polymer_ratio_ww,
                "polymer_2_ratio_ww": 0.0,
                "solvent_1":          best.solvent_1,
                "solvent_2":          "NONE",
                "solvent_ratio_1":    1.0,
                "solvent_ratio_2":    0.0,
                "voltage_kv":         best.voltage_kv,
                "distance_cm":        best.distance_cm,
                "flow_rate_ml_hr":    best.flow_ml_hr,
                "solution_viscosity": None,
                "solution_conductivity": None,
                "solution_surface_tension": None,
            }
            row[param_key] = float(v)
            try:
                X = build_prediction_input(row)
                missing = [f for f in features if f not in X.columns]
                for col in missing: X[col] = 0.0
                lp = pipeline.predict(X[features])
                diams.append(float(np.exp(lp[0])))
            except Exception:
                diams.append(np.nan)

        fig.add_trace(go.Scatter(
            x=sweep, y=diams, mode="lines+markers",
            name=label, line=dict(color=colors_map[label], width=2),
            marker=dict(size=5),
        ))
        # Point optimal
        fig.add_trace(go.Scatter(
            x=[base_val], y=[best.predicted_diameter],
            mode="markers", showlegend=False,
            marker=dict(color=colors_map[label], size=12, symbol="star"),
        ))

    fig.add_hline(y=best.target_diameter, line_dash="dash", line_color="#f85149",
                  annotation_text="Cible", annotation_font_color="#f85149")
    fig.update_layout(
        title="Sensibilité ±30% autour de la solution optimale",
        xaxis_title="Valeur du paramètre",
        yaxis_title="Diamètre prédit (µm)",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", height=420,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
def _exploration_tab(engine):
    st.markdown("### 🔭 Exploration : carte de diamètre prédit")
    st.markdown(
        "Visualisez le diamètre prédit sur toute la plage de deux paramètres "
        "en maintenant les autres fixes."
    )

    pipeline = engine.pipeline
    features = engine.features

    from ml.features import build_prediction_input

    c1, c2 = st.columns(2)
    with c1:
        polymer = st.selectbox("Polymère",  [p for p in POLYMER_OPTIONS if p != "Autre"], key="ex_p")
        solvent = st.selectbox("Solvant 1", [s for s in SOLVENT_OPTIONS if s not in ("NONE","Autre")], key="ex_s")
        ratio   = st.number_input("Ratio polymère (%w/w)", 1.0, 40.0, 10.0, key="ex_r")
    with c2:
        x_axis = st.selectbox("Axe X", ["Tension (kV)","Débit (mL/h)","Distance (cm)"], key="ex_x")
        y_axis = st.selectbox("Axe Y", ["Débit (mL/h)","Tension (kV)","Distance (cm)"], key="ex_y")
        n_pts  = st.slider("Résolution (par axe)", 8, 30, 15, key="ex_n")
        fixed_v  = st.number_input("Tension fixe (kV)", 1.0, 40.0, 15.0, key="ex_fv")
        fixed_f  = st.number_input("Débit fixe (mL/h)", 0.05, 5.0, 0.5,  key="ex_ff")
        fixed_d  = st.number_input("Distance fixe (cm)", 1.0, 30.0, 15.0, key="ex_fd")

    if st.button("🗺️ Générer la carte", type="primary", key="ex_btn"):
        axis_map = {
            "Tension (kV)":  ("voltage_kv",      engine.constraints.voltage_min,  engine.constraints.voltage_max),
            "Débit (mL/h)":  ("flow_rate_ml_hr", engine.constraints.flow_min,     engine.constraints.flow_max),
            "Distance (cm)": ("distance_cm",     engine.constraints.distance_min, engine.constraints.distance_max),
        }
        x_key, x_min, x_max = axis_map[x_axis]
        y_key, y_min, y_max = axis_map[y_axis]

        xs = np.linspace(x_min, x_max, n_pts)
        ys = np.linspace(y_min, y_max, n_pts)
        Z  = np.zeros((len(ys), len(xs)))

        with st.spinner("Calcul de la carte…"):
            for i, yv in enumerate(ys):
                for j, xv in enumerate(xs):
                    row = {
                        "polymer_1":          polymer,
                        "polymer_2":          "NONE",
                        "polymer_1_ratio_ww": ratio,
                        "polymer_2_ratio_ww": 0.0,
                        "solvent_1":          solvent,
                        "solvent_2":          "NONE",
                        "solvent_ratio_1":    1.0,
                        "solvent_ratio_2":    0.0,
                        "voltage_kv":         fixed_v,
                        "flow_rate_ml_hr":    fixed_f,
                        "distance_cm":        fixed_d,
                        "solution_viscosity": None,
                        "solution_conductivity": None,
                        "solution_surface_tension": None,
                    }
                    row[x_key] = float(xv)
                    row[y_key] = float(yv)
                    try:
                        X_in = build_prediction_input(row)
                        miss = [f for f in features if f not in X_in.columns]
                        for col in miss: X_in[col] = 0.0
                        lp = pipeline.predict(X_in[features])
                        Z[i, j] = float(np.exp(lp[0]))
                    except Exception:
                        Z[i, j] = np.nan

        fig = go.Figure(go.Contour(
            z=Z, x=xs, y=ys,
            colorscale="Viridis",
            contours=dict(showlabels=True, labelfont=dict(color="#e6edf3")),
            colorbar=dict(title="Ø prédit (µm)", tickfont=dict(color="#c9d1d9")),
            hovertemplate=f"{x_axis}: %{{x:.2f}}<br>{y_axis}: %{{y:.2f}}<br>Ø: %{{z:.4f}} µm<extra></extra>",
        ))
        fig.update_layout(
            title=f"Carte Ø prédit — {polymer}/{solvent} — ratio {ratio}%",
            xaxis_title=x_axis, yaxis_title=y_axis,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"Paramètres fixes : {['Tension','Débit','Distance'][['voltage_kv','flow_rate_ml_hr','distance_cm'].index(x_key if x_key!='voltage_kv' else 'flow_rate_ml_hr')]} … "
            f"Tensio={fixed_v} kV | Débit={fixed_f} mL/h | Distance={fixed_d} cm"
        )


# ─────────────────────────────────────────────────────────────────────────────
def _guide_tab(rec, use_dedicated=False):
    st.markdown("### 📖 Comment interpréter les résultats")

    r2 = rec.get("r2_test", 0)
    rmse = rec.get("rmse_test", 0)

    st.markdown(f"""
    #### Limites de précision du modèle actif

    Ton modèle a **R² = {r2:.3f}** et **RMSE = {rmse:.4f} µm** sur le jeu de test.
    Cela signifie que les prédictions ont une incertitude d'environ **±{rmse:.4f} µm**.

    Interprétation pratique :
    - Si tu vises **{0.5:.2f} µm** et l'erreur du modèle est **{rmse:.4f} µm**,
      la solution réelle pourrait se situer entre
      **{max(0, 0.5-2*rmse):.4f}** et **{0.5+2*rmse:.4f} µm** (intervalle 2σ).
    - Plus ton modèle est précis (R² > 0.90), plus tu peux faire confiance
      aux paramètres proposés.

    #### Couleurs des résultats

    - 🟢 **Vert** : erreur ≤ tolérance définie — solution dans la cible
    - 🟡 **Jaune** : erreur entre tolérance et 10% — solution proche
    - 🔴 **Rouge** : erreur > 10% — solution approximative

    #### Méthodes d'optimisation

    | Méthode | Quand l'utiliser | Temps |
    |---------|-----------------|-------|
    | **Évolution différentielle** | Par défaut — recherche globale robuste | ~10-60s |
    | **Grid Search** | Si tu veux être exhaustif sur une plage connue | ~30-120s |
    | **Nearest Neighbor** | Si tu veux rester proche des expériences déjà faites | <1s |
    | **Pareto multi-objectif** | Si tu veux minimiser aussi la tension ou le débit | ~30s |

    #### Conseils pratiques

    1. **Commence par Nearest Neighbor** pour voir si des expériences similaires
       existent déjà dans ta base.
    2. **Lance l'évolution différentielle** pour trouver la solution globalement optimale.
    3. **Vérifie la sensibilité locale** : si la courbe est plate autour du minimum,
       tu as une plage de paramètres acceptables — choisir au centre est plus sûr.
    4. **Réentraîne régulièrement** le modèle avec de nouvelles expériences pour
       améliorer la précision du design inverse.
    """)

    st.markdown("---")
    st.markdown("#### Exemple de workflow au labo")
    st.markdown("""
    ```
    1. Cible : Ø = 0.30 µm ± 0.02 µm
    2. Contraintes : tension 10-25 kV, débit 0.1-1.0 mL/h, distance 10-20 cm
    3. Système : PCL / CHF, ratio 8-12 %w/w
    4. Méthode : Évolution différentielle
    → Solution proposée : 18 kV, 0.3 mL/h, 15 cm, 10% PCL
    → Ø prédit : 0.298 µm (erreur : 0.002 µm = 0.7%)
    5. Valider par l'expérience, enregistrer le résultat réel
    6. Recommencer avec le modèle mis à jour
    ```
    """)


# ─────────────────────────────────────────────────────────────────────────────
def _exploration_tab_dedicated(iml: "InverseMLModel", pipeline):
    """Carte de contour pour le modèle inverse dédié (5 features)."""
    st.markdown("### 🔭 Carte de diamètre — Modèle inverse dédié")
    st.markdown("Visualisez le diamètre prédit en faisant varier deux des 5 paramètres physiques.")

    from ml.inverse_model1 import INVERSE_FEATURES, FEATURE_LABELS, FEATURE_UNITS, EPS
    import numpy as np
    import pandas as pd

    col1, col2 = st.columns(2)
    with col1:
        x_feat = st.selectbox("Axe X", INVERSE_FEATURES, index=1,
                              format_func=lambda x: FEATURE_LABELS[x])
        y_feat = st.selectbox("Axe Y", INVERSE_FEATURES, index=2,
                              format_func=lambda x: FEATURE_LABELS[x])
        n_pts  = st.slider("Résolution (par axe)", 8, 25, 15)
    with col2:
        st.markdown("**Valeurs fixes des autres paramètres :**")
        fixed = {}
        defaults = {"CON": 10.0, "VOL": 15.0, "FEE": 0.5, "DIS": 15.0, "Berry": 5.0}
        for f in INVERSE_FEATURES:
            if f not in [x_feat, y_feat]:
                fixed[f] = st.number_input(
                    f"{FEATURE_LABELS[f]} ({FEATURE_UNITS[f]})",
                    value=defaults.get(f, 1.0), key=f"exp_fix_{f}"
                )

    # Bornes des axes
    bounds = {"CON":(3,25),"VOL":(5,30),"FEE":(0.05,3),"DIS":(5,25),"Berry":(0,15)}
    x_range = st.slider(
        f"Plage {FEATURE_LABELS[x_feat]}",
        float(bounds[x_feat][0]), float(bounds[x_feat][1]),
        (float(bounds[x_feat][0]), float(bounds[x_feat][1])),
    )
    y_range = st.slider(
        f"Plage {FEATURE_LABELS[y_feat]}",
        float(bounds[y_feat][0]), float(bounds[y_feat][1]),
        (float(bounds[y_feat][0]), float(bounds[y_feat][1])),
    )

    if not st.button("🗺️ Générer la carte", type="primary", key="inv_map_btn"):
        return

    xs = np.linspace(x_range[0], x_range[1], n_pts)
    ys = np.linspace(y_range[0], y_range[1], n_pts)
    Z  = np.zeros((len(ys), len(xs)))

    with st.spinner("Calcul…"):
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                row = {**fixed, x_feat: float(xv), y_feat: float(yv)}
                df_row = pd.DataFrame([row])[INVERSE_FEATURES]
                try:
                    d, _ = iml.predict_diameter(pipeline, df_row)
                    Z[i, j] = float(d[0])
                except Exception:
                    Z[i, j] = np.nan

    fig = go.Figure(go.Contour(
        z=Z, x=xs, y=ys,
        colorscale="Viridis",
        contours=dict(showlabels=True, labelfont=dict(color="#e6edf3")),
        colorbar=dict(title="Ø prédit (µm)", tickfont=dict(color="#c9d1d9")),
        hovertemplate=(
            f"{FEATURE_LABELS[x_feat]}: %{{x:.2f}} {FEATURE_UNITS[x_feat]}<br>"
            f"{FEATURE_LABELS[y_feat]}: %{{y:.2f}} {FEATURE_UNITS[y_feat]}<br>"
            "Ø: %{z:.4f} µm<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=f"Carte Ø prédit — {FEATURE_LABELS[x_feat]} × {FEATURE_LABELS[y_feat]}",
        xaxis_title=f"{FEATURE_LABELS[x_feat]} ({FEATURE_UNITS[x_feat]})",
        yaxis_title=f"{FEATURE_LABELS[y_feat]} ({FEATURE_UNITS[y_feat]})",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", height=500,
    )
    st.plotly_chart(fig, use_container_width=True)