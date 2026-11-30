"""Application Streamlit : probabilité d'insertion professionnelle d'un diplômé CFP/ETP (Mali).
Lancement : streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Insertion des diplômés CFP/ETP", page_icon="🎓", layout="wide")

BLEU, BLEU_FONCE, ORANGE, VERT, GRIS = "#257de0", "#1F4E79", "#f47230", "#1a9e5c", "#6b7280"

# ------------------------------------------------------------------ style
st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px;}}
[data-testid="stSidebar"] {{background: #f3f6fa;}}
[data-testid="stSidebar"] h2 {{color: {BLEU_FONCE}; font-size: 1.15rem;}}
.hero {{background: linear-gradient(120deg, {BLEU_FONCE} 0%, {BLEU} 100%); color: white;
        padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}}
.hero h1 {{color: white; font-size: 1.9rem; margin: 0 0 .35rem 0; line-height: 1.25;}}
.hero p {{color: #dbe8f7; margin: 0 0 .8rem 0; font-size: .98rem;}}
.badge {{display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
         padding: .18rem .7rem; border-radius: 999px; margin: 0 .35rem .3rem 0; font-size: .82rem; color: white;}}
.card {{background: white; border: 1px solid #e5e7eb; border-radius: 16px; padding: 1.3rem 1.4rem;
        box-shadow: 0 1px 3px rgba(16,24,40,.06); height: 100%;}}
.card h3 {{font-size: 1.05rem; color: {BLEU_FONCE}; margin: 0 0 .8rem 0;}}
.kpi {{text-align: center;}}
.kpi .lab {{color: {GRIS}; font-size: .85rem;}}
.kpi .val {{font-size: 1.5rem; font-weight: 700; color: {BLEU_FONCE};}}
.verdict {{border-radius: 12px; padding: .75rem 1rem; margin-top: .9rem; font-size: .93rem;}}
.pill {{display: inline-block; padding: .2rem .6rem; border-radius: 999px; font-size: .85rem; margin: .15rem .2rem .15rem 0;}}
.pill-pos {{background: #e6f0fb; color: {BLEU_FONCE};}}
.pill-neg {{background: #fdeee6; color: #a3400f;}}
.small {{color: {GRIS}; font-size: .82rem;}}
.footer {{color: {GRIS}; font-size: .8rem; text-align: center; margin-top: 2rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def charger():
    b = joblib.load("modeles.joblib")
    rf = b["models"]["Random Forest"]
    return b, rf, shap.TreeExplainer(rf)


bundle, rf, explainer = charger()
FEATS = bundle["features"]
PRIOR = bundle.get("prior_ratio", 505 / 191)  # rapport insérés / non insérés dans l'échantillon
MOY = PRIOR / (1 + PRIOR)


def corriger(p_bal):
    """Correction a priori (King et Zeng, 2001) : ramène la probabilité du modèle entraîné avec
    des poids de classe équilibrés à l'échelle de la population observée."""
    odds = p_bal / (1 - p_bal) * PRIOR
    return odds / (1 + odds)


# ------------------------------------------------------------------ en-tête
st.markdown(f"""
<div class="hero">
  <h1>🎓 Prédiction de l'insertion professionnelle des diplômés CFP et ETP</h1>
  <p>Estimez la probabilité qu'un diplômé de la formation professionnelle ou de l'enseignement technique soit en emploi,
  et découvrez les facteurs qui l'expliquent.</p>
  <span class="badge">Enquête de suivi ONEF · promotion 2022-2023</span>
  <span class="badge">696 diplômés</span>
  <span class="badge">Random Forest</span>
  <span class="badge">AUC ≈ 0,73</span>
  <span class="badge">Explications SHAP</span>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ saisie
DUREES = {"1 à 3 mois": 1, "4 à 6 mois": 2, "7 à 12 mois": 3, "13 à 24 mois": 4, "Plus de 24 mois": 5}
with st.sidebar:
    st.markdown("## 👤 Profil du diplômé")
    st.markdown("**Formation**")
    diplome = st.selectbox("Type de diplôme", ["Certificat CFP", "CAP (ETP)", "BT (ETP)"])
    secteur = st.selectbox("Secteur de formation", ["Industrie, BTP et artisanat", "Agropastoral", "Santé", "Tertiaire (gestion, services)"])
    zone = st.selectbox("Localisation de l'établissement", ["District de Bamako", "Autre région du Sud/Ouest", "Région du Centre/Nord"])
    st.divider()
    st.markdown("**Caractéristiques individuelles**")
    sexe = st.radio("Sexe", ["Homme", "Femme"], horizontal=True)
    age = st.slider("Âge", 18, 57, 25)
    marie = st.checkbox("Marié(e)")
    niv = st.select_slider("Niveau d'instruction (code enquête)", options=[1, 2, 3, 4], value=2)
    st.divider()
    st.markdown("**Stage**")
    stage = st.toggle("A effectué un stage", value=True)
    duree = st.selectbox("Durée du stage", list(DUREES), disabled=not stage)
    remu = st.checkbox("Stage rémunéré", disabled=not stage)
    st.divider()
    with st.expander("**Ménage et parents**", expanded=False):
        actifs = st.select_slider("Actifs occupés du ménage", options=[0, 1, 2, 3], value=1)
        perso = st.select_slider("Taille du ménage (classe)", options=[1, 2, 3], value=2)
        pere = st.checkbox("Père en activité")
        mere = st.checkbox("Mère en activité")
        npere = st.select_slider("Niveau d'instruction du père (code)", options=[1, 2, 3, 4, 5], value=1)
        nmere = st.select_slider("Niveau d'instruction de la mère (code)", options=[1, 2, 3, 4, 5], value=1)

x = {
    "femme": int(sexe == "Femme"), "age": age, "marie": int(marie), "niv_instr": niv,
    "bt": int(diplome == "BT (ETP)"), "cap": int(diplome == "CAP (ETP)"),
    "sante": int(secteur == "Santé"), "agropastoral": int(secteur == "Agropastoral"),
    "services": int(secteur.startswith("Tertiaire")),
    "bamako": int(zone == "District de Bamako"), "centre_nord": int(zone == "Région du Centre/Nord"),
    "stage": int(stage), "duree_stage": DUREES[duree] if stage else 0, "stage_remunere": int(stage and remu),
    "pere_occupe": int(pere), "mere_occupee": int(mere), "niv_pere": npere, "niv_mere": nmere,
    "perso_menage": perso, "actifs_menage": actifs,
}
X = pd.DataFrame([x])[FEATS]
p_bal = float(rf.predict_proba(X)[0, 1])
p = corriger(p_bal)
sv = explainer.shap_values(X)
sv1 = sv[0, :, 1] if np.ndim(sv) == 3 else sv[1][0]
phi = dict(zip(FEATS, sv1))

# Regroupement des contributions par facteur lisible (les valeurs SHAP sont additives)
stage_txt = f"oui, {duree.lower()}" + (", rémunéré" if remu else "") if stage else "non"
GROUPES = [
    (f"Type de diplôme : {diplome}", ["bt", "cap"]),
    (f"Secteur : {secteur}", ["sante", "agropastoral", "services"]),
    (f"Localisation : {zone}", ["bamako", "centre_nord"]),
    (f"Stage : {stage_txt}", ["stage", "duree_stage", "stage_remunere"]),
    (f"Sexe : {sexe.lower()}", ["femme"]),
    (f"Âge : {age} ans", ["age"]),
    ("Situation matrimoniale : " + ("marié(e)" if marie else "non marié(e)"), ["marie"]),
    (f"Niveau d'instruction : code {niv}", ["niv_instr"]),
    (f"Actifs occupés du ménage : {actifs}", ["actifs_menage"]),
    (f"Taille du ménage : classe {perso}", ["perso_menage"]),
    ("Parents (activité et instruction)", ["pere_occupe", "mere_occupee", "niv_pere", "niv_mere"]),
]
contrib = pd.Series({lab: sum(phi[v] for v in vs) for lab, vs in GROUPES}).sort_values(key=np.abs, ascending=False)

# ------------------------------------------------------------------ onglets
tab1, tab2, tab3 = st.tabs(["🎯 Prédiction", "📊 Facteurs déterminants", "ℹ️ Méthode et limites"])

with tab1:
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        favorable = p >= MOY
        couleur = VERT if favorable else ORANGE
        ecart = 100 * (p - MOY)
        angle = 360 * p
        st.markdown(f"""
        <div class="card" style="text-align:center">
          <h3>Probabilité d'être en emploi</h3>
          <div style="width:190px;height:190px;margin:0.4rem auto;border-radius:50%;
               background:conic-gradient({couleur} {angle}deg, #e9eef5 {angle}deg);display:flex;align-items:center;justify-content:center">
            <div style="width:146px;height:146px;border-radius:50%;background:white;display:flex;flex-direction:column;align-items:center;justify-content:center">
              <div style="font-size:2.6rem;font-weight:800;color:{couleur};line-height:1">{p:.0%}</div>
              <div class="small">{'+' if ecart >= 0 else '−'}{abs(ecart):.0f} pts vs moyenne</div>
            </div>
          </div>
          <div class="verdict" style="background:{'#e8f6ee' if favorable else '#fdeee6'};color:{'#11643b' if favorable else '#a3400f'}">
            {'✅ <b>Profil favorable</b> : probabilité supérieure à la moyenne observée.' if favorable
             else '⚠️ <b>Profil à risque</b> : probabilité inférieure à la moyenne observée ; un accompagnement ciblé est recommandé.'}
          </div>
          <p class="small" style="margin-top:.8rem">Moyenne observée : {MOY:.0%} des diplômés en emploi en mai 2026.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        top = contrib.head(8)[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        cols = [BLEU if v >= 0 else ORANGE for v in top.values]
        ax.barh(top.index, 100 * top.values, color=cols, height=0.62)
        for i, v in enumerate(100 * top.values):
            ax.text(v + (0.15 if v >= 0 else -0.15), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right",
                    fontsize=9, color="#374151")
        ax.axvline(0, color="#9ca3af", lw=1)
        lim = max(1.0, 100 * np.abs(top.values).max() * 1.3)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("Contribution (points de probabilité)   ← défavorable | favorable →", fontsize=9, color="#374151")
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9.5)
        ax.tick_params(axis="x", labelsize=8.5, colors="#6b7280")
        ax.grid(axis="x", color="#eef0f3"); ax.set_axisbelow(True)
        fig.tight_layout()
        box = st.container(border=True)
        box.markdown(f'<h3 style="font-size:1.05rem;color:{BLEU_FONCE};margin:.2rem 0 0 0">Pourquoi cette prédiction ?</h3>', unsafe_allow_html=True)
        box.pyplot(fig, use_container_width=True)
        atouts = [k for k, v in contrib.items() if v > 0.01][:3]
        freins = [k for k, v in contrib.items() if v < -0.01][:3]
        html = ""
        if atouts:
            html += "<b>Atouts :</b> " + "".join(f'<span class="pill pill-pos">{a}</span>' for a in atouts) + "<br>"
        if freins:
            html += "<b>Freins :</b> " + "".join(f'<span class="pill pill-neg">{f}</span>' for f in freins)
        box.markdown(html or '<span class="small">Aucun facteur ne s\'écarte nettement de la moyenne.</span>', unsafe_allow_html=True)

with tab2:
    st.markdown("#### Ce qui compte le plus pour l'insertion (ensemble des 696 diplômés)")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        imp = pd.Series({"Actifs occupés du ménage": 4.4, "Stage (réalisation, durée)": 4.4, "Type de diplôme (BT, CAP)": 3.8,
                         "Localisation (Bamako, Centre/Nord)": 3.8, "Âge": 3.2, "Sexe": 2.8, "Contexte parental": 1.9,
                         "Secteur de formation": 1.8, "Taille du ménage": 1.0, "Niveau d'instruction": 0.7}).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.barh(imp.index, imp.values, color=BLEU, height=0.6)
        for i, v in enumerate(imp.values):
            ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=9)
        ax.set_xlabel("|SHAP| moyen (points de probabilité)", fontsize=9)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9.5); ax.grid(axis="x", color="#eef0f3"); ax.set_axisbelow(True)
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)
        st.caption("Importance globale des groupes de variables selon les valeurs SHAP du Random Forest.")
    with g2:
        taux = pd.DataFrame({
            "Groupe": ["Certificat CFP", "CAP (ETP)", "BT (ETP)", "Homme", "Femme", "Avec stage", "Sans stage", "Bamako", "Autres régions"],
            "Taux": [91.7, 66.1, 65.8, 76.9, 66.3, 76.6, 66.7, 76.9, 69.9]})
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(taux.Groupe[::-1], taux.Taux[::-1], color=BLEU_FONCE, height=0.6)
        ax.axvline(72.6, color=ORANGE, ls="--", lw=1.2)
        ax.text(73.5, -0.85, "moyenne 72,6 %", color=ORANGE, fontsize=8)
        ax.set_ylim(-1.2, 8.6)
        for i, v in enumerate(taux.Taux[::-1]):
            ax.text(v - 1, i, f"{v:.0f} %", va="center", ha="right", color="white", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 100); ax.set_xlabel("Taux d'insertion en mai 2026 (%)", fontsize=9)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9.5); ax.grid(axis="x", color="#eef0f3"); ax.set_axisbelow(True)
        fig.tight_layout(); st.pyplot(fig, use_container_width=True)
        st.caption("Taux d'insertion observés selon quelques caractéristiques.")
    k1, k2, k3, k4 = st.columns(4)
    for col, lab, val in [(k1, "Diplômés enquêtés", "696"), (k2, "Taux d'insertion", "72,6 %"),
                          (k3, "AUC (validation croisée)", "0,73"), (k4, "Variables explicatives", "20")]:
        col.markdown(f'<div class="card kpi"><div class="lab">{lab}</div><div class="val">{val}</div></div>', unsafe_allow_html=True)

with tab3:
    st.markdown("""
**Données.** Enquête de suivi de l'Observatoire National de l'Emploi et de la Formation (ONEF), promotion 2022-2023 :
696 diplômés (180 certificats CFP, 221 CAP et 295 BT). Aucune donnée nominative n'est utilisée par l'application.

**Variable prédite.** Être en emploi (salarié ou indépendant) en mai 2026, environ trois ans après la sortie de formation.

**Modèle.** Random Forest (500 arbres, profondeur maximale 6), comparé à la régression logistique, à l'arbre de décision
et au gradient boosting par validation croisée stratifiée répétée (5 plis × 20). AUC moyenne ≈ 0,73.

**Explications.** Les contributions sont des valeurs SHAP regroupées par facteur ; leur somme explique l'écart entre la
prédiction et la situation moyenne. Les probabilités sont corrigées du rééquilibrage des classes (correction de King et Zeng).

**Limites.** Les facteurs identifiés sont des **associations** et non des effets causaux. Une part importante de l'insertion
dépend d'éléments non observés (réseau professionnel, motivation, conjoncture locale). L'outil sert à repérer des profils
à accompagner, pas à décider du sort d'un individu.
""")

st.markdown('<div class="footer">Projet informatique · Master 1 Intelligence Artificielle · Dakar Institute of Technology · N\'faly SIAMAN</div>',
            unsafe_allow_html=True)
