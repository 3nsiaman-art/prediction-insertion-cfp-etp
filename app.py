"""Application Streamlit : probabilité d'insertion professionnelle d'un diplômé CFP/ETP (Mali).
Lancement : streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Insertion des diplômés CFP/ETP", layout="wide")

@st.cache_resource
def charger():
    b = joblib.load("modeles.joblib")
    rf = b["models"]["Random Forest"]
    return b, rf, shap.TreeExplainer(rf)

bundle, rf, explainer = charger()
FEATS, LAB = bundle["features"], bundle["labels"]
PRIOR = bundle.get("prior_ratio", 505 / 191)  # rapport insérés / non insérés dans l'échantillon

def corriger(p_bal):
    """Correction a priori (King et Zeng, 2001) : ramène la probabilité issue d'un modèle
    entraîné avec des poids de classe équilibrés à l'échelle de la population observée."""
    odds = p_bal / (1 - p_bal) * PRIOR
    return odds / (1 + odds)

st.title("Prédiction de l'insertion professionnelle des diplômés CFP et ETP")
st.caption("Modèle : Random Forest entraîné sur l'enquête de suivi ONEF de la promotion 2022-2023 (n = 696). "
           "Situation d'emploi observée en mai 2026.")

with st.sidebar:
    st.header("Profil du diplômé")
    diplome = st.selectbox("Type de diplôme", ["Certificat CFP", "CAP (ETP)", "BT (ETP)"])
    secteur = st.selectbox("Secteur de formation", ["Industrie, BTP et artisanat", "Agropastoral", "Santé", "Tertiaire (gestion, services)"])
    sexe = st.radio("Sexe", ["Homme", "Femme"], horizontal=True)
    age = st.slider("Âge", 18, 57, 25)
    marie = st.checkbox("Marié(e)")
    niv = st.select_slider("Niveau d'instruction (code enquête)", options=[1, 2, 3, 4], value=2)
    zone = st.selectbox("Localisation de l'établissement", ["District de Bamako", "Autre région du Sud/Ouest", "Région du Centre/Nord"])
    st.subheader("Stage")
    stage = st.checkbox("A effectué un stage", value=True)
    duree = st.selectbox("Durée du stage", ["1 à 3 mois", "4 à 6 mois", "7 à 12 mois", "13 à 24 mois", "Plus de 24 mois"], disabled=not stage)
    remu = st.checkbox("Stage rémunéré", disabled=not stage)
    st.subheader("Ménage et parents")
    pere = st.checkbox("Père en activité")
    mere = st.checkbox("Mère en activité")
    npere = st.select_slider("Niveau d'instruction du père (code)", options=[1, 2, 3, 4, 5], value=1)
    nmere = st.select_slider("Niveau d'instruction de la mère (code)", options=[1, 2, 3, 4, 5], value=1)
    perso = st.select_slider("Taille du ménage (classe)", options=[1, 2, 3], value=2)
    actifs = st.select_slider("Actifs occupés du ménage", options=[0, 1, 2, 3], value=1)

DUREES = {"1 à 3 mois": 1, "4 à 6 mois": 2, "7 à 12 mois": 3, "13 à 24 mois": 4, "Plus de 24 mois": 5}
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

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Probabilité d'être en emploi", f"{p:.0%}")
    st.progress(p)
    if p_bal < 0.5:
        st.warning("Probabilité inférieure à la moyenne observée : profil à risque, un accompagnement ciblé est recommandé.")
    else:
        st.success("Probabilité supérieure à la moyenne observée : profil favorable à l'insertion.")
    st.caption(f"Taux moyen observé dans l'échantillon : {PRIOR / (1 + PRIOR):.0%}. "
               "Estimation indicative, AUC en validation croisée ≈ 0,73.")
with c2:
    st.subheader("Pourquoi cette prédiction ?")
    sv = explainer.shap_values(X)
    sv1 = sv[0, :, 1] if np.ndim(sv) == 3 else sv[1][0]
    contrib = pd.Series(sv1, index=[f"{LAB[f]} = {x[f]}" for f in FEATS]).sort_values(key=np.abs, ascending=False).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(contrib.index, contrib.values, color=["#f47230" if v < 0 else "#257de0" for v in contrib.values])
    ax.axvline(0, color="#666666", lw=1)
    ax.set_xlabel("Contribution SHAP (← défavorable | favorable →)")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)

with st.expander("Méthode et limites"):
    st.markdown("""
- Données : enquête de suivi de l'ONEF, promotion 2022-2023 (CFP, CAP, BT), 696 diplômés.
- Variable prédite : être en emploi (salarié ou indépendant) en mai 2026.
- Modèle : Random Forest (500 arbres, profondeur 6) ; probabilités corrigées du rééquilibrage des classes.
- Les facteurs mis en évidence sont des **associations**, pas des effets causaux.
""")
