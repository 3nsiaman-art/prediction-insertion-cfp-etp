"""Analyse complète : préparation, EDA, modélisation, SHAP.
Projet : Prédiction de l'insertion professionnelle des diplômés des CFP (ONEF, promotion 2022-2023).
"""
import json, warnings, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, recall_score, confusion_matrix, roc_curve)
from sklearn.utils.class_weight import compute_sample_weight
import shap, joblib

warnings.filterwarnings("ignore")
OUT = "resultats"; FIG = OUT + "/fig"
os.makedirs(FIG, exist_ok=True)

# ---------- style
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.dpi": 200,
                     "savefig.bbox": "tight"})

# ---------- données
BASE = os.environ.get("BASE", "full")
REG = {1: "Kayes", 2: "Koulikoro", 3: "Sikasso", 4: "Ségou", 5: "Mopti", 6: "Tombouctou", 7: "Gao", 11: "Nioro",
       12: "Kita", 13: "Dioïla", 14: "Nara", 15: "Bougouni", 16: "Koutiala", 17: "San", 18: "Douentza", 19: "Bandiagara", 20: "Bamako"}
CENTRE_NORD = {5, 6, 7, 17, 18, 19}
if BASE == "full":
    raw = pd.read_csv("Base_CFPETP_2022-2023_V3.csv", encoding="utf-8-sig", na_values=[" ", ""], low_memory=False)
    # n'exporter aucune donnée nominative
    raw = raw.drop(columns=[c for c in ["Num_Quest","Pren_Enq","Pren_Sup","Nom_Etab","Q11a","Q11b","Q17a","Q17b"] if c in raw])
else:
    OUT = "resultats_cfp"; FIG = OUT + "/fig"
    raw = pd.read_csv("Base_CFP_2022-2023_V3_ML.csv", na_values=[" ", ""])
res = {"n": len(raw), "n_emp": int(raw.Emp.sum()), "n_nonemp": int((raw.Emp == 0).sum())}

df = pd.DataFrame({
    "femme": (raw.Q12num == 1).astype(int),
    "age": raw.Q13,
    "marie": (raw.Q14num == 2).astype(int),
    "niv_instr": raw.Q15num,
})
if BASE == "full":
    df["bt"] = (raw.diplome_num == 1).astype(int)
    df["cap"] = (raw.diplome_num == 2).astype(int)
    df["sante"] = (raw.Sect_form_num == 3).astype(int)
df["agropastoral"] = (raw.Sect_form_num == 1).astype(int)
df["services"] = (raw.Sect_form_num == 4).astype(int)
df["bamako"] = raw.zone
df["centre_nord"] = raw.region_act.isin(CENTRE_NORD).astype(int)
df["stage"] = (raw.Q23num == 1).astype(int)
df["duree_stage"] = raw.temps_stage.fillna(0)
df["stage_remunere"] = (raw.Q25num == 1).astype(int)
df["pere_occupe"] = raw.Q111SP
df["mere_occupee"] = raw.Q115SM
df["niv_pere"] = raw.Q110num
df["niv_mere"] = raw.Q114num
df["perso_menage"] = raw.PersoM
df["actifs_menage"] = raw.PersoAct
y = raw.Emp.astype(int).values
LABELS = {"femme": "Sexe féminin", "age": "Âge (années)", "marie": "Marié(e)", "niv_instr": "Niveau d'instruction",
          "bt": "Diplôme BT (ETP)", "cap": "Diplôme CAP (ETP)", "sante": "Filière santé",
          "agropastoral": "Filière agropastorale", "services": "Filière tertiaire", "bamako": "Établissement à Bamako",
          "centre_nord": "Région du Centre/Nord", "stage": "A effectué un stage", "duree_stage": "Durée du stage (classe)",
          "stage_remunere": "Stage rémunéré", "pere_occupe": "Père en activité", "mere_occupee": "Mère en activité",
          "niv_pere": "Niveau d'instruction du père", "niv_mere": "Niveau d'instruction de la mère",
          "perso_menage": "Taille du ménage (classe)", "actifs_menage": "Actifs occupés du ménage"}
X = df.copy()
os.makedirs(FIG, exist_ok=True)
df.assign(Emp=y, region=raw.region_act.map(REG)).to_csv(OUT + "/base_modele.csv", index=False)

# ---------- EDA
res["age_mean"] = float(raw.Q13.mean()); res["age_median"] = float(raw.Q13.median())
res["age_min"] = int(raw.Q13.min()); res["age_max"] = int(raw.Q13.max())
res["pct_femme"] = float(df.femme.mean()); res["pct_stage"] = float(df.stage.mean())
res["pct_bamako"] = float(df.bamako.mean()); res["taux_insertion"] = float(y.mean())
res["missing"] = raw.isna().sum()[raw.isna().sum() > 0].to_dict()
if "poids" in raw:
    res["pop_represente"] = float(raw.poids.sum()); res["taux_pondere"] = float(np.average(y, weights=raw.poids))
if "delai_1er_emploi" in raw:
    res["delai_mean"] = float(raw.delai_1er_emploi.dropna().mean()); res["n_jamais_emploi"] = int(raw.delai_1er_emploi.isna().sum())
    if "diplome_num" in raw:
        res["delai_par_diplome"] = {int(k): {"le1": float((g.delai_1er_emploi <= 1).sum() / len(g)), "jamais": int(g.delai_1er_emploi.isna().sum())} for k, g in raw.groupby("diplome_num")}
    res["delai_median"] = float(raw.delai_1er_emploi.dropna().median()); res["delai_le1"] = float((raw.delai_1er_emploi.dropna() <= 1).mean())

def tab(var, mapping, name):
    rows = []
    for k, lab in mapping.items():
        mask = var == k
        if mask.sum() == 0: continue
        w = raw.poids if "poids" in raw else pd.Series(1.0, index=raw.index)
        rows.append({"variable": name, "modalite": lab, "effectif": int(mask.sum()),
                     "pct": float(mask.mean()), "taux_insertion": float(y[mask].mean()),
                     "taux_pondere": float(np.average(y[mask], weights=w[mask]))})
    return rows
rows = []
if BASE == "full": rows += tab(raw.diplome_num, {1: "BT (ETP)", 2: "CAP (ETP)", 3: "Certificat CFP"}, "Type de diplôme")
rows += tab(raw.Q12num, {1: "Femme", 2: "Homme"}, "Sexe")
rows += tab(raw.tranch_age, {1: "18-24 ans", 2: "25-34 ans", 3: "35 ans et plus"}, "Âge")
rows += tab(raw.Q14num, {1: "Célibataire", 2: "Marié(e)", 3: "Autre"}, "Situation matrimoniale")
rows += tab(raw.Sect_form_num, {1: "Agropastoral", 2: "Industrie, BTP et artisanat", 3: "Santé", 4: "Tertiaire (gestion, services)"}, "Secteur de formation")
rows += tab(raw.zone, {1: "District de Bamako", 0: "Autres régions"}, "Zone")
rows += tab(raw.Q23num, {1: "Oui", 2: "Non"}, "Stage effectué")
rows += tab(raw.temps_stage.fillna(0), {0: "Sans stage", 1: "1 à 3 mois", 2: "4 à 6 mois", 3: "7 à 12 mois", 4: "13 à 24 mois", 5: "Plus de 24 mois"}, "Durée du stage")
rows += tab(raw.Q111SP, {1: "Oui", 0: "Non"}, "Père en activité")
rows += tab(raw.Q115SM, {1: "Oui", 0: "Non"}, "Mère en activité")
desc = pd.DataFrame(rows); desc.to_csv(OUT + "/descriptif.csv", index=False)

reg = raw.groupby("region_act").agg(effectif=("Emp", "size"), taux=("Emp", "mean")).reset_index()
reg["region"] = reg.region_act.map(REG); reg.sort_values("effectif", ascending=False).to_csv(OUT + "/regions.csv", index=False)

# tests bivariés (Fisher pour les binaires)
tests = []
for c in [c for c in ["femme", "marie", "bt", "cap", "sante", "agropastoral", "services", "bamako"] if c in df] + ["centre_nord", "stage", "stage_remunere", "pere_occupe", "mere_occupee"]:
    t = pd.crosstab(df[c], y)
    if t.shape == (2, 2):
        OR, p = fisher_exact(t.values)
        tests.append({"var": c, "label": LABELS[c], "taux_1": float(y[df[c] == 1].mean()),
                      "taux_0": float(y[df[c] == 0].mean()), "n_1": int((df[c] == 1).sum()), "p_fisher": float(p)})
for c in ["age", "niv_instr", "duree_stage", "niv_pere", "niv_mere", "perso_menage", "actifs_menage"]:
    u, p = mannwhitneyu(df[c][y == 1], df[c][y == 0])
    tests.append({"var": c, "label": LABELS[c], "moy_inseres": float(df[c][y == 1].mean()),
                  "moy_non_inseres": float(df[c][y == 0].mean()), "p_mannwhitney": float(p)})
pd.DataFrame(tests).to_csv(OUT + "/tests_bivaries.csv", index=False)

# --- figures EDA
fig, ax = plt.subplots(figsize=(6.2, 2.4))
ax.barh(["Non inséré", "Inséré"], [res["n_nonemp"], res["n_emp"]], color=[ORANGE, BLUE], height=0.55)
for i, v in enumerate([res["n_nonemp"], res["n_emp"]]):
    ax.text(v + 2, i, f"{v} ({v/res['n']:.1%})", va="center", color=TXT)
ax.set_xlabel("Nombre de diplômés"); ax.set_xlim(0, res["n"]*1.15); ax.grid(axis="y", visible=False)
ax.set_title(f"Situation d'insertion en mai 2026 (n = {res['n']})")
fig.savefig(FIG + "/fig_cible.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.hist([raw.Q13[y == 1], raw.Q13[y == 0]], bins=range(16, 60, 3), stacked=True, color=[BLUE, ORANGE],
        label=["Inséré", "Non inséré"], edgecolor="white", linewidth=1)
ax.set_xlabel("Âge à l'enquête (années)"); ax.set_ylabel("Effectif"); ax.legend(frameon=False)
ax.set_title("Distribution de l'âge selon la situation d'insertion")
fig.savefig(FIG + "/fig_age.png"); plt.close(fig)

sub = desc[desc.variable.isin(["Type de diplôme", "Sexe", "Secteur de formation", "Zone", "Stage effectué", "Situation matrimoniale"])]
sub = sub[sub.effectif >= 3]
fig, ax = plt.subplots(figsize=(6.4, 0.32*len(sub)+1.2))
lab = [f"{v} : {m} (n={n})" for v, m, n in zip(sub.variable, sub.modalite, sub.effectif)]
ax.barh(lab[::-1], (sub.taux_insertion * 100)[::-1], color=BLUE, height=0.6)
ax.axvline(res["taux_insertion"] * 100, color=TXT2, ls="--", lw=1)
ax.text(res["taux_insertion"] * 100 + 0.3, len(lab) - 0.4, "moyenne", color=TXT2, fontsize=8)
for i, v in enumerate((sub.taux_insertion * 100)[::-1]):
    ax.text(v - 1, i, f"{v:.0f} %", va="center", ha="right", color="white", fontsize=8)
ax.set_xlim(0, 100); ax.set_xlabel("Taux d'insertion (%)"); ax.grid(axis="y", visible=False)
ax.set_title("Taux d'insertion par caractéristique")
fig.savefig(FIG + "/fig_taux_groupes.png"); plt.close(fig)

r2 = reg.sort_values("effectif")
fig, ax = plt.subplots(figsize=(6.4, 0.25*len(r2)+1))
ax.barh(r2.region, r2.effectif, color=BLUE, height=0.6)
for i, (n, t) in enumerate(zip(r2.effectif, r2.taux)):
    ax.text(n + 0.5, i, f"{n}  (insertion {t:.0%})", va="center", fontsize=8, color=TXT)
ax.set_xlim(0, r2.effectif.max()*1.35); ax.set_xlabel("Nombre de diplômés enquêtés"); ax.grid(axis="y", visible=False)
ax.set_title("Répartition des diplômés par région du centre de formation")
fig.savefig(FIG + "/fig_regions.png"); plt.close(fig)

# corrélations
corr = X.corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=7); ax.set_yticklabels(corr.columns, fontsize=7)
ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.75, label="ρ de Spearman")
ax.set_title("Corrélations entre variables explicatives")
fig.savefig(FIG + "/fig_corr.png"); plt.close(fig)
res["max_corr"] = sorted([(a, b, float(corr.loc[a, b])) for i, a in enumerate(corr) for b in corr.columns[i+1:]],
                         key=lambda t: -abs(t[2]))[:6]

# ---------- modélisation
pos_label_minor = 0  # classe d'intérêt pour le PR-AUC : non-insertion

def make_models():
    return {
        "Régression logistique": Pipeline([("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))]),
        "Arbre de décision": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=5, max_features="sqrt",
                                                  class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                                        subsample=0.8, random_state=42),
    }

def metrics(yt, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(yt, p),
            "pr_auc_non_insertion": average_precision_score(1 - yt, 1 - p),
            "balanced_acc": balanced_accuracy_score(yt, pred),
            "rappel_non_insertion": recall_score(yt, pred, pos_label=0, zero_division=0),
            "rappel_insertion": recall_score(yt, pred, pos_label=1, zero_division=0),
            "f1_macro": f1_score(yt, pred, average="macro", zero_division=0),
            "brier": brier_score_loss(yt, p)}

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=2026)
allm = {}
oof_store = {}
names = list(make_models().keys()) + ["Référence (classe majoritaire)"]
for name in names:
    scores = []
    oof_sum = np.zeros(len(y)); oof_cnt = np.zeros(len(y))
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        m = DummyClassifier(strategy="prior") if name.startswith("Référence") else make_models()[name]
        if name == "Gradient boosting":
            m.fit(X.iloc[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        else:
            m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        oof_sum[te] += p; oof_cnt[te] += 1
        if name.startswith("Référence"):
            s = {"roc_auc": 0.5, "pr_auc_non_insertion": float((y[te] == 0).mean()),
                 "balanced_acc": 0.5, "rappel_non_insertion": 0.0, "rappel_insertion": 1.0,
                 "f1_macro": f1_score(y[te], np.ones_like(y[te]), average="macro", zero_division=0),
                 "brier": brier_score_loss(y[te], p)}
        else:
            s = metrics(y[te], p)
        scores.append(s)
    sd = pd.DataFrame(scores)
    allm[name] = {"mean": sd.mean().to_dict(), "std": sd.std().to_dict()}
    oof_store[name] = oof_sum / oof_cnt
    print(name, {k: round(v, 3) for k, v in sd.mean().items()})
res["cv"] = allm
tbl = pd.DataFrame({n: {k: f"{allm[n]['mean'][k]:.3f} ± {allm[n]['std'][k]:.3f}" for k in allm[n]['mean']} for n in names}).T
tbl.to_csv(OUT + "/cv_resultats.csv")

# recherche d'hyperparamètres (CV imbriquée légère) pour RF et GB
inner = StratifiedKFold(5, shuffle=True, random_state=1)
outer = StratifiedKFold(5, shuffle=True, random_state=7)
grids = {
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
                        {"max_depth": [3, 4, 6, None], "min_samples_leaf": [1, 3, 5]}),
    "Arbre de décision": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [3, 5, 8, 12]}),
    "Régression logistique": (Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
                              {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
}
nested = {}
for n, (est, grid) in grids.items():
    outs = []; bests = []
    for tr, te in outer.split(X, y):
        g = GridSearchCV(est, grid, scoring="roc_auc", cv=inner, n_jobs=-1).fit(X.iloc[tr], y[tr])
        outs.append(roc_auc_score(y[te], g.predict_proba(X.iloc[te])[:, 1])); bests.append(g.best_params_)
    g = GridSearchCV(est, grid, scoring="roc_auc", cv=inner, n_jobs=-1).fit(X, y)
    nested[n] = {"auc_outer_mean": float(np.mean(outs)), "auc_outer_std": float(np.std(outs)),
                 "best_params_full": {k: (None if v is None else (float(v) if isinstance(v, float) else v)) for k, v in g.best_params_.items()}}
    print("nested", n, nested[n])
res["nested"] = nested

# figure comparaison
order = ["Régression logistique", "Arbre de décision", "Random Forest", "Gradient boosting"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, key, title in [(axes[0], "roc_auc", "ROC-AUC"), (axes[1], "balanced_acc", "Exactitude équilibrée")]:
    mu = [allm[n]["mean"][key] for n in order]; sd = [allm[n]["std"][key] for n in order]
    ax.barh(order[::-1], mu[::-1], xerr=sd[::-1], color=BLUE, height=0.55,
            error_kw={"ecolor": TXT2, "lw": 1, "capsize": 3})
    ax.axvline(0.5, color=ORANGE, ls="--", lw=1)
    for i, v in enumerate(mu[::-1]): ax.text(0.02, i, f"{v:.3f}", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_title(title); ax.grid(axis="y", visible=False)
axes[1].set_yticklabels([])
fig.suptitle("Validation croisée stratifiée répétée (5 plis × 20 répétitions)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG + "/fig_cv.png"); plt.close(fig)

# ROC out-of-fold moyennées
fig, ax = plt.subplots(figsize=(4.8, 4.4))
cols = [BLUE, ORANGE, AQUA, VIOLET]
for n, c in zip(order, cols):
    fpr, tpr, _ = roc_curve(y, oof_store[n])
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{n} (AUC = {roc_auc_score(y, oof_store[n]):.2f})")
ax.plot([0, 1], [0, 1], color=TXT2, ls="--", lw=1)
ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.set_title("Courbes ROC (prédictions hors échantillon)")
fig.savefig(FIG + "/fig_roc.png"); plt.close(fig)
res["oof_auc"] = {n: float(roc_auc_score(y, oof_store[n])) for n in order}

# matrices de confusion out-of-fold (seuil 0,5)
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.6))
res["confusion"] = {}
for ax, n in zip(axes, order):
    cm = confusion_matrix(y, (oof_store[n] >= 0.5).astype(int), labels=[0, 1])
    res["confusion"][n] = cm.tolist()
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color=TXT, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Non ins.", "Inséré"], fontsize=8)
    ax.set_yticklabels(["Non ins.", "Inséré"], fontsize=8); ax.grid(False)
    ax.set_title(n, fontsize=9); ax.set_xlabel("Prédit", fontsize=8)
axes[0].set_ylabel("Observé", fontsize=8)
fig.tight_layout(); fig.savefig(FIG + "/fig_confusion.png"); plt.close(fig)

# ---------- modèles finaux sur toute la base
final = make_models()
for n, m in final.items():
    if n == "Gradient boosting": m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    else: m.fit(X, y)

lr = final["Régression logistique"]
coef = pd.DataFrame({"var": X.columns, "label": [LABELS[c] for c in X.columns],
                     "coef_std": lr.named_steps["clf"].coef_[0]})
coef["odds_ratio_1sd"] = np.exp(coef.coef_std)
coef = coef.sort_values("coef_std"); coef.to_csv(OUT + "/lr_coefs.csv", index=False)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.barh([LABELS[v] for v in coef["var"]], coef.coef_std, color=[ORANGE if v < 0 else BLUE for v in coef.coef_std], height=0.6)
ax.axvline(0, color=TXT2, lw=1); ax.grid(axis="y", visible=False)
ax.set_xlabel("Coefficient standardisé (log-odds pour +1 écart-type)")
ax.set_title("Régression logistique régularisée : coefficients")
fig.savefig(FIG + "/fig_lr_coefs.png"); plt.close(fig)

dt = final["Arbre de décision"]
res["tree_text"] = export_text(dt, feature_names=list(X.columns))
res["prior_ratio"] = float(y.mean() / (1 - y.mean()))
fig, ax = plt.subplots(figsize=(15, 5.6))
dt_vis = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, class_weight="balanced", random_state=42).fit(X, y)
plot_tree(dt_vis, feature_names=[LABELS[c] for c in X.columns], class_names=["Non inséré", "Inséré"], filled=True,
          impurity=False, proportion=True, rounded=True, fontsize=8, precision=2, ax=ax)
fig.savefig(FIG + "/fig_arbre.png"); plt.close(fig)

rf = final["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.barh([LABELS[c] for c in imp.index], imp.values, color=BLUE, height=0.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Diminution moyenne de l'impureté (Gini)"); ax.set_title("Random Forest : importance des variables")
fig.savefig(FIG + "/fig_rf_importance.png"); plt.close(fig)
res["rf_importance"] = imp.sort_values(ascending=False).to_dict()

# ---------- SHAP (Random Forest)
expl = shap.TreeExplainer(rf)
sv = expl.shap_values(X)
sv1 = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
base = expl.expected_value[1] if np.ndim(expl.expected_value) > 0 else expl.expected_value
mean_abs = pd.Series(np.abs(sv1).mean(0), index=X.columns).sort_values(ascending=False)
res["shap_mean_abs"] = mean_abs.to_dict(); res["shap_base"] = float(base)
# direction : corrélation valeur/shap
res["shap_direction"] = {c: float(np.corrcoef(X[c], sv1[:, i])[0, 1]) if X[c].std() > 0 else 0.0 for i, c in enumerate(X.columns)}
Xl = X.rename(columns=LABELS)
plt.figure()
shap.summary_plot(sv1, Xl, show=False, plot_size=(7, 5), max_display=12)
_f = plt.gcf()
_f.axes[0].set_xlabel("Valeur SHAP (effet sur la probabilité d'insertion)")
if len(_f.axes) > 1:
    _cb = _f.axes[-1]; _cb.set_ylabel("Valeur de la variable", fontsize=9)
    _cb.set_yticklabels(["Faible", "Élevée"])
plt.title("SHAP : contribution des variables à la probabilité d'insertion", fontsize=10)
plt.savefig(FIG + "/fig_shap_beeswarm.png"); plt.close("all")

top = mean_abs.head(12)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh([LABELS[c] for c in top.index], top.values, color=BLUE, height=0.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("|valeur SHAP| moyenne (points de probabilité)"); ax.set_title("Importance globale SHAP (Random Forest)")
fig.savefig(FIG + "/fig_shap_bar.png"); plt.close(fig)

# dépendance pour l'âge et la durée de stage
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
for ax, c in zip(axes, ["age", "duree_stage"]):
    i = list(X.columns).index(c)
    jitter = np.random.default_rng(0).normal(0, 0.06, len(X)) if c == "duree_stage" else 0
    ax.scatter(X[c] + jitter, sv1[:, i], s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color=TXT2, lw=1); ax.set_xlabel(LABELS[c]); ax.set_ylabel("Valeur SHAP")
fig.suptitle("Graphiques de dépendance SHAP", fontsize=10); fig.tight_layout()
fig.savefig(FIG + "/fig_shap_dependance.png"); plt.close(fig)

# explication locale : profil le moins probable
p_rf = rf.predict_proba(X)[:, 1]
idx = int(np.argmin(p_rf))
plt.figure()
shap.plots._waterfall.waterfall_legacy(base, sv1[idx], feature_names=list(Xl.columns), features=Xl.iloc[idx].values,
                                        max_display=10, show=False)
for _ax in plt.gcf().axes:
    _ax.set_yticklabels([t.get_text().replace("other features", "autres variables") for t in _ax.get_yticklabels()])
for _t in plt.gcf().findobj(matplotlib.text.Text):
    if "other features" in _t.get_text(): _t.set_text(_t.get_text().replace("other features", "autres variables"))
plt.title(f"Explication locale d'un profil (probabilité prédite = {p_rf[idx]:.2f})", fontsize=10)
plt.savefig(FIG + "/fig_shap_waterfall.png", bbox_inches="tight"); plt.close("all")
res["waterfall_profile"] = {"idx": idx, "p": float(p_rf[idx]), "x": X.iloc[idx].to_dict()}

# seuil : analyse sur OOF RF
rows = []
for t in [0.5, 0.6, 0.7, 0.8]:
    pred = (oof_store["Random Forest"] >= t).astype(int)
    rows.append({"seuil": t, "rappel_non_ins": recall_score(y, pred, pos_label=0), "rappel_ins": recall_score(y, pred, pos_label=1),
                 "balanced": balanced_accuracy_score(y, pred), "n_signales": int((pred == 0).sum())})
res["seuils"] = rows

# sauvegarde des modèles pour l'application
joblib.dump({"models": final, "features": list(X.columns), "labels": LABELS, "regions": REG,
             "centre_nord": sorted(CENTRE_NORD), "explainer_base": float(base)}, OUT + "/modeles.joblib")
json.dump(res, open(OUT + "/resultats.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: res[k] for k in ["nested", "oof_auc", "confusion", "seuils", "shap_mean_abs"]}, ensure_ascii=False, indent=1, default=str))
