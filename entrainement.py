import argparse
import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

# SVC(probability=True) est signalé "déprécié" dans les versions récentes de scikit-learn
warnings.filterwarnings("ignore", category=FutureWarning)

NOMS_CLASSES = ["Sain", "Tumeur"]
COLONNES_INFO = ["classe", "label", "chemin"]     # colonnes qui ne sont pas des caractéristiques
GRAINE = 42                       

def charger(dossier="outputs"):
    train = pd.read_csv(os.path.join(dossier, "features_train.csv"))
    test = pd.read_csv(os.path.join(dossier, "features_test.csv"))
    noms_features = [c for c in train.columns if c not in COLONNES_INFO]
    print(f"Entraînement : {len(train)} images  (sain = {(train.label == 0).sum()}, "
          f"tumeur = {(train.label == 1).sum()})")
    print(f"Test         : {len(test)} images  (sain = {(test.label == 0).sum()}, "
          f"tumeur = {(test.label == 1).sum()})")
    print(f"Caractéristiques : {len(noms_features)}")
    return train, test, noms_features

def definir_modeles():
    """Chaque modèle = un pipeline + la grille d'hyperparamètres à tester.
    class_weight='balanced' compense le déséquilibre (3 types de tumeurs contre 1 sain)."""
    svm = Pipeline([
        ("normalisation", StandardScaler()),      # le SVM utilise des distances : on met
        ("clf", SVC(probability=True,             # toutes les features à la même échelle
                    class_weight="balanced", random_state=GRAINE)),
    ])
    grille_svm = {
        "clf__kernel": ["rbf", "linear"],
        "clf__C": [0.1, 1, 10, 100],              # C grand = marge plus stricte
        "clf__gamma": ["scale", 0.01, 0.001],     # portée d'influence d'un point (noyau rbf)
    }
    arbre = Pipeline([                            # pas besoin de normaliser pour un arbre
        ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=GRAINE)),
    ])
    grille_arbre = {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [3, 5, 8, 12, None],    # limite la profondeur = limite le surapprentissage
        "clf__min_samples_leaf": [1, 5, 10, 20],
    }
    return {"svm": (svm, grille_svm), "arbre": (arbre, grille_arbre)}

def entrainer(nom, pipeline, grille, X, y):
    """GridSearchCV teste toutes les combinaisons de la grille. Chacune est évaluée par
    validation croisée à 5 plis : on entraîne sur 4/5 du train et on valide sur le 1/5
    restant, 5 fois. On garde la combinaison au meilleur F1 macro moyen."""
    print(f"\n--- Recherche des hyperparamètres : {nom} ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    recherche = GridSearchCV(pipeline, grille, cv=cv, scoring="f1_macro", n_jobs=-1)
    recherche.fit(X, y)
    print(f"Meilleurs paramètres : {recherche.best_params_}")
    print(f"F1 macro en validation croisée : {recherche.best_score_:.3f}")
    return recherche

def evaluer(nom, modele, test, noms_features, sortie="outputs"):
    X, y = test[noms_features].values, test["label"].values
    y_pred = modele.predict(X)
    y_proba = modele.predict_proba(X)[:, 1]          # probabilité d'être une tumeur

    print(f"\n===== {nom.upper()} — résultats sur le jeu de test =====")
    print(classification_report(y, y_pred, target_names=NOMS_CLASSES, digits=3))

    # taux de bonne classification par type de tumeur
    par_type = (test.assign(correct=(y_pred == y))
                    .groupby("classe")["correct"].agg(["size", "mean"])
                    .rename(columns={"size": "nb_images", "mean": "taux_correct"}))
    print("Taux de bonne classification par type :")
    print(par_type.round(3).to_string())
    par_type.to_csv(os.path.join(sortie, f"phase3_par_type_{nom}.csv"))

    # matrice de confusion + courbe ROC
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, y_pred, display_labels=NOMS_CLASSES,
                                            cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title(f"Matrice de confusion — {nom}")
    axes[0].set_xlabel("Classe prédite")
    axes[0].set_ylabel("Classe réelle")
    RocCurveDisplay.from_predictions(y, y_proba, name=nom, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="hasard")
    axes[1].set_xlabel("Taux de faux positifs (1 - spécificité)")
    axes[1].set_ylabel("Taux de vrais positifs (sensibilité)")
    axes[1].set_title("Courbe ROC")
    axes[1].legend(loc="lower right")
    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(sortie, f"phase3_evaluation_{nom}.png"), dpi=110)
    plt.close(fig)
    
    return {
        "modele": nom,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "sensibilite": recall_score(y, y_pred),               # tumeurs bien détectées
        "specificite": recall_score(y, y_pred, pos_label=0),  # sains bien reconnus
        "f1": f1_score(y, y_pred),
        "auc": roc_auc_score(y, y_proba),
    }


def figures_arbre(modele, noms_features, sortie="outputs"):
    """L'arbre est interprétable : on montre ses règles et les features qu'il utilise."""
    arbre = modele.named_steps["clf"]
    importance = pd.Series(arbre.feature_importances_, index=noms_features)
    importance = importance.sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    importance[::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Arbre de décision — 15 caractéristiques les plus importantes")
    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(sortie, "phase3_importance_features.png"), dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(arbre, max_depth=3, feature_names=noms_features, class_names=NOMS_CLASSES,
              filled=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title("Arbre de décision (3 premiers niveaux)")
    fig.savefig(os.path.join(sortie, "phase3_arbre.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 3 : entraînement SVM / arbre de décision")
    ap.add_argument("--features", default="outputs", help="dossier des CSV de la phase 2")
    ap.add_argument("--modele", choices=["svm", "arbre", "les_deux"], default="les_deux")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    train, test, noms_features = charger(args.features)
    X_train, y_train = train[noms_features].values, train["label"].values

    modeles = definir_modeles()
    a_entrainer = ["svm", "arbre"] if args.modele == "les_deux" else [args.modele]
    resultats = []

    for nom in a_entrainer:
        pipeline, grille = modeles[nom]
        recherche = entrainer(nom, pipeline, grille, X_train, y_train)
        meilleur = recherche.best_estimator_
        res = evaluer(nom, meilleur, test, noms_features, args.features)
        res["params"] = json.dumps(recherche.best_params_)
        resultats.append(res)
        if nom == "arbre":
            figures_arbre(meilleur, noms_features, args.features)
        # on sauvegarde le modèle ET la liste des features (même ordre en phase 4)
        joblib.dump({"modele": meilleur, "features": noms_features},
                    os.path.join("models", f"{nom}.joblib"))
        print(f"Modèle enregistré : models/{nom}.joblib")

    tableau = pd.DataFrame(resultats)
    tableau.to_csv(os.path.join(args.features, "phase3_resultats.csv"), index=False)
    print("\n===== COMPARAISON DES MODÈLES (jeu de test) =====")
    print(tableau.drop(columns="params").round(3).to_string(index=False))



