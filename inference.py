import argparse
import os
import random
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import pretraiter                    # phase 1
from extraction_features import extraire, segmenter

NOMS_CLASSES = ["Sain", "Tumeur"]
SEUIL_DECISION = 0.5        # P(tumeur) >= 0.5 -> "Tumeur". Le baisser augmente la sensibilité
EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASSES_CONNUES = {"glioma", "meningioma", "notumor", "pituitary"}

def charger_modele(chemin):
    paquet = joblib.load(chemin)                 # {"modele": ..., "features": [...]}
    return paquet["modele"], paquet["features"]


def diagnostiquer(chemin_image, modele, noms_features):
    """Applique les phases 1 et 2 puis le modèle à UNE image brute."""
    etapes = pretraiter(chemin_image)            # phase 1
    img = etapes["finale"]
    features = extraire(img)                     # phase 2
    x = np.array([[features[n] for n in noms_features]])   # même ordre qu'à l'entraînement
    proba = float(modele.predict_proba(x)[0, 1])
    verdict = int(proba >= SEUIL_DECISION)
    return {"brute": etapes["brute"], "finale": img, "seg": segmenter(img),
            "proba": proba, "verdict": verdict}


def vraie_classe(chemin):
    """Si l'image est rangée dans un dossier glioma/notumor/..., on connaît la réponse."""
    parent = Path(chemin).parent.name.lower()
    return parent if parent in CLASSES_CONNUES else None


def image_superposee(res):
    """Image prétraitée + contour du cerveau (bleu) + zones hyper-intenses (orange)."""
    rgb = cv2.cvtColor(res["finale"], cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(res["seg"]["cerveau"].astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, (0, 120, 255), 2)
    z = res["seg"]["zones"]
    rgb[z] = (0.4 * rgb[z] + 0.6 * np.array([255, 80, 0])).astype(np.uint8)
    return rgb


def titre_verdict(res, nom_fichier, verite=None):
    verdict = NOMS_CLASSES[res["verdict"]]
    titre = f"{nom_fichier} → {verdict} (P(tumeur) = {res['proba']:.0%})"
    if verite:
        attendu = 0 if verite == "notumor" else 1
        titre += f"\nvraie classe : {verite} — {'CORRECT' if attendu == res['verdict'] else 'ERREUR'}"
    return titre


def figure_diagnostic(res, chemin_image, sortie):
    """Figure explicative : ce que le modèle a « regardé » pour décider."""
    couleur = "#C0392B" if res["verdict"] else "#27AE60"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    axes[0].imshow(res["brute"], cmap="gray"); axes[0].set_title("IRM d'origine")
    axes[1].imshow(res["finale"], cmap="gray"); axes[1].set_title("Après phase 1 (CLAHE)")
    axes[2].imshow(image_superposee(res))
    axes[2].set_title("Cerveau (bleu) / zones hyper-intenses (orange)")
    for a in axes:
        a.axis("off")
    fig.suptitle(titre_verdict(res, Path(chemin_image).name, vraie_classe(chemin_image)),
                 color=couleur, fontsize=13, fontweight="bold")
    fig.tight_layout(pad=1.5)
    chemin = os.path.join(sortie, f"{Path(chemin_image).stem}_diagnostic.png")
    fig.savefig(chemin, dpi=100)
    plt.close(fig)


def predire(chemin, modele, noms_features, sortie):
    """Une image ou un dossier entier (sous-dossiers compris)."""
    os.makedirs(sortie, exist_ok=True)
    p = Path(chemin)
    images = [p] if p.is_file() else sorted(f for f in p.rglob("*")
                                            if f.suffix.lower() in EXTENSIONS)
    lignes = []
    for img in images:
        res = diagnostiquer(img, modele, noms_features)
        figure_diagnostic(res, img, sortie)
        verite = vraie_classe(img)
        print(f"{img.name:30s} {NOMS_CLASSES[res['verdict']]:7s} P(tumeur) = {res['proba']:.3f}"
              + (f"   (vraie classe : {verite})" if verite else ""))
        lignes.append({"image": str(img), "verdict": NOMS_CLASSES[res["verdict"]],
                       "proba_tumeur": round(res["proba"], 4), "vraie_classe": verite})

    df = pd.DataFrame(lignes)
    df.to_csv(os.path.join(sortie, "predictions.csv"), index=False)
    connues = df.dropna(subset=["vraie_classe"])
    if len(connues):
        attendu = np.where(connues["vraie_classe"] == "notumor", "Sain", "Tumeur")
        print(f"\nBonnes réponses : {(connues['verdict'] == attendu).mean():.1%} "
              f"sur {len(connues)} images dont la classe est connue")
    print(f"Figures et predictions.csv enregistrés dans {sortie}/")


def galerie(dossier_test, modele, noms_features, sortie, n_par_classe=2):
    """Grille d'exemples tirés au hasard dans Testing (2 par classe) : figure pour le rapport."""
    random.seed(0)
    choix = []
    for classe in sorted(CLASSES_CONNUES):
        fichiers = sorted(f for f in (Path(dossier_test) / classe).glob("*")
                          if f.suffix.lower() in EXTENSIONS)
        choix += random.sample(fichiers, min(n_par_classe, len(fichiers)))
    colonnes = 4
    lignes = int(np.ceil(len(choix) / colonnes))
    fig, axes = plt.subplots(lignes, colonnes, figsize=(4.2 * colonnes, 4.6 * lignes))
    for a, chemin in zip(axes.ravel(), choix):
        res = diagnostiquer(chemin, modele, noms_features)
        verite = vraie_classe(chemin)
        juste = (0 if verite == "notumor" else 1) == res["verdict"]
        a.imshow(image_superposee(res))
        a.set_title(f"vraie : {verite}\nprédite : {NOMS_CLASSES[res['verdict']]} "
                    f"({res['proba']:.0%})", color="#27AE60" if juste else "#C0392B")
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout(pad=1.5)
    os.makedirs(sortie, exist_ok=True)
    chemin = os.path.join(sortie, "phase4_galerie.png")
    fig.savefig(chemin, dpi=100)
    print(f"Figure enregistrée : {chemin}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 4 : aide au diagnostic sur de nouvelles IRM")
    ap.add_argument("--modele", default="models/svm.joblib", help="modèle de la phase 3")
    ap.add_argument("--image", help="une IRM brute ou un dossier d'IRM")
    ap.add_argument("--galerie", help="dossier Testing : grille d'exemples pour le rapport")
    ap.add_argument("--sortie", default="outputs/predictions")
    args = ap.parse_args()

    modele, noms_features = charger_modele(args.modele)
    if args.image:
        predire(args.image, modele, noms_features, args.sortie)
    if args.galerie:
        galerie(args.galerie, modele, noms_features, "outputs")
    if not args.image and not args.galerie:
        print("Ajoute --image CHEMIN et/ou --galerie data/brain_tumor/Testing")
    print("⚠ Outil pédagogique d'aide au diagnostic : il ne remplace pas l'avis d'un radiologue.")