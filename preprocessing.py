import argparse
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


TAILLE = 256                 # taille finale des images (carré)
CLAHE_CLIP = 2.0             # limite d'amplification du contraste
CLAHE_TUILES = (8, 8)        # nombre de régions locales
SEUIL_FOND = 15              # en dessous : fond noir
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def lire_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None: 
        raise ValueError(f"Image illisible : {path}")
    return img

def recadrer_sur_tete(img, marge=5):
    """Trouve le plus grand objet non noir (la tête) et recadre autour."""
    flou = cv2.GaussianBlur(img, (5, 5), 0)
    _, masque = cv2.threshold(flou, SEUIL_FOND, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img                                   # image entièrement noire
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < 0.05 * img.size:                      # objet trop petit : on ne touche à rien
        return img
    y0, x0 = max(y - marge, 0), max(x - marge, 0)
    return img[y0:y + h + marge, x0:x + w + marge]

def mettre_au_carre(img, taille=TAILLE):
    """Complète l'image en carré avec du noir (évite de déformer le cerveau),
    puis la redimensionne en taille x taille."""
    cote = max(img.shape)
    carre = np.zeros((cote, cote), np.uint8)
    dy, dx = (cote - img.shape[0]) // 2, (cote - img.shape[1]) // 2
    carre[dy:dy + img.shape[0], dx:dx + img.shape[1]] = img
    return cv2.resize(carre, (taille, taille), interpolation=cv2.INTER_AREA)

def debruiter(img):
    """Filtre médian : supprime le bruit impulsionnel en gardant les contours nets."""
    return cv2.medianBlur(img, 3)


def appliquer_clahe(img, clip=CLAHE_CLIP, tuiles=CLAHE_TUILES):
    """CLAHE : égalise l'histogramme tuile par tuile, en limitant l'amplification
    (clipLimit) pour ne pas renforcer le bruit."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tuiles)
    return clahe.apply(img)

def pretraiter(path):
    """Retourne un dictionnaire avec chaque étape (utile pour les figures du rapport)."""
    brute = lire_image(path)
    recadree = mettre_au_carre(recadrer_sur_tete(brute))
    debruitee = debruiter(recadree)
    finale = appliquer_clahe(debruitee)
    return {"brute": brute, "recadree": recadree, "finale": finale}


def lister_images(dossier):
    """Liste (chemin, classe) pour un dossier contenant un sous-dossier par classe."""
    items = []
    for classe in CLASSES:
        for f in sorted((Path(dossier) / classe).glob("*")):
            if f.suffix.lower() in EXTENSIONS:
                items.append((f, classe))
    return items

def visualiser(dossier_data, sortie="outputs"):
    """Une image par classe : brute / recadrée / après CLAHE / histogrammes."""
    os.makedirs(sortie, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(16, 4 * len(CLASSES)))
    for ligne, classe in zip(axes, CLASSES):
        path = sorted((Path(dossier_data) / "Training" / classe).glob("*"))
        etapes = pretraiter(path[0])
        ligne[0].imshow(etapes["brute"], cmap="gray")
        ligne[0].set_title(f"{classe} — brute {etapes['brute'].shape[1]}x{etapes['brute'].shape[0]}")
        ligne[1].imshow(etapes["recadree"], cmap="gray")
        ligne[1].set_title(f"Recadrée {TAILLE}x{TAILLE}")
        ligne[2].imshow(etapes["finale"], cmap="gray")
        ligne[2].set_title("Après médian + CLAHE")
        tete = etapes["recadree"] > SEUIL_FOND          # pixels de la tête seulement
        ligne[3].hist(etapes["recadree"][tete], bins=64, range=(0, 256), alpha=0.6, label="avant CLAHE")
        ligne[3].hist(etapes["finale"][tete], bins=64, range=(0, 256), alpha=0.6, label="après CLAHE")
        ligne[3].set_title("Histogrammes (fond noir exclu)")
        ligne[3].legend()
        for a in ligne[:3]:
            a.axis("off")
    fig.tight_layout(pad=1.5)
    path = os.path.join(sortie, "phase1_pretraitement.png")
    fig.savefig(path, dpi=100)
    print(f"Figure enregistrée : {path}")


def comparer_egalisations(dossier_data, sortie="outputs"):
    """Compare : aucune égalisation / égalisation globale / CLAHE (argument pour le rapport)."""
    path = sorted((Path(dossier_data) / "Training" / "glioma").glob("*"))[0]
    img = debruiter(mettre_au_carre(recadrer_sur_tete(lire_image(path))))
    versions = {"Sans égalisation": img,
                "Égalisation globale": cv2.equalizeHist(img),
                "CLAHE": appliquer_clahe(img)}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for a, (titre, v) in zip(axes, versions.items()):
        a.imshow(v, cmap="gray"); a.set_title(titre); a.axis("off")
    fig.tight_layout(pad=1.5)
    path = os.path.join(sortie, "phase1_comparaison_egalisation.png")
    fig.savefig(path, dpi=100)
    print(f"Figure enregistrée : {path}")

def sauver_dataset(dossier_data, dossier_sortie):
    """Prétraite tout le dataset et l'enregistre avec la même arborescence,
    pour que les phases suivantes partent d'images déjà prêtes."""
    total = 0
    for split in ("Training", "Testing"):
        items = lister_images(Path(dossier_data) / split)
        for chemin, classe in items:
            dest = Path(dossier_sortie) / split / classe
            dest.mkdir(parents=True, exist_ok=True)
            img = pretraiter(chemin)["finale"]
            cv2.imwrite(str(dest / (chemin.stem + ".png")), img)
        total += len(items)
        print(f"{split} : {len(items)} images prétraitées")
    print(f"Total : {total} images enregistrées dans {dossier_sortie}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 1 : prétraitement des IRM")
    ap.add_argument("--data", required=True, help="dossier contenant Training/ et Testing/")
    ap.add_argument("--visualiser", action="store_true", help="générer les figures")
    ap.add_argument("--sauver", default=None, help="dossier où enregistrer les images prétraitées")
    args = ap.parse_args()

    if args.visualiser:
        visualiser(args.data)
        comparer_egalisations(args.data)
    if args.sauver:
        sauver_dataset(args.data, args.sauver)
    if not args.visualiser and not args.sauver:
        print("Ajoute --visualiser et/ou --sauver DOSSIER")