import argparse
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASSE_SAINE = "notumor"            # label 0 ; les 3 types de tumeur -> label 1
EXTENSIONS = {".jpg", ".jpeg", ".png"}
EPAISSEUR_CRANE = 0.06              # part de la taille de la tête retirée par érosion
NIVEAUX_GLCM = 32                   # niveaux de gris après quantification pour la GLCM
DISTANCES_GLCM = (1, 3)             # distances entre pixels comparés
PROPRIETES_GLCM = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
LBP_POINTS, LBP_RAYON = 8, 1
BINS_HIST = 16

def garder_plus_grande_region(masque):
    """Garde uniquement la plus grande composante connexe d'un masque binaire."""
    n, etiquettes, stats_cc, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8), 8)
    if n <= 1:
        return masque.astype(bool)
    plus_grande = 1 + np.argmax(stats_cc[1:, cv2.CC_STAT_AREA])
    return etiquettes == plus_grande


def segmenter_tete(img):
    """Étape 1 : Otsu choisit automatiquement le seuil qui sépare le mieux
    les pixels sombres (fond) des pixels clairs (tête)."""
    flou = cv2.GaussianBlur(img, (5, 5), 0)
    seuil, binaire = cv2.threshold(flou, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binaire = cv2.morphologyEx(binaire, cv2.MORPH_OPEN, noyau)      # retire les petits points
    tete = garder_plus_grande_region(binaire > 0)
    tete = ndi.binary_fill_holes(tete)                              # bouche les ventricules sombres
    return tete, float(seuil)

def retirer_crane(tete):
    """Étape 2 : le crâne forme un anneau très clair autour du cerveau.
    On érode le masque de la tête d'une épaisseur proportionnelle à sa taille."""
    ys, xs = np.where(tete)
    if ys.size == 0:
        return tete
    taille = max(ys.max() - ys.min(), xs.max() - xs.min())
    k = max(3, int(taille * EPAISSEUR_CRANE) | 1)                   # taille impaire
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cerveau = garder_plus_grande_region(cv2.erode(tete.astype(np.uint8), noyau) > 0)
    # sécurité : si l'érosion a presque tout effacé, on garde la tête entière
    return cerveau if cerveau.sum() > 0.3 * tete.sum() else tete


def zones_hyperintenses(img, roi):
    """Étape 3 : second seuillage DANS le cerveau. Otsu coupe toujours en deux classes,
    même sur un cerveau sain : on exige donc aussi que le pixel soit atypique
    (au-dessus de moyenne + 2 écarts-types)."""
    valeurs = img[roi]
    otsu, _ = cv2.threshold(valeurs.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    seuil = max(float(otsu), float(valeurs.mean() + 2 * valeurs.std()))
    zones = ((img > seuil) & roi).astype(np.uint8)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(zones, cv2.MORPH_OPEN, noyau) > 0, seuil


def segmenter(img):
    """Pipeline de segmentation complet."""
    tete, seuil_otsu = segmenter_tete(img)
    cerveau = retirer_crane(tete)
    if cerveau.mean() < 0.02:                     # segmentation ratée : on prend le centre
        cerveau = np.zeros_like(cerveau)
        h, w = img.shape
        cerveau[h // 10:9 * h // 10, w // 10:9 * w // 10] = True
    zones, seuil_zones = zones_hyperintenses(img, cerveau)
    return {"tete": tete, "cerveau": cerveau, "zones": zones,
            "seuil_otsu": seuil_otsu, "seuil_zones": seuil_zones}


def descripteurs_intensite(valeurs):
    """Statistiques sur les niveaux de gris du cerveau."""
    v = valeurs.astype(np.float64)
    f = {"int_moyenne": v.mean(), "int_ecart_type": v.std(), "int_mediane": np.median(v)}
    for p in (10, 25, 75, 90):
        f[f"int_p{p}"] = np.percentile(v, p)
    f["int_iqr"] = f["int_p75"] - f["int_p25"]
    f["int_asymetrie"] = float(stats.skew(v)) if v.std() > 0 else 0.0       # skewness
    f["int_aplatissement"] = float(stats.kurtosis(v)) if v.std() > 0 else 0.0  # kurtosis
    hist, _ = np.histogram(v, bins=64, range=(0, 256))
    p = hist[hist > 0] / hist.sum()
    f["int_entropie"] = float(-(p * np.log2(p)).sum())                    # désordre des intensités
    return f


def descripteurs_histogramme(valeurs):
    """Proportion de pixels dans chacune des BINS_HIST tranches de niveaux de gris."""
    hist, _ = np.histogram(valeurs, bins=BINS_HIST, range=(0, 256))
    hist = hist / max(hist.sum(), 1)
    return {f"hist_{i:02d}": h for i, h in enumerate(hist)}


def descripteurs_glcm(img, roi):
    """Matrice de co-occurrence (GLCM) restreinte au cerveau.
    Astuce : les pixels hors ROI reçoivent le niveau 0, puis on supprime
    la ligne et la colonne 0 de la matrice avant de calculer les propriétés."""
    ys, xs = np.where(roi)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    masque = roi[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    q = (crop.astype(np.uint16) * NIVEAUX_GLCM // 256 + 1).astype(np.uint8)   # niveaux 1..32
    q[~masque] = 0
    angles = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)                         # 4 directions
    glcm = graycomatrix(q, DISTANCES_GLCM, angles, levels=NIVEAUX_GLCM + 1, symmetric=True)
    glcm = glcm[1:, 1:].astype(np.float64)
    somme = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = glcm / np.where(somme == 0, 1, somme)
    f = {}
    for prop in PROPRIETES_GLCM:
        valeurs = graycoprops(glcm, prop)                 # (nb distances, nb angles)
        for i, d in enumerate(DISTANCES_GLCM):
            f[f"glcm_{prop}_d{d}"] = float(np.nan_to_num(valeurs[i].mean()))  # moyenne des angles
    return f


def descripteurs_lbp(img, roi):
    """LBP uniforme : chaque pixel est codé selon que ses 8 voisins sont plus clairs
    ou plus sombres que lui. L'histogramme des codes décrit la micro-texture."""
    lbp = local_binary_pattern(img, LBP_POINTS, LBP_RAYON, method="uniform")
    n = LBP_POINTS + 2
    hist, _ = np.histogram(lbp[roi], bins=n, range=(0, n))
    hist = hist / max(hist.sum(), 1)
    return {f"lbp_{i:02d}": h for i, h in enumerate(hist)}


def descripteurs_forme(seg):
    return {"forme_part_cerveau": seg["cerveau"].mean(),
            "forme_part_zones_claires": seg["zones"].sum() / max(seg["cerveau"].sum(), 1),
            "forme_nb_zones_claires": cv2.connectedComponents(seg["zones"].astype(np.uint8))[0] - 1,
            "seuil_otsu": seg["seuil_otsu"],
            "seuil_zones": seg["seuil_zones"]}


def extraire(img):
    """Toutes les caractéristiques d'une image prétraitée."""
    seg = segmenter(img)
    valeurs = img[seg["cerveau"]]
    f = {}
    f.update(descripteurs_intensite(valeurs))
    f.update(descripteurs_histogramme(valeurs))
    f.update(descripteurs_glcm(img, seg["cerveau"]))
    f.update(descripteurs_lbp(img, seg["cerveau"]))
    f.update(descripteurs_forme(seg))
    return f

def lister_images(dossier):
    items = []
    for classe in CLASSES:
        for f in sorted((Path(dossier) / classe).glob("*")):
            if f.suffix.lower() in EXTENSIONS:
                items.append((f, classe))
    return items


def traiter_une_image(chemin, classe):
    img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ignorée] {chemin}")
        return None
    f = extraire(img)
    f["classe"] = classe
    f["label"] = 0 if classe == CLASSE_SAINE else 1
    f["chemin"] = str(chemin)
    return f


def extraire_dataset(dossier_data, sortie="outputs"):
    """Extrait les caractéristiques de Training et Testing (en parallèle sur tous
    les cœurs du processeur) et les enregistre en CSV."""
    os.makedirs(sortie, exist_ok=True)
    for split, nom in (("Training", "train"), ("Testing", "test")):
        items = lister_images(Path(dossier_data) / split)
        print(f"{split} : extraction de {len(items)} images ...")
        lignes = Parallel(n_jobs=-1)(delayed(traiter_une_image)(c, k) for c, k in items)
        df = pd.DataFrame([l for l in lignes if l is not None])
        chemin = os.path.join(sortie, f"features_{nom}.csv")
        df.to_csv(chemin, index=False)
        print(f"  -> {chemin} : {df.shape[0]} images x {df.shape[1] - 3} caractéristiques")
        print(df["classe"].value_counts().to_string())


def visualiser_segmentation(dossier_data, sortie="outputs"):
    """Une image par classe : image / masque Otsu de la tête / cerveau sans crâne /
    contour du cerveau + zones hyper-intenses."""
    os.makedirs(sortie, exist_ok=True)
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(16, 4 * len(CLASSES)))
    for ligne, classe in zip(axes, CLASSES):
        chemin = lister_images(Path(dossier_data) / "Training")
        chemin = [c for c, k in chemin if k == classe][0]
        img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
        seg = segmenter(img)
        superpose = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        contours, _ = cv2.findContours(seg["cerveau"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(superpose, contours, -1, (0, 120, 255), 2)
        z = seg["zones"]
        superpose[z] = (0.4 * superpose[z] + 0.6 * np.array([255, 80, 0])).astype(np.uint8)
        ligne[0].imshow(img, cmap="gray"); ligne[0].set_title(f"{classe} — après phase 1")
        ligne[1].imshow(seg["tete"], cmap="gray")
        ligne[1].set_title(f"Otsu : tête (seuil = {seg['seuil_otsu']:.0f})")
        ligne[2].imshow(seg["cerveau"], cmap="gray"); ligne[2].set_title("Cerveau (crâne retiré)")
        ligne[3].imshow(superpose); ligne[3].set_title("ROI (bleu) + zones hyper-intenses (orange)")
        for a in ligne:
            a.axis("off")
    fig.tight_layout(pad=1.5)
    chemin = os.path.join(sortie, "phase2_segmentation.png")
    fig.savefig(chemin, dpi=100)
    print(f"Figure enregistrée : {chemin}")


def visualiser_features(sortie="outputs"):
    """Boîtes à moustaches de quelques caractéristiques par classe : montre
    lesquelles séparent bien les tumeurs des cerveaux sains (à lancer après --extraire)."""
    df = pd.read_csv(os.path.join(sortie, "features_train.csv"))
    choix = ["int_moyenne", "int_ecart_type", "int_entropie", "glcm_contrast_d1",
             "glcm_homogeneity_d1", "forme_part_zones_claires"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for a, col in zip(axes.ravel(), choix):
        donnees = [df.loc[df["classe"] == c, col] for c in CLASSES]
        a.boxplot(donnees, showfliers=False)
        a.set_xticks(range(1, len(CLASSES) + 1), CLASSES)
        a.set_title(col)
    fig.tight_layout(pad=1.5)
    chemin = os.path.join(sortie, "phase2_features_par_classe.png")
    fig.savefig(chemin, dpi=100)
    print(f"Figure enregistrée : {chemin}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 2 : segmentation Otsu + caractéristiques")
    ap.add_argument("--data", default="data/preprocessed", help="sortie de la phase 1")
    ap.add_argument("--visualiser", action="store_true", help="figure de la segmentation")
    ap.add_argument("--extraire", action="store_true", help="calculer et enregistrer les CSV")
    args = ap.parse_args()

    if args.visualiser:
        visualiser_segmentation(args.data)
    if args.extraire:
        extraire_dataset(args.data)
        visualiser_features()
    if not args.visualiser and not args.extraire:
        print("Ajoute --visualiser et/ou --extraire")