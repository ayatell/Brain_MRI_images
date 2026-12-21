"""
API FastAPI — expose la chaîne de traitement (phases 1, 2 et 4) au frontend React.

Lancement (depuis le dossier du projet, venv activé) :
    uvicorn api:app --reload --port 8000

Documentation interactive : http://localhost:8000/docs

Routes :
    GET  /api/health    état de l'API et modèles disponibles
    GET  /api/models    liste des modèles entraînés (models/*.joblib)
    GET  /api/metrics   résultats de la phase 3 (outputs/phase3_*.csv)
    POST /api/predict   diagnostic d'une IRM envoyée par le frontend
    GET  /api/figures/<nom>.png   figures générées dans outputs/
"""
import base64
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from inference import (NOMS_CLASSES, SEUIL_DECISION, charger_modele, diagnostiquer,
                       image_superposee)

RACINE = Path(__file__).resolve().parent
DOSSIER_MODELES = RACINE / "models"
DOSSIER_OUTPUTS = RACINE / "outputs"
EXTENSIONS = {".jpg", ".jpeg", ".png"}
TAILLE_MAX = 10 * 1024 * 1024          # 10 Mo par image

app = FastAPI(title="Brain MRI — aide au diagnostic", version="1.0")

# Autorise le serveur de développement Vite (React) à appeler l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DOSSIER_OUTPUTS.mkdir(exist_ok=True)
app.mount("/api/figures", StaticFiles(directory=DOSSIER_OUTPUTS), name="figures")


# ------------------------------------------------------------------ utilitaires
def lister_modeles() -> list[str]:
    if not DOSSIER_MODELES.exists():
        return []
    return sorted(p.stem for p in DOSSIER_MODELES.glob("*.joblib"))


@lru_cache(maxsize=None)
def modele_en_cache(nom: str):
    """Charge un modèle une seule fois, puis le garde en mémoire."""
    return charger_modele(DOSSIER_MODELES / f"{nom}.joblib")


def en_base64(img: np.ndarray) -> str:
    """Image numpy (gris ou RGB) -> chaîne PNG base64 utilisable dans <img src=...>."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(500, "Encodage de l'image impossible")
    return "data:image/png;base64," + base64.b64encode(buffer).decode("ascii")


def lire_csv(nom: str) -> list[dict]:
    chemin = DOSSIER_OUTPUTS / nom
    if not chemin.exists():
        return []
    return pd.read_csv(chemin).to_dict(orient="records")


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    modeles = lister_modeles()
    return {"status": "ok", "modeles_disponibles": modeles, "pret": len(modeles) > 0}


@app.get("/api/models")
def models():
    return {"modeles": lister_modeles(), "defaut": "svm" if "svm" in lister_modeles() else None}


@app.get("/api/metrics")
def metrics():
    par_type = {}
    for fichier in sorted(DOSSIER_OUTPUTS.glob("phase3_par_type_*.csv")):
        nom = fichier.stem.replace("phase3_par_type_", "")
        par_type[nom] = lire_csv(fichier.name)
    figures = sorted(p.name for p in DOSSIER_OUTPUTS.glob("*.png"))
    return {"resultats": lire_csv("phase3_resultats.csv"), "par_type": par_type,
            "figures": figures}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), modele: str = Form("svm")):
    modeles = lister_modeles()
    if not modeles:
        raise HTTPException(503, "Aucun modèle entraîné : lance d'abord entrainement.py "
                                 "pour créer models/*.joblib")
    if modele not in modeles:
        raise HTTPException(400, f"Modèle inconnu « {modele} ». Disponibles : {modeles}")

    extension = Path(image.filename or "").suffix.lower()
    if extension not in EXTENSIONS:
        raise HTTPException(400, "Format accepté : JPG ou PNG")
    contenu = await image.read()
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, "Image trop lourde (10 Mo maximum)")

    # Les fonctions des phases 1 et 2 lisent un chemin : on écrit un fichier temporaire
    fd, chemin_tmp = tempfile.mkstemp(suffix=extension)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contenu)
        clf, noms_features = modele_en_cache(modele)
        try:
            res = diagnostiquer(chemin_tmp, clf, noms_features)
        except ValueError as e:                       # image illisible
            raise HTTPException(400, str(e))
    finally:
        os.remove(chemin_tmp)

    seg = res["seg"]
    return {
        "fichier": image.filename,
        "modele": modele,
        "verdict": NOMS_CLASSES[res["verdict"]],
        "proba_tumeur": round(res["proba"], 4),
        "seuil": SEUIL_DECISION,
        "images": {
            "originale": en_base64(res["brute"]),
            "pretraitee": en_base64(res["finale"]),
            "segmentation": en_base64(image_superposee(res)),
        },
        "segmentation": {
            "seuil_otsu": round(float(seg["seuil_otsu"]), 2),
            "part_zones_claires": round(float(seg["zones"].sum() / max(seg["cerveau"].sum(), 1)), 4),
        },
        "avertissement": "Outil pédagogique : ne remplace pas l'avis d'un radiologue.",
    }
