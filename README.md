# Brain MRI : détection de tumeurs cérébrales

Classification d'IRM cérébrales en deux classes, **sain** ou **tumeur**, avec des méthodes classiques de traitement d'images (CLAHE, Otsu, GLCM, LBP) et d'apprentissage automatique (SVM, arbre de décision). Une application web permet de tester les modèles sur une image.

> Projet pédagogique : cet outil ne remplace pas l'avis d'un radiologue.

![Segmentation : tête, cerveau et zones hyper-intenses](outputs/phase2_segmentation.png)

## Résultats

Jeu de test : 1 600 images, dont 1 200 tumorales.

| Modèle | Exactitude | Précision | Sensibilité | Spécificité | F1 | AUC |
|---|---|---|---|---|---|---|
| **SVM** | **97,94 %** | **99,91 %** | **97,33 %** | **99,75 %** | **98,61 %** | **0,994** |
| Arbre de décision | 95,19 % | 98,28 % | 95,25 % | 95,00 % | 96,74 % | 0,951 |

Le SVM manque 32 tumeurs sur 1 200, dont 25 gliomes.

## Fonctionnement

| Phase | Fichier | Rôle |
|---|---|---|
| 1 | `preprocessing.py` | Recadrage, image en 256 × 256, filtre médian, CLAHE |
| 2 | `extraction_features.py` | Segmentation d'Otsu, retrait du crâne, 54 caractéristiques |
| 3 | `entrainement.py` | Entraînement et évaluation du SVM et de l'arbre de décision |
| 4 | `inference.py` | Diagnostic d'une nouvelle IRM |
| Web | `api.py`, `frontend/` | API FastAPI et interface React, TypeScript, Tailwind CSS |

## Installation

Prérequis : Python 3.11 ou plus, Node.js 20 ou plus.

```powershell
git clone https://github.com/ayatell/Brain_MRI_images.git
cd Brain_MRI_images

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

## Données et entraînement

Les images et les modèles ne sont pas dans le dépôt. Il faut les générer une fois.

1. Télécharger le [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) et placer ses dossiers `Training/` et `Testing/` dans `data/`.
2. Lancer les trois premières phases :

```powershell
python preprocessing.py --data data --sauver data/preprocessed
python extraction_features.py --extraire
python entrainement.py
```

Les modèles sont enregistrés dans `models/svm.joblib` et `models/arbre.joblib`.

> Un modèle doit être chargé avec la version de scikit-learn qui l'a créé. En cas d'erreur au chargement, relancer `python entrainement.py`.

## Utilisation

### Application web

Dans deux terminaux, depuis la racine du projet :

```powershell
# Terminal 1 : API, http://localhost:8000/docs
.venv\Scripts\Activate.ps1
uvicorn api:app --reload --port 8000
```

```powershell
# Terminal 2 : interface, http://localhost:5173
cd frontend
npm run dev
```

### Ligne de commande

```powershell
# Diagnostic d'une image ou d'un dossier
python inference.py --image IRM.jpg --modele models/svm.joblib

# Verdict de tous les modèles sur une image
python inference.py --comparer IRM.jpg
```

## API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/api/predict` | Diagnostic d'une image (`image`, `modele`) |
| `GET` | `/api/models` | Modèles disponibles |
| `GET` | `/api/metrics` | Résultats de l'évaluation |
| `GET` | `/api/health` | État de l'API |

## Structure

```
├── preprocessing.py
├── extraction_features.py
├── entrainement.py
├── inference.py
├── api.py
├── requirements.txt
├── outputs/        figures et résultats
├── frontend/       interface React
├── data/           images (non versionné)
└── models/         modèles entraînés (non versionné)
```

## Auteurs

Aya Abdeddaim et Mohamed Ali Tarrouzi, classe 5IA2, EMSI, 2026–2027.
Encadrement : Dr. Houda Orchi.
