// Types des réponses de l'API FastAPI (api.py)

export type Verdict = "Sain" | "Tumeur";

export interface Prediction {
  fichier: string;
  modele: string;
  verdict: Verdict;
  proba_tumeur: number;
  seuil: number;
  images: {
    originale: string;    // data:image/png;base64,...
    pretraitee: string;
    segmentation: string;
  };
  segmentation: {
    seuil_otsu: number;
    part_zones_claires: number;
  };
  avertissement: string;
}

export interface ModelsResponse {
  modeles: string[];
  defaut: string | null;
}

export interface Health {
  status: string;
  modeles_disponibles: string[];
  pret: boolean;
}

export interface ResultatModele {
  modele: string;
  accuracy: number;
  precision: number;
  sensibilite: number;
  specificite: number;
  f1: number;
  auc: number;
  params: string;
}

export interface ResultatParType {
  classe: string;
  nb_images: number;
  taux_correct: number;
}

export interface Metrics {
  resultats: ResultatModele[];
  par_type: Record<string, ResultatParType[]>;
  figures: string[];
}
