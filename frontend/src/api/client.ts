import type { Health, Metrics, ModelsResponse, Prediction } from "../types";

const BASE = "/api"; // redirigé vers http://localhost:8000 par vite.config.ts

async function lireReponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Erreur ${res.status}`;
    try {
      const corps = await res.json();
      if (corps?.detail) message = typeof corps.detail === "string" ? corps.detail : message;
    } catch {
      /* réponse non JSON */
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<Health> {
  return lireReponse(await fetch(`${BASE}/health`));
}

export async function getModels(): Promise<ModelsResponse> {
  return lireReponse(await fetch(`${BASE}/models`));
}

export async function getMetrics(): Promise<Metrics> {
  return lireReponse(await fetch(`${BASE}/metrics`));
}

export async function predict(image: File, modele: string): Promise<Prediction> {
  const form = new FormData();
  form.append("image", image);
  form.append("modele", modele);
  return lireReponse(await fetch(`${BASE}/predict`, { method: "POST", body: form }));
}

export function urlFigure(nom: string): string {
  return `${BASE}/figures/${encodeURIComponent(nom)}`;
}
