import { useEffect, useState } from "react";
import { getModels, predict } from "../api/client";
import ImageUpload from "../components/ImageUpload";
import ModelSelector from "../components/ModelSelector";
import PipelineView from "../components/PipelineView";
import ResultCard from "../components/ResultCard";
import type { Prediction } from "../types";

export default function Diagnose() {
  const [modeles, setModeles] = useState<string[]>([]);
  const [modele, setModele] = useState("svm");
  const [fichier, setFichier] = useState<File | null>(null);
  const [resultat, setResultat] = useState<Prediction | null>(null);
  const [chargement, setChargement] = useState(false);
  const [erreur, setErreur] = useState<string | null>(null);

  useEffect(() => {
    getModels()
      .then((r) => {
        setModeles(r.modeles);
        if (r.defaut) setModele(r.defaut);
        else if (r.modeles.length) setModele(r.modeles[0]);
      })
      .catch(() => setErreur("API injoignable — lancez « uvicorn api:app --reload --port 8000 »."));
  }, []);

  async function analyser() {
    if (!fichier) return;
    setChargement(true);
    setErreur(null);
    setResultat(null);
    try {
      setResultat(await predict(fichier, modele));
    } catch (e) {
      setErreur(e instanceof Error ? e.message : "Erreur inconnue");
    } finally {
      setChargement(false);
    }
  }

  return (
    <>
      <div className="grid gap-16 md:grid-cols-2">
        {/* Colonne gauche : l'image et les réglages */}
        <div>
          <ImageUpload fichier={fichier} onChange={(f) => { setFichier(f); setResultat(null); }} />

          <div className="mt-8 flex flex-wrap items-center justify-between gap-6">
            <ModelSelector modeles={modeles} valeur={modele} onChange={setModele} />
            <button
              onClick={analyser}
              disabled={!fichier || chargement || modeles.length === 0}
              className="rounded-full bg-ink px-6 py-2.5 text-sm text-paper transition hover:bg-ink/80 disabled:cursor-not-allowed disabled:opacity-25"
            >
              {chargement ? "Analyse…" : "Analyser →"}
            </button>
          </div>

          {erreur && <p className="mt-6 border-l-2 border-rust pl-4 text-sm text-rust">{erreur}</p>}
        </div>

        {/* Colonne droite : le verdict */}
        <div className="md:border-l md:border-line md:pl-16">
          {resultat ? (
            <ResultCard resultat={resultat} />
          ) : (
            <div className="flex h-full flex-col justify-center">
              <p className="font-serif text-4xl italic leading-tight text-muted">
                {chargement ? "Lecture de l'image…" : <>Choisissez une image,<br />le verdict s'affichera ici.</>}
              </p>
            </div>
          )}
        </div>
      </div>

      {resultat && <PipelineView images={resultat.images} />}
    </>
  );
}
