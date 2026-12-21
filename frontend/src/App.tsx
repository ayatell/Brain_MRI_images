import { useEffect, useState } from "react";
import { getHealth } from "./api/client";
import Diagnose from "./pages/Diagnose";
import Results from "./pages/Results";

type Page = "diagnostic" | "resultats";
type EtatApi = "verif" | "ok" | "sans-modele" | "hors-ligne";

const ETATS: Record<EtatApi, { couleur: string; texte: string }> = {
  verif: { couleur: "bg-muted", texte: "connexion…" },
  ok: { couleur: "bg-emerald-300", texte: "API en ligne" },
  "sans-modele": { couleur: "bg-amber-500", texte: "aucun modèle" },
  "hors-ligne": { couleur: "bg-rust", texte: "API hors ligne" },
};

export default function App() {
  const [page, setPage] = useState<Page>("diagnostic");
  const [etat, setEtat] = useState<EtatApi>("verif");

  useEffect(() => {
    getHealth()
      .then((h) => setEtat(h.pret ? "ok" : "sans-modele"))
      .catch(() => setEtat("hors-ligne"));
  }, []);

  const lien = (p: Page) =>
    `pb-1 transition-colors ${
      page === p ? "text-ink border-b border-ink" : "text-muted hover:text-ink border-b border-transparent"
    }`;

  return (
    <>
      {/* Bandeau de couleur pleine largeur */}
      <header className="bg-band text-paper">
        <div className="mx-auto flex max-w-5xl items-start justify-between gap-6 px-6 pb-12 pt-12 md:px-10 md:pb-14 md:pt-16">
          <div>
            <p className="text-xs uppercase tracking-[0.25em] text-paper/60">Vision par ordinateur</p>
            <h1 className="mt-3 font-serif text-6xl leading-none md:text-7xl">
              Brain <em className="text-paper/60">MRI</em>
            </h1>
            <p className="mt-4 max-w-md text-sm leading-relaxed text-paper/75">
              Détection de tumeurs cérébrales par CLAHE, segmentation d'Otsu et apprentissage automatique.
            </p>
          </div>
          <span className="mt-1 flex items-center gap-2 whitespace-nowrap text-xs text-paper/75">
            <span className={`h-1.5 w-1.5 rounded-full ${ETATS[etat].couleur}`} />
            {ETATS[etat].texte}
          </span>
        </div>
      </header>

      <div className="mx-auto max-w-5xl px-6 pb-12 md:px-10 md:pb-16">
        <nav className="mt-10 flex gap-8 border-b border-line text-sm">
          <button className={lien("diagnostic")} onClick={() => setPage("diagnostic")}>Diagnostic</button>
          <button className={lien("resultats")} onClick={() => setPage("resultats")}>Résultats</button>
        </nav>

        <main className="mt-12">{page === "diagnostic" ? <Diagnose /> : <Results />}</main>

        <footer className="mt-24 border-t border-line pt-6 text-xs text-muted">
          Outil pédagogique — ne remplace pas l'avis d'un radiologue.
        </footer>
      </div>
    </>
  );
}
