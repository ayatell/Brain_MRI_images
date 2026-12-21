import { useEffect, useState } from "react";
import { getMetrics, urlFigure } from "../api/client";
import type { Metrics } from "../types";

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

const LEGENDES: Record<string, string> = {
  "phase1_pretraitement.png": "Étapes du prétraitement",
  "phase1_comparaison_egalisation.png": "Égalisation globale contre CLAHE",
  "phase2_segmentation.png": "Segmentation d'Otsu",
  "phase2_features_par_classe.png": "Caractéristiques par classe",
  "phase3_evaluation_svm.png": "Évaluation — SVM",
  "phase3_evaluation_arbre.png": "Évaluation — arbre de décision",
  "phase3_importance_features.png": "Importance des caractéristiques",
  "phase3_arbre.png": "L'arbre de décision",
  "phase4_galerie.png": "Exemples de prédictions",
};

const COLONNES: { cle: "accuracy" | "precision" | "sensibilite" | "specificite" | "f1"; titre: string }[] = [
  { cle: "accuracy", titre: "Exactitude" },
  { cle: "precision", titre: "Précision" },
  { cle: "sensibilite", titre: "Sensibilité" },
  { cle: "specificite", titre: "Spécificité" },
  { cle: "f1", titre: "F1" },
];

export default function Results() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [erreur, setErreur] = useState<string | null>(null);

  useEffect(() => {
    getMetrics().then(setMetrics).catch((e) => setErreur(e.message));
  }, []);

  if (erreur) return <p className="border-l-2 border-rust pl-4 text-sm text-rust">{erreur}</p>;
  if (!metrics) return <p className="font-serif text-3xl italic text-muted">Chargement…</p>;

  const ordre = Object.keys(LEGENDES);
  const rang = (f: string) => (ordre.indexOf(f) === -1 ? 99 : ordre.indexOf(f));
  const figures = [...metrics.figures].sort((a, b) => rang(a) - rang(b));
  const meilleur = [...metrics.resultats].sort((a, b) => b.accuracy - a.accuracy)[0];
  const types = Object.keys(metrics.par_type).sort((a, b) => (a === "svm" ? -1 : b === "svm" ? 1 : 0));
  const classes = types.length ? metrics.par_type[types[0]].map((r) => r.classe) : [];

  return (
    <>
      {/* Le chiffre clé, en grand */}
      {meilleur && (
        <section className="grid items-end gap-10 md:grid-cols-[auto_1fr]">
          <p className="font-serif text-[9rem] leading-[0.8] md:text-[12rem]">
            {(meilleur.accuracy * 100).toFixed(1)}
            <span className="text-5xl text-muted md:text-6xl">%</span>
          </p>
          <p className="max-w-xs pb-3 text-sm leading-relaxed text-muted">
            d'images correctement classées par le <span className="text-ink">{meilleur.modele.toUpperCase()}</span> sur
            le jeu de test, avec une AUC de <span className="font-mono text-ink">{meilleur.auc.toFixed(3)}</span>.
          </p>
        </section>
      )}

      <section className="mt-24">
        <h2 className="font-serif text-4xl">Les deux <em className="text-muted">modèles</em></h2>
        <div className="mt-8 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-ink text-left text-xs uppercase tracking-[0.15em] text-muted">
                <th className="py-3 pr-6 font-normal">Modèle</th>
                {COLONNES.map((c) => <th key={c.cle} className="py-3 pr-6 text-right font-normal">{c.titre}</th>)}
                <th className="py-3 text-right font-normal">AUC</th>
              </tr>
            </thead>
            <tbody>
              {metrics.resultats.map((r) => (
                <tr key={r.modele} className="border-b border-line">
                  <td className="py-4 pr-6 font-serif text-xl">{r.modele === "arbre" ? "Arbre" : r.modele.toUpperCase()}</td>
                  {COLONNES.map((c) => (
                    <td key={c.cle} className="py-4 pr-6 text-right font-mono">{pct(r[c.cle])}</td>
                  ))}
                  <td className="py-4 text-right font-mono">{r.auc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {classes.length > 0 && (
        <section className="mt-24">
          <h2 className="font-serif text-4xl">Par type <em className="text-muted">de tumeur</em></h2>
          <div className="mt-8 space-y-6">
            {classes.map((c, i) => (
              <div key={c} className="grid grid-cols-[7rem_1fr] items-center gap-6">
                <span className="text-sm">{c}</span>
                <div className="space-y-2">
                  {types.map((t) => {
                    const v = metrics.par_type[t][i].taux_correct;
                    return (
                      <div key={t} className="flex items-center gap-4">
                        <div className="h-px flex-1 bg-line">
                          <div className={`h-px ${t === "svm" ? "bg-ink" : "bg-muted"}`} style={{ width: `${v * 100}%` }} />
                        </div>
                        <span className="w-28 text-right font-mono text-xs text-muted">
                          {t === "arbre" ? "arbre" : t} {pct(v)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {figures.length > 0 && (
        <section className="mt-24">
          <h2 className="font-serif text-4xl">Les <em className="text-muted">figures</em></h2>
          <div className="mt-10 grid gap-x-10 gap-y-14 md:grid-cols-2">
            {figures.map((f, i) => (
              <figure key={f}>
                <div className="flex aspect-[4/3] items-center justify-center bg-white p-4">
                  <img src={urlFigure(f)} alt={LEGENDES[f] ?? f} loading="lazy" className="max-h-full max-w-full object-contain" />
                </div>
                <figcaption className="mt-3 flex gap-4 border-t border-line pt-3 text-sm">
                  <span className="font-mono text-xs text-muted">{String(i + 1).padStart(2, "0")}</span>
                  {LEGENDES[f] ?? f}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
