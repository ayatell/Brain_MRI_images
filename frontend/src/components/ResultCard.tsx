import type { Prediction } from "../types";

export default function ResultCard({ resultat }: { resultat: Prediction }) {
  const tumeur = resultat.verdict === "Tumeur";
  const pourcent = Math.round(resultat.proba_tumeur * 100);
  const accent = tumeur ? "text-rust" : "text-sage";
  const fond = tumeur ? "bg-rust" : "bg-sage";

  return (
    <div className="flex h-full flex-col">
      <p className="text-xs uppercase tracking-[0.25em] text-muted">
        Verdict · {resultat.modele.toUpperCase()}
      </p>

      <p className={`mt-4 font-serif text-8xl leading-none md:text-9xl ${accent}`}>
        {resultat.verdict}
        <span className="text-ink">.</span>
      </p>

      {/* Probabilité : une ligne fine, un point, le seuil en tirets */}
      <div className="mt-12">
        <div className="flex items-baseline justify-between">
          <span className="text-xs uppercase tracking-[0.2em] text-muted">P(tumeur)</span>
          <span className="font-mono text-2xl">{pourcent}%</span>
        </div>
        <div className="relative mt-4 h-px bg-line">
          <div className={`absolute left-0 top-0 h-px ${fond}`} style={{ width: `${pourcent}%` }} />
          <div
            className={`absolute -top-[5px] h-[11px] w-[11px] -translate-x-1/2 rounded-full ${fond}`}
            style={{ left: `${pourcent}%` }}
          />
          <div
            className="absolute -top-3 h-6 border-l border-dashed border-muted"
            style={{ left: `${resultat.seuil * 100}%` }}
          />
        </div>
        <div className="mt-3 flex justify-between font-mono text-[11px] text-muted">
          <span>sain</span>
          <span>seuil {resultat.seuil * 100}%</span>
          <span>tumeur</span>
        </div>
      </div>

      <dl className="mt-12 grid grid-cols-2 border-t border-line pt-6 text-sm">
        <div>
          <dt className="text-xs text-muted">Seuil d'Otsu</dt>
          <dd className="mt-1 font-mono">{resultat.segmentation.seuil_otsu}</dd>
        </div>
        <div>
          <dt className="text-xs text-muted">Zones hyper-intenses</dt>
          <dd className="mt-1 font-mono">{(resultat.segmentation.part_zones_claires * 100).toFixed(1)}%</dd>
        </div>
      </dl>
    </div>
  );
}
