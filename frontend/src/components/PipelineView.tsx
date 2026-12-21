import type { Prediction } from "../types";

const ETAPES: { cle: keyof Prediction["images"]; titre: string; legende: string }[] = [
  { cle: "originale", titre: "Originale", legende: "L'image telle qu'envoyée" },
  { cle: "pretraitee", titre: "Prétraitée", legende: "Recadrage, filtre médian, CLAHE" },
  { cle: "segmentation", titre: "Segmentée", legende: "Cerveau en bleu, zones claires en orange" },
];

export default function PipelineView({ images }: { images: Prediction["images"] }) {
  return (
    <section className="mt-24">
      <h2 className="font-serif text-4xl">
        Le chemin <em className="text-muted">de l'image</em>
      </h2>
      <div className="mt-10 grid gap-8 md:grid-cols-3">
        {ETAPES.map((e, i) => (
          <figure key={e.cle}>
            <img src={images[e.cle]} alt={e.titre} className="aspect-square w-full bg-ink object-contain" />
            <figcaption className="mt-4 flex gap-4 border-t border-line pt-3">
              <span className="font-mono text-xs text-muted">0{i + 1}</span>
              <span>
                <span className="block text-sm">{e.titre}</span>
                <span className="block text-xs text-muted">{e.legende}</span>
              </span>
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}
