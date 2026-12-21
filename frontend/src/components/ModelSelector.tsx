interface Props {
  modeles: string[];
  valeur: string;
  onChange: (m: string) => void;
}

const LIBELLES: Record<string, string> = {
  svm: "SVM",
  arbre: "Arbre de décision",
};

export default function ModelSelector({ modeles, valeur, onChange }: Props) {
  if (modeles.length === 0) {
    return (
      <p className="text-sm text-muted">
        Aucun modèle dans <code className="font-mono text-xs text-ink">models/</code> — lancez{" "}
        <code className="font-mono text-xs text-ink">entrainement.py</code>.
      </p>
    );
  }
  return (
    <div className="flex gap-6 text-sm">
      {modeles.map((m) => (
        <button
          key={m}
          type="button"
          onClick={() => onChange(m)}
          className="flex items-center gap-2 transition-colors"
        >
          <span
            className={`h-2.5 w-2.5 rounded-full border ${
              m === valeur ? "border-ink bg-ink" : "border-muted"
            }`}
          />
          <span className={m === valeur ? "text-ink" : "text-muted hover:text-ink"}>
            {LIBELLES[m] ?? m}
          </span>
        </button>
      ))}
    </div>
  );
}
