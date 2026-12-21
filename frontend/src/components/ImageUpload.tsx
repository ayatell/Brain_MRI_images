import { useEffect, useRef, useState } from "react";

interface Props {
  fichier: File | null;
  onChange: (f: File | null) => void;
}

const TYPES = ["image/jpeg", "image/png"];

export default function ImageUpload({ fichier, onChange }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [survol, setSurvol] = useState(false);
  const [apercu, setApercu] = useState<string | null>(null);

  useEffect(() => {
    if (!fichier) return setApercu(null);
    const url = URL.createObjectURL(fichier);
    setApercu(url);
    return () => URL.revokeObjectURL(url);
  }, [fichier]);

  function choisir(f: File | undefined) {
    if (f && TYPES.includes(f.type)) onChange(f);
  }

  return (
    <div
      onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setSurvol(true); }}
      onDragLeave={() => setSurvol(false)}
      onDrop={(e) => { e.preventDefault(); setSurvol(false); choisir(e.dataTransfer.files[0]); }}
      className={`group relative flex aspect-square cursor-pointer items-center justify-center overflow-hidden border transition-colors ${
        apercu ? "border-ink bg-ink" : survol ? "border-ink bg-white" : "border-dashed border-muted/40 hover:border-ink"
      }`}
    >
      <input
        ref={input}
        type="file"
        accept=".jpg,.jpeg,.png"
        hidden
        onChange={(e) => choisir(e.target.files?.[0])}
      />
      {apercu ? (
        <>
          <img src={apercu} alt="IRM sélectionnée" className="h-full w-full object-contain" />
          <span className="absolute bottom-0 left-0 right-0 bg-ink/70 px-3 py-2 font-mono text-[11px] text-paper opacity-0 transition-opacity group-hover:opacity-100">
            {fichier?.name} — cliquer pour changer
          </span>
        </>
      ) : (
        <div className="text-center">
          <p className="font-serif text-3xl italic">Déposez une IRM</p>
          <p className="mt-2 text-xs text-muted">ou cliquez pour parcourir · JPG, PNG</p>
        </div>
      )}
    </div>
  );
}
