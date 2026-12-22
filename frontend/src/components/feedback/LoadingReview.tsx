import { useEffect, useState } from "react";
import { LOADING_PHRASES } from "../../utils";

export function LoadingReview() {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setIndex((prev) => (prev + 1) % LOADING_PHRASES.length);
    }, 2200);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div
      className="bg-light-surface-container-lowest border border-light-outline-variant rounded p-gutter-xl flex flex-col items-center justify-center gap-gutter-lg min-h-[320px]"
      role="status"
      aria-live="polite"
    >
      <div className="spinner" />
      <p className="font-headline text-headline-lg text-light-on-surface text-center loading-phrase">
        {LOADING_PHRASES[index]}
      </p>
      <p className="font-body text-body-sm text-light-on-surface-variant text-center">
        Esto puede tardar unos minutos según el video y el equipo.
      </p>
    </div>
  );
}
