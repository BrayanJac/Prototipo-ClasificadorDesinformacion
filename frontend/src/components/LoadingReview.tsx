import { useEffect, useState } from "react";
import { LOADING_PHRASES } from "../utils";

export function LoadingReview() {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setIndex((prev) => (prev + 1) % LOADING_PHRASES.length);
    }, 2200);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div className="loading-center" role="status" aria-live="polite">
      <div className="spinner" />
      <p className="loading-phrase">{LOADING_PHRASES[index]}</p>
      <p className="muted small">
        Esto puede tardar unos minutos según el video y el equipo.
      </p>
    </div>
  );
}
