"""Verificación de afirmaciones contra evidencia recuperada (NLI local).

Usa un modelo NLI multilingüe local (transformers) para clasificar la relación
entre evidencia y afirmación: entailment/contradiction/neutral.
No requiere API key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agents.text.evidence_retriever import EvidencePassage

_LABEL_MAP = {
    "entailment": "supported",
    "contradiction": "refuted",
    "neutral": "not_enough_evidence",
    "entail": "supported",
    "contradict": "refuted",
    "not_entailment": "not_enough_evidence",
}


@dataclass(slots=True)
class ClaimVerification:
    claim: str
    verdict: str  # supported | refuted | not_enough_evidence
    confidence: float
    evidence: list[EvidencePassage] = field(default_factory=list)
    rationale: str = ""
    model: str | None = None


def _normalize_label(label: str) -> str:
    return _LABEL_MAP.get(label.strip().lower().replace("-", "_"), "not_enough_evidence")


def _pick_best(passages: list[EvidencePassage], *, max_chars: int = 1200) -> str:
    parts: list[str] = []
    total = 0
    for p in passages:
        text = (p.snippet or p.title or "").strip()
        if not text:
            continue
        chunk = f"[{p.title}] {text}"
        if total + len(chunk) > max_chars:
            chunk = chunk[: max(0, max_chars - total)]
        parts.append(chunk)
        total += len(chunk)
        if total >= max_chars:
            break
    return "\n".join(parts)


def verify_claim_with_nli(
    claim: str,
    passages: list[EvidencePassage],
    *,
    model_name: str,
    min_support: float,
    min_refute: float,
    device: str = "cpu",
) -> ClaimVerification:
    if not claim.strip():
        return ClaimVerification(claim=claim, verdict="not_enough_evidence", confidence=0.0, evidence=passages, rationale="Afirmación vacía.")
    if not passages:
        return ClaimVerification(claim=claim, verdict="not_enough_evidence", confidence=0.0, evidence=[], rationale="No se recuperó evidencia externa.")

    context = _pick_best(passages)
    if not context:
        return ClaimVerification(claim=claim, verdict="not_enough_evidence", confidence=0.0, evidence=passages, rationale="La evidencia recuperada no tenía texto utilizable.")

    try:
        from transformers import pipeline  # type: ignore
    except Exception as exc:
        return ClaimVerification(
            claim=claim,
            verdict="not_enough_evidence",
            confidence=0.0,
            evidence=passages,
            rationale=f"NLI no disponible ({type(exc).__name__}); se requiere evidencia manual.",
        )

    try:
        # device=-1 CPU; 0 GPU. Usamos CPU por defecto para no pelear por VRAM.
        dev = 0 if device == "cuda" else -1
        nli = pipeline("text-classification", model=model_name, device=dev, top_k=None, truncation=True)
        # Formato NLI: premise=contexto, hypothesis=claim
        result = nli({"text": context[:2000], "text_pair": claim[:500]})
        scores_list = result[0] if isinstance(result, list) and result and isinstance(result[0], list) else result
        scores: dict[str, float] = {}
        for item in scores_list:
            if isinstance(item, dict) and "label" in item:
                scores[str(item["label"]).lower()] = float(item.get("score", 0.0))
        # normalizar nombres
        entail = scores.get("entailment", scores.get("entail", 0.0))
        contra = scores.get("contradiction", scores.get("contradict", 0.0))
        neutral = scores.get("neutral", max(0.0, 1.0 - entail - contra))

        if contra >= min_refute and contra >= entail:
            verdict = "refuted"
            conf = contra
            rationale = f"La evidencia contradice la afirmación (contradicción={contra:.2f}, apoyo={entail:.2f})."
        elif entail >= min_support and entail >= contra:
            verdict = "supported"
            conf = entail
            rationale = f"La evidencia respalda la afirmación (apoyo={entail:.2f}, contradicción={contra:.2f})."
        else:
            verdict = "not_enough_evidence"
            conf = max(neutral, entail, contra)
            rationale = f"La evidencia no es concluyente (apoyo={entail:.2f}, contradicción={contra:.2f}, neutral={neutral:.2f})."

        return ClaimVerification(
            claim=claim,
            verdict=verdict,
            confidence=round(float(conf), 4),
            evidence=passages,
            rationale=rationale,
            model=model_name,
        )
    except Exception as exc:
        return ClaimVerification(
            claim=claim,
            verdict="not_enough_evidence",
            confidence=0.0,
            evidence=passages,
            rationale=f"Fallo NLI ({type(exc).__name__}: {exc}).",
            model=model_name,
        )
