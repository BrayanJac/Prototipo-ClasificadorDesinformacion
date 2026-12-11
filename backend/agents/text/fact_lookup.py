"""Contraste externo de afirmaciones (sin API key).

Busca evidencia en Wikipedia (API pública) y verifica la relación
claim↔evidencia con un modelo NLI local.
Reglas de honestidad:
- ``not_found`` / ``not_enough_evidence`` NO implica que la afirmación sea verdadera.
- Los errores se reportan y no se convierten en evidencia negativa.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from core.schemas import (
    Claim,
    ExternalEvidence,
    ExternalFactStatus,
    FactCheckHit,
    TextEvidence,
)
from pipeline.cache import CacheStore

_FALSE_TOKENS = (
    "falso", "false", "incorrect", "enganos", "misleading", "manipul", "fake",
    "pants on fire", "mostly false", "sin evidencia", "no evidence", "desmentid",
    "bulo", "hoax", "distorted", "distorsion", "no es cierto", "refuted",
)
_TRUE_TOKENS = (
    "verdadero", "true", "correct", "accurate", "cierto", "confirmed", "confirmado", "correcto", "supported",
)
_MIXED_TOKENS = (
    "mixto", "mixed", "parcial", "partly", "half true", "half-true", "a medias", "inconcluso",
)


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _classify_rating(value: str | None) -> str:
    if not value:
        return "unknown"
    normalized = _normalize(value)
    if any(token in normalized for token in _MIXED_TOKENS):
        return "mixed"
    if any(token in normalized for token in _FALSE_TOKENS):
        return "false"
    if any(token in normalized for token in _TRUE_TOKENS):
        return "true"
    return "unknown"


def _local_verify_claims(queries: list[str], settings: Any) -> tuple[list[FactCheckHit], list[str], list[str]]:
    """Verificación local sin API key: Wikipedia + NLI."""
    from agents.text.evidence_retriever import rerank_passages, search_wikipedia
    from agents.text.fact_verifier import verify_claim_with_nli

    hits: list[FactCheckHit] = []
    notes: list[str] = []
    errors: list[str] = []
    lang = getattr(settings, "fact_retrieval_lang", "es") or "es"
    max_results = int(getattr(settings, "fact_retrieval_max_results", 5) or 5)
    nli_model = getattr(settings, "fact_nli_model", "") or "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    rerank_model = getattr(settings, "fact_rerank_model", "") or "BAAI/bge-m3"
    use_reranker = bool(getattr(settings, "fact_use_reranker", False))
    min_support = float(getattr(settings, "fact_min_support_score", 0.55))
    min_refute = float(getattr(settings, "fact_min_refute_score", 0.55))
    timeout = float(getattr(settings, "external_timeout_seconds", 10))

    for query in queries:
        try:
            passages = search_wikipedia(query, lang=lang, limit=max_results, timeout=timeout)
        except Exception as exc:
            errors.append(f"Wikipedia fallo ({type(exc).__name__}: {exc}).")
            passages = []
        if use_reranker and passages:
            passages = rerank_passages(query, passages, rerank_model)

        if not passages:
            notes.append(f"Sin evidencia en Wikipedia para: {query[:120]}")
            continue

        verification = verify_claim_with_nli(
            query,
            passages,
            model_name=nli_model,
            min_support=min_support,
            min_refute=min_refute,
            device="cpu",
        )
        verdict_to_rating = {
            "supported": "supported (evidencia recuperada)",
            "refuted": "refuted (evidencia recuperada)",
            "not_enough_evidence": "not_enough_evidence",
        }
        top = passages[0]
        hits.append(FactCheckHit(
            claim_text=query,
            rating=verdict_to_rating.get(verification.verdict, verification.verdict),
            publisher=f"Wikipedia/NLI: {top.title}",
            url=top.url,
            review_date=None,
            claim_reviewed=top.snippet[:280],
        ))
        notes.append(f"{verification.verdict} ({verification.confidence:.2f}): {query[:120]} — {verification.rationale}")

    return hits, notes, errors


def lookup_external_evidence(
    text: TextEvidence,
    settings: Any,
    *,
    cache: CacheStore | None = None,
) -> ExternalEvidence:
    """Contrasta afirmaciones con evidencia externa local (Wikipedia + NLI, sin API key)."""

    if not settings.enable_external_factcheck:
        return ExternalEvidence(
            status=ExternalFactStatus.DISABLED,
            disabled=True,
            notes=["Verificación externa desactivada (ENABLE_EXTERNAL_FACTCHECK=false)."],
        )

    def _is_checkable(claim: Claim) -> bool:
        text_value = (claim.text or "").strip()
        if len(text_value) < 12:
            return False
        if "?" in text_value or "?" in text_value:
            return False
        lowered = text_value.lower()
        conversational = (
            "como estas", "c?mo est?s", "como ha sido", "c?mo ha sido", "buenos dias", "buenos d?as",
            "hola", "gracias", "necesitaba este", "que tal", "qu? tal",
        )
        if any(token in lowered for token in conversational):
            return False
        return bool(claim.verifiable) or len(text_value) >= 25

    claims: list[Claim] = [claim for claim in text.claims if claim.text.strip() and _is_checkable(claim)]
    if not claims:
        return ExternalEvidence(
            status=ExternalFactStatus.NOT_FOUND,
            notes=["No hay afirmaciones factuales verificables (se omitieron frases conversacionales/no verificables). not_found no implica veracidad."],
        )

    selected = claims[: settings.external_max_claims]
    queries = [(claim.search_queries[0] if claim.search_queries else claim.text).strip()[:280] for claim in selected]
    queries = [query for query in queries if query]
    if not queries:
        return ExternalEvidence(status=ExternalFactStatus.NOT_FOUND, notes=["Las afirmaciones no produjeron consultas utilizables."])

    store = cache or CacheStore.from_settings(settings)
    cache_key = store.key("external-local-v1", "es", queries, getattr(settings, "fact_nli_model", ""))
    cached = store.read_json(cache_key, ttl_hours=settings.external_cache_ttl_hours)
    if isinstance(cached, dict) and cached.get("evidence"):
        try:
            evidence = ExternalEvidence.model_validate(cached["evidence"])
            evidence.notes.append("Resultado recuperado de caché local.")
            return evidence
        except ValueError:
            pass

    hits, notes, errors = _local_verify_claims(queries, settings)
    attempted = len(queries) if (hits or errors or notes) else 0

    # Deduplicar
    unique_hits: list[FactCheckHit] = []
    seen: set[str] = set()
    for hit in hits:
        marker = hit.url or f"{hit.publisher}:{hit.claim_text}:{hit.rating}"
        if marker in seen:
            continue
        seen.add(marker)
        unique_hits.append(hit)
    hits = unique_hits[:20]

    ratings = [_classify_rating(h.rating) for h in hits]
    if "false" in ratings and "true" in ratings:
        status = ExternalFactStatus.MIXED
    elif "false" in ratings:
        status = ExternalFactStatus.FALSE
    elif "true" in ratings:
        status = ExternalFactStatus.TRUE
    elif hits:
        status = ExternalFactStatus.NOT_FOUND  # evidencia recuperada pero NLI no concluyente
    elif errors and attempted > 0:
        status = ExternalFactStatus.ERROR
    else:
        status = ExternalFactStatus.NOT_FOUND

    if status == ExternalFactStatus.NOT_FOUND:
        notes.append("Sin evidencia concluyente; no se asume veracidad por ausencia de resultados.")
    elif status == ExternalFactStatus.ERROR:
        notes.append("Las consultas externas fallaron; no se usa como evidencia de veracidad.")
    if status == ExternalFactStatus.TRUE:
        notes.append("El respaldo encontrado es evidencia recuperada (Wikipedia+NLI), no validación absoluta del video completo.")
    if errors:
        notes.append("Errores parciales: " + " | ".join(errors[:4]))

    evidence = ExternalEvidence(
        status=status,
        fact_check_hits=hits,
        queries=queries,
        checked_claims=len(selected),
        disabled=False,
        errors=errors[:8],
        notes=notes[:20],
    )
    if status != ExternalFactStatus.ERROR:
        store.write_json(cache_key, {"evidence": evidence.model_dump(mode="json")})
    return evidence
