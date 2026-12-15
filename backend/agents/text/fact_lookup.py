"""Contraste externo de afirmaciones (sin API key).

Busca evidencia en fuentes abiertas (Wikipedia en varios idiomas y GDELT noticias)
y verifica la relación claim-evidencia con un modelo NLI local.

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

_WORD_RE = re.compile(r"\w+", re.UNICODE)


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


def _lexical_overlap(query: str, text: str) -> float:
    q = {t.lower() for t in _WORD_RE.findall(query) if len(t) > 2}
    tks = {t.lower() for t in _WORD_RE.findall(text) if len(t) > 2}
    if not q or not tks:
        return 0.0
    return len(q & tks) / max(len(q), 1)


def _local_verify_claims(queries: list[str], settings: Any) -> tuple[list[FactCheckHit], list[str], list[str]]:
    """Verificación local sin API key: Wikipedia (multi-idioma) + GDELT + NLI."""
    from agents.text.evidence_retriever import (
        rerank_passages,
        search_bing_news_rss,
        search_gdelt_news,
        search_wikipedia_multi,
    )
    from agents.text.fact_verifier import verify_claim_with_nli

    hits: list[FactCheckHit] = []
    notes: list[str] = []
    errors: list[str] = []
    raw_langs = getattr(settings, "fact_retrieval_lang", "es") or "es"
    langs = [l.strip() for l in str(raw_langs).split(",") if l.strip()] or ["es"]
    max_results = int(getattr(settings, "fact_retrieval_max_results", 8) or 8)
    nli_model = getattr(settings, "fact_nli_model", "") or "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    rerank_model = getattr(settings, "fact_rerank_model", "") or "BAAI/bge-m3"
    use_reranker = bool(getattr(settings, "fact_use_reranker", False))
    min_support = float(getattr(settings, "fact_min_support_score", 0.55))
    min_refute = float(getattr(settings, "fact_min_refute_score", 0.55))
    timeout = float(getattr(settings, "external_timeout_seconds", 10))

    for query in queries:
        passages = []
        try:
            passages = search_wikipedia_multi(query, langs=langs, limit=max_results, timeout=timeout)
        except Exception as exc:
            errors.append(f"Wikipedia falló ({type(exc).__name__}: {exc}).")
            passages = []

        # Fuente complementaria: noticias. GDELT aplica límite de tasa (429) en
        # redes compartidas; si no responde se usa Bing News RSS (también sin key).
        news: list[Any] = []
        news_source = "GDELT"
        try:
            news = search_gdelt_news(query, limit=4, timeout=min(timeout, 8.0))
        except Exception as exc:
            errors.append(f"GDELT falló ({type(exc).__name__}: {exc}).")
        if not news:
            news_source = "Bing News RSS"
            try:
                news = search_bing_news_rss(query, limit=4, timeout=min(timeout, 8.0))
            except Exception as exc:
                errors.append(f"Bing News RSS falló ({type(exc).__name__}: {exc}).")

        # Mezclar: agregar noticias si aportan solapamiento léxico.
        merged = list(passages)
        for p in news:
            if _lexical_overlap(query, f"{p.title} {p.snippet}") >= 0.10:
                merged.append(p)

        # Filtro de relevancia mínimo para evitar falsos positivos del NLI.
        relevant = [p for p in merged if _lexical_overlap(query, f"{p.title} {p.snippet}") >= 0.15]
        if use_reranker and relevant:
            relevant = rerank_passages(query, relevant, rerank_model)
        relevant = sorted(
            relevant,
            key=lambda p: _lexical_overlap(query, f"{p.title} {p.snippet}"),
            reverse=True,
        )[:max_results]

        wiki_used = sum(1 for p in relevant if str(p.source).startswith("wikipedia"))
        news_used = len(relevant) - wiki_used
        notes.append(
            f"Fuentes para «{query[:70]}»: Wikipedia={len(passages)} pasajes, "
            f"{news_source}={len(news)} resultados; usados en NLI: "
            f"Wikipedia={wiki_used}, noticias={news_used}."
        )

        if not relevant:
            notes.append(f"Sin evidencia relevante para: {query[:120]}")
            continue

        verification = verify_claim_with_nli(
            query,
            relevant,
            model_name=nli_model,
            min_support=min_support,
            min_refute=min_refute,
            device="cpu",
        )

        # Guardia adicional: si el mejor pasaje tiene baja relación léxica, no concluir.
        best = relevant[0]
        best_overlap = _lexical_overlap(query, f"{best.title} {best.snippet}")
        if verification.verdict in {"supported", "refuted"} and best_overlap < 0.22:
            verification.verdict = "not_enough_evidence"
            verification.rationale = (
                "La evidencia recuperada tiene baja relación léxica con la afirmación; "
                "se evita conclusión automática."
            )

        verdict_to_rating = {
            "supported": "supported (evidencia recuperada)",
            "refuted": "refuted (evidencia recuperada)",
            "not_enough_evidence": "not_enough_evidence",
        }
        # Un registro por proveedor como máximo, para que la evidencia de
        # noticias también sea visible en el expediente (antes solo se mostraba
        # el mejor pasaje, que casi siempre era Wikipedia).
        emitted_groups: set[str] = set()
        for passage in relevant:
            group = "wikipedia" if str(passage.source).startswith("wikipedia") else "noticias"
            if group in emitted_groups:
                continue
            emitted_groups.add(group)
            publisher_source = "Wikipedia/NLI" if group == "wikipedia" else f"{news_source}/NLI"
            hits.append(FactCheckHit(
                claim_text=query,
                rating=verdict_to_rating.get(verification.verdict, verification.verdict),
                publisher=f"{publisher_source}: {passage.title}",
                url=passage.url,
                review_date=None,
                claim_reviewed=(passage.snippet or passage.title)[:280],
            ))
            if len(emitted_groups) >= 2:
                break
        notes.append(f"{verification.verdict} ({verification.confidence:.2f}): {query[:120]} - {verification.rationale}")

    return hits, notes, errors


def lookup_external_evidence(
    text: TextEvidence,
    settings: Any,
    *,
    cache: CacheStore | None = None,
) -> ExternalEvidence:
    """Contrasta afirmaciones con evidencia externa local (sin API key)."""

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
        if "?" in text_value or "¿" in text_value:
            return False
        lowered = text_value.lower()
        conversational = (
            "como estas", "cómo estás", "como ha sido", "cómo ha sido", "buenos dias", "buenos días",
            "hola", "gracias", "necesitaba este", "que tal", "qué tal",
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
    langs = [l.strip() for l in str(getattr(settings, "fact_retrieval_lang", "es") or "es").split(",") if l.strip()] or ["es"]
    # v3: incluye noticias de respaldo y registros por proveedor.
    cache_key = store.key("external-local-v3", langs, queries, getattr(settings, "fact_nli_model", ""))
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
        notes.append("El respaldo encontrado es evidencia recuperada (fuentes abiertas + NLI), no validación absoluta del video completo.")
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
