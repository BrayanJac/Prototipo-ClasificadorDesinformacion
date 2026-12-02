"""Contraste externo: Google Fact Check Tools API y Wikipedia.

Reglas de honestidad:
- ``not_found`` NO implica que la afirmacion sea verdadera.
- Wikipedia se usa como apoyo documental, no como veredicto.
- Los errores de red se reportan y no se convierten en evidencia negativa.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from core.schemas import (
    Claim,
    ExternalEvidence,
    ExternalFactStatus,
    FactCheckHit,
    TextEvidence,
    WikipediaHit,
)
from pipeline.cache import CacheStore

_FALSE_TOKENS = (
    "falso",
    "false",
    "incorrect",
    "enganos",
    "misleading",
    "manipul",
    "fake",
    "pants on fire",
    "mostly false",
    "sin evidencia",
    "no evidence",
    "desmentid",
    "bulo",
    "hoax",
    "distorted",
    "distorsion",
    "no es cierto",
)
_TRUE_TOKENS = (
    "verdadero",
    "true",
    "correct",
    "accurate",
    "cierto",
    "confirmed",
    "confirmado",
    "correcto",
)
_MIXED_TOKENS = (
    "mixto",
    "mixed",
    "parcial",
    "partly",
    "half true",
    "half-true",
    "a medias",
    "inconcluso",
)
_TAG_RE = re.compile(r"<[^>]+>")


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


def _http_json(url: str, timeout: float, user_agent: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("La API no devolvio un objeto JSON")
    return data


def _google_factcheck(
    query: str,
    settings: Any,
) -> tuple[list[FactCheckHit], str | None]:
    api_key = settings.google_api_key
    if not api_key:
        return [], None
    params = urllib.parse.urlencode(
        {
            "query": query[:400],
            "key": api_key,
            "languageCode": settings.wikipedia_lang,
            "pageSize": 10,
        }
    )
    url = f"https://factchecktools.googleapis.com/v1alpha1/claims:search?{params}"
    try:
        data = _http_json(url, settings.external_timeout_seconds, settings.wikipedia_user_agent)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return [], f"Google Fact Check fallo ({type(exc).__name__}: {exc})."

    hits: list[FactCheckHit] = []
    for claim_payload in data.get("claims", []) or []:
        if not isinstance(claim_payload, dict):
            continue
        claim_text = str(claim_payload.get("text") or "").strip()
        reviews = claim_payload.get("claimReview") or []
        for review in reviews:
            if not isinstance(review, dict):
                continue
            rating_payload = review.get("reviewRating") or {}
            rating = (
                rating_payload.get("alternateName")
                or rating_payload.get("ratingExplanation")
                or rating_payload.get("ratingValue")
            )
            publisher_payload = review.get("publisher") or {}
            publisher = (
                publisher_payload.get("name")
                if isinstance(publisher_payload, dict)
                else str(publisher_payload)
            )
            hits.append(
                FactCheckHit(
                    claim_text=claim_text or query,
                    rating=str(rating).strip() if rating else None,
                    publisher=str(publisher).strip() if publisher else None,
                    url=review.get("url"),
                    review_date=review.get("reviewDate"),
                    claim_reviewed=review.get("title"),
                )
            )
    return hits[:20], None


def _wikipedia_search(
    query: str,
    settings: Any,
) -> tuple[list[WikipediaHit], str | None]:
    lang = settings.wikipedia_lang
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query[:300],
            "srlimit": 3,
            "format": "json",
            "utf8": 1,
        }
    )
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    try:
        data = _http_json(url, settings.external_timeout_seconds, settings.wikipedia_user_agent)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return [], f"Wikipedia fallo ({type(exc).__name__}: {exc})."

    search_results = ((data.get("query") or {}).get("search") or [])[:3]
    hits: list[WikipediaHit] = []
    for result in search_results:
        if not isinstance(result, dict):
            continue
        title = str(result.get("title") or "").strip()
        if not title:
            continue
        snippet = html.unescape(_TAG_RE.sub("", str(result.get("snippet") or ""))).strip()
        hits.append(
            WikipediaHit(
                title=title,
                url=f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'), safe='')}",
                snippet=snippet[:500] or None,
                query=query,
            )
        )
    if hits:
        extract = _wikipedia_extract(hits[0].title, settings)
        if extract:
            hits[0].snippet = extract[:700]
    return hits, None


def _wikipedia_extract(title: str, settings: Any) -> str | None:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "redirects": 1,
            "titles": title,
            "format": "json",
            "utf8": 1,
        }
    )
    url = f"https://{settings.wikipedia_lang}.wikipedia.org/w/api.php?{params}"
    try:
        data = _http_json(url, settings.external_timeout_seconds, settings.wikipedia_user_agent)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    pages = ((data.get("query") or {}).get("pages") or {})
    for page in pages.values():
        if isinstance(page, dict) and page.get("extract"):
            return str(page["extract"]).strip()
    return None


def _aggregate_status(hits: list[FactCheckHit], errors: list[str], attempted: int) -> ExternalFactStatus:
    ratings = [_classify_rating(hit.rating) for hit in hits if hit.rating]
    if "false" in ratings and "true" in ratings:
        return ExternalFactStatus.MIXED
    if "mixed" in ratings and ("false" in ratings or "true" in ratings):
        return ExternalFactStatus.MIXED
    if "false" in ratings:
        return ExternalFactStatus.FALSE
    if "true" in ratings:
        return ExternalFactStatus.TRUE
    if hits:
        return ExternalFactStatus.FOUND
    if errors and attempted > 0:
        return ExternalFactStatus.ERROR
    return ExternalFactStatus.NOT_FOUND


def lookup_external_evidence(
    text: TextEvidence,
    settings: Any,
    *,
    cache: CacheStore | None = None,
) -> ExternalEvidence:
    """Consulta Google Fact Check y Wikipedia para hasta N afirmaciones."""

    if settings.use_mock_models:
        return ExternalEvidence(
            status=ExternalFactStatus.DISABLED,
            disabled=True,
            notes=[
                "MODO MOCK: no se realizan llamadas externas. "
                "Los resultados externos no estan disponibles."
            ],
        )
    if not settings.enable_external_factcheck:
        return ExternalEvidence(
            status=ExternalFactStatus.DISABLED,
            disabled=True,
            notes=["ENABLE_EXTERNAL_FACTCHECK=false."],
        )

    claims: list[Claim] = [claim for claim in text.claims if claim.text.strip()]
    if not claims:
        return ExternalEvidence(
            status=ExternalFactStatus.NOT_FOUND,
            notes=[
                "No hay afirmaciones verificables extraidas. "
                "not_found no implica veracidad."
            ],
        )

    selected = claims[: settings.external_max_claims]
    queries = [
        (claim.search_queries[0] if claim.search_queries else claim.text).strip()[:280]
        for claim in selected
    ]
    queries = [query for query in queries if query]
    if not queries:
        return ExternalEvidence(
            status=ExternalFactStatus.NOT_FOUND,
            notes=["Las afirmaciones no produjeron consultas utilizables."],
        )

    store = cache or CacheStore.from_settings(settings)
    cache_key = store.key(
        "external-v1",
        settings.wikipedia_lang,
        settings.llm_model,
        queries,
    )
    cached = store.read_json(cache_key, ttl_hours=settings.external_cache_ttl_hours)
    if isinstance(cached, dict) and cached.get("evidence"):
        try:
            evidence = ExternalEvidence.model_validate(cached["evidence"])
            evidence.notes.append("Resultado recuperado de cache local.")
            return evidence
        except ValueError:
            pass

    hits: list[FactCheckHit] = []
    wikipedia_hits: list[WikipediaHit] = []
    errors: list[str] = []
    attempted = 0
    google_key_present = bool(settings.google_api_key)
    if not google_key_present:
        errors_note = (
            "GOOGLE_FACTCHECK_API_KEY vacia: se omite Google Fact Check y se "
            "consulta solo Wikipedia."
        )
    else:
        errors_note = ""

    for query in queries:
        if google_key_present:
            attempted += 1
            google_hits, google_error = _google_factcheck(query, settings)
            hits.extend(google_hits)
            if google_error:
                errors.append(google_error)
        attempted += 1
        wiki_hits, wiki_error = _wikipedia_search(query, settings)
        wikipedia_hits.extend(wiki_hits)
        if wiki_error:
            errors.append(wiki_error)

    # Evita duplicados exactos de URL/titulo.
    unique_hits: list[FactCheckHit] = []
    seen_urls: set[str] = set()
    for hit in hits:
        marker = hit.url or f"{hit.publisher}:{hit.claim_text}:{hit.rating}"
        if marker in seen_urls:
            continue
        seen_urls.add(marker)
        unique_hits.append(hit)
    hits = unique_hits[:20]

    unique_wiki: list[WikipediaHit] = []
    seen_titles: set[str] = set()
    for hit in wikipedia_hits:
        marker = f"{hit.title}:{hit.query}"
        if marker in seen_titles:
            continue
        seen_titles.add(marker)
        unique_wiki.append(hit)
    wikipedia_hits = unique_wiki[:12]

    status = _aggregate_status(hits, errors, attempted)
    notes: list[str] = []
    if errors_note:
        notes.append(errors_note)
    if status == ExternalFactStatus.NOT_FOUND:
        notes.append(
            "Sin coincidencias externas para las afirmaciones consultadas; "
            "no se asume veracidad por ausencia de resultados."
        )
    elif status == ExternalFactStatus.ERROR:
        notes.append(
            "Las consultas externas fallaron; no se usa la ausencia de resultados "
            "como evidencia de veracidad."
        )
    if status == ExternalFactStatus.TRUE:
        notes.append(
            "Las coincidencias de verificacion positiva son apoyo documental, "
            "no una validacion automatica del video completo."
        )
    if wikipedia_hits and not hits:
        notes.append(
            "Wikipedia aporta contexto documental; no emite un veredicto de falsedad."
        )
    if errors:
        notes.append("Errores parciales: " + " | ".join(errors[:4]))

    evidence = ExternalEvidence(
        status=status,
        fact_check_hits=hits,
        wikipedia_hits=wikipedia_hits,
        queries=queries,
        checked_claims=len(selected),
        disabled=False,
        errors=errors[:8],
        notes=notes,
    )
    if status != ExternalFactStatus.ERROR:
        store.write_json(
            cache_key,
            {"evidence": evidence.model_dump(mode="json")},
        )
    return evidence
