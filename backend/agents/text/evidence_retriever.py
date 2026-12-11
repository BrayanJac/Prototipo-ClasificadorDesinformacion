"""Recuperación de evidencia desde Wikipedia (sin API key).

Usa la API pública de Wikipedia para obtener pasajes trazables. El reranking
semántico con sentence-transformers es opcional; si no está disponible se usa
un orden léxico simple.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(slots=True)
class EvidencePassage:
    source: str
    title: str
    url: str
    snippet: str
    score: float = 0.0


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text) if len(t) > 2}


def _lexical_score(query: str, text: str) -> float:
    q = _tokens(query)
    t = _tokens(text)
    if not q or not t:
        return 0.0
    overlap = len(q & t)
    return overlap / max(len(q), 1)


def _http_get_json(url: str, timeout: float, user_agent: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def search_wikipedia(query: str, *, lang: str = "es", limit: int = 5, timeout: float = 10.0) -> list[EvidencePassage]:
    if not query.strip():
        return []
    api = f"https://{lang}.wikipedia.org/w/api.php"
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query[:300],
            "srlimit": max(1, min(limit, 10)),
            "format": "json",
            "utf8": 1,
        }
    )
    data = _http_get_json(f"{api}?{params}", timeout, "TesisDesinfoBot/1.0 (academic project)")
    results = (((data.get("query") or {}).get("search")) or [])
    passages: list[EvidencePassage] = []
    titles: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        snippet = re.sub(r"<[^>]+>", " ", str(item.get("snippet") or ""))
        snippet = re.sub(r"\s+", " ", snippet).strip()
        if not title:
            continue
        titles.append(title)
        url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        passages.append(
            EvidencePassage(
                source="wikipedia",
                title=title,
                url=url,
                snippet=snippet,
                score=_lexical_score(query, f"{title} {snippet}"),
            )
        )

    # Enriquecer con extracto (intro) para tener más contexto para NLI.
    if titles:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "redirects": 1,
                "titles": "|".join(titles[:limit]),
                "format": "json",
                "utf8": 1,
            }
        )
        try:
            detail = _http_get_json(f"{api}?{params}", timeout, "TesisDesinfoBot/1.0 (academic project)")
            pages = ((detail.get("query") or {}).get("pages")) or {}
            by_title = {}
            for page in pages.values():
                if isinstance(page, dict):
                    by_title[str(page.get("title") or "")] = str(page.get("extract") or "").strip()
            for p in passages:
                extract = by_title.get(p.title)
                if extract:
                    # conservar snippet corto pero usar extracto como evidencia principal
                    p.snippet = re.sub(r"\s+", " ", extract)[:1200]
                    p.score = _lexical_score(query, f"{p.title} {p.snippet}")
        except Exception:
            pass

    passages.sort(key=lambda x: x.score, reverse=True)
    return passages[:limit]


def rerank_passages(query: str, passages: list[EvidencePassage], model_name: str) -> list[EvidencePassage]:
    """Reranking opcional con sentence-transformers. Falla suave si no hay deps/modelo."""
    if not passages:
        return passages
    try:
        from sentence_transformers import SentenceTransformer, util  # type: ignore
    except Exception:
        return passages
    try:
        model = SentenceTransformer(model_name)
        q_emb = model.encode(query, convert_to_tensor=True)
        p_emb = model.encode([p.snippet or p.title for p in passages], convert_to_tensor=True)
        scores = util.cos_sim(q_emb, p_emb)[0].tolist()
        for p, s in zip(passages, scores):
            p.score = float(s)
        passages.sort(key=lambda x: x.score, reverse=True)
    except Exception:
        return passages
    return passages
