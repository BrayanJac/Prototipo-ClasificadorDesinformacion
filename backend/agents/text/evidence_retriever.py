"""Recuperación de evidencia desde fuentes abiertas (sin API key).

Fuentes:
- Wikipedia (API pública) en uno o varios idiomas.
- GDELT Doc API (noticias abiertas, sin API key) como fuente complementaria.

El reranking semántico con sentence-transformers es opcional; si no está disponible
se usa un orden léxico simple.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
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
                source=f"wikipedia:{lang}",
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
                    p.snippet = re.sub(r"\s+", " ", extract)[:1200]
                    p.score = _lexical_score(query, f"{p.title} {p.snippet}")
        except Exception:
            pass

    passages.sort(key=lambda x: x.score, reverse=True)
    return passages[:limit]


def search_wikipedia_multi(query: str, *, langs: list[str], limit: int = 5, timeout: float = 10.0) -> list[EvidencePassage]:
    out: list[EvidencePassage] = []
    seen: set[str] = set()
    per_lang = max(2, min(limit, 5))
    for lang in langs:
        lang = (lang or "").strip().lower()
        if not lang:
            continue
        try:
            passages = search_wikipedia(query, lang=lang, limit=per_lang, timeout=timeout)
        except Exception:
            passages = []
        for p in passages:
            key = p.url or f"{p.source}:{p.title}"
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    out.sort(key=lambda x: x.score, reverse=True)
    return out[:limit]


def search_gdelt_news(query: str, *, limit: int = 3, timeout: float = 10.0) -> list[EvidencePassage]:
    """Busca titulares/noticias en GDELT (sin API key). Fuente complementaria."""
    if not query.strip():
        return []
    q = " ".join(_tokens(query))[:120].strip()
    if not q:
        q = query[:120]
    params = urllib.parse.urlencode(
        {
            "query": q,
            "mode": "ArtList",
            "maxrecords": max(1, min(limit, 5)),
            "format": "json",
            "sort": "HybridRel",
        }
    )
    url = f"https://api.gdeltproject.org/api/v2/doc/doc?{params}"
    try:
        data = _http_get_json(url, timeout, "TesisDesinfoBot/1.0 (academic project)")
    except Exception:
        return []
    articles = data.get("articles") or []
    passages: list[EvidencePassage] = []
    for art in articles:
        if not isinstance(art, dict):
            continue
        title = str(art.get("title") or "").strip()
        page_url = str(art.get("url") or "").strip()
        source_domain = str(art.get("domain") or art.get("sourcecountry") or "gdelt").strip()
        text = f"{title} {source_domain}".strip()
        if not title and not page_url:
            continue
        passages.append(
            EvidencePassage(
                source="gdelt",
                title=title or page_url,
                url=page_url,
                snippet=title[:500],
                score=_lexical_score(query, text),
            )
        )
    passages.sort(key=lambda x: x.score, reverse=True)
    return passages[:limit]


def search_bing_news_rss(query: str, *, limit: int = 3, timeout: float = 10.0) -> list[EvidencePassage]:
    """Busca noticias en Bing News RSS (sin API key).

    Se usa como respaldo cuando GDELT no responde o aplica límite de tasa
    (HTTP 429), frecuente en entornos compartidos.
    """
    if not query.strip():
        return []
    url = (
        "https://www.bing.com/news/search?"
        + urllib.parse.urlencode(
            {"q": query[:180], "format": "rss", "setlang": "es-ES", "cc": "ES"}
        )
    )
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "TesisDesinfoBot/1.0 (academic project)"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        root = ET.fromstring(raw)
    except Exception:
        return []

    passages: list[EvidencePassage] = []
    for item in root.findall("./channel/item")[: max(1, min(limit, 10))]:
        title = re.sub(r"\s+", " ", item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        description = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
        description = re.sub(r"\s+", " ", description).strip()
        source_node = item.find("source")
        source_name = (
            "".join(source_node.itertext()).strip()
            if source_node is not None
            else ""
        )
        if not title and not link:
            continue
        source_label = source_name or "bing-news"
        passages.append(
            EvidencePassage(
                source=f"news:{source_label}",
                title=title or link,
                url=link,
                snippet=(description or title)[:500],
                score=_lexical_score(query, f"{title} {description} {source_label}"),
            )
        )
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
