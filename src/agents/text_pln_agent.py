"""Agente de transcripcion, PLN y extraccion de afirmaciones.

- ASR: Faster-Whisper con marcas temporales (GPU/CPU).
- PLN: Qwen via Ollama o endpoint compatible con OpenAI.
- Fallback: extraccion heuristica de afirmaciones y banderas retoricas.

La verificacion externa se delega a ``fact_lookup.py``.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agents.base import AgentContext, BaseAgent
from agents.mock_utils import filename_profile, rng_for
from core.schemas import (
    AgentStatus,
    Claim,
    TextEvidence,
    TranscriptSegment,
)
from core.utils import clamp

_FLAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "satire": (
        "parodia",
        "satira",
        "broma",
        "humor",
        "meme",
        "ironia",
        "parody",
        "satire",
        "joke",
        "sketch",
    ),
    "impersonation": (
        "suplant",
        "haciendose pasar",
        "se hace pasar",
        "impostor",
        "impersonat",
        "finge ser",
        "perfil falso",
        "falsa identidad",
    ),
    "false_connection": (
        "sin relacion",
        "no tiene relacion",
        "sin pruebas",
        "sin evidencia",
        "vinculado falsamente",
        "falsamente relacion",
        "no corresponde al",
    ),
    "false_context": (
        "fuera de contexto",
        "imagen antigua",
        "video antiguo",
        "no es de",
        "no corresponde a la fecha",
        "ocurrio en otro",
    ),
    "false_attribution": (
        "atribuye",
        "atribuido",
        "se le atribuye",
        "nunca dijo",
        "no dijo",
        "falsamente atribuido",
        "cita falsa",
    ),
    "misleading": (
        "engano",
        "engana",
        "misleading",
        "desinforma",
        "manipula la informacion",
        "recorte",
        "titular enganoso",
    ),
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ENTITY_RE = re.compile(r"\b[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,}\b")


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _detect_flags(transcript: str) -> dict[str, bool]:
    normalized = _normalize(transcript)
    return {
        name: any(keyword in normalized for keyword in keywords)
        for name, keywords in _FLAG_KEYWORDS.items()
    }


def _strip_code_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class TextPLNAgent(BaseAgent):
    name = "text_pln"

    def fallback(self) -> TextEvidence:
        return TextEvidence(
            transcript="",
            claims=[],
            notes=["Agente de texto sin evidencia."],
        )

    def _run(
        self, context: AgentContext
    ) -> tuple[TextEvidence, AgentStatus, list[str], str | None]:
        if context.settings.use_mock_models:
            evidence, status = self._mock(context)
            return evidence, status, [], None

        audio = context.preprocess.audio
        if audio is None or not Path(audio.path).exists():
            return (
                TextEvidence(
                    transcript="",
                    claims=[],
                    notes=["No hay audio para transcribir."],
                ),
                AgentStatus.SKIPPED,
                ["Agente de texto omitido: no hay audio."],
                None,
            )

        warnings: list[str] = []
        segments, language, asr_backend, asr_error = _transcribe(audio.path, context, warnings)
        transcript = " ".join(segment.text for segment in segments if segment.text).strip()
        if not transcript:
            notes = ["No se obtuvo transcripcion util."]
            if asr_error:
                notes.append(asr_error)
            return (
                TextEvidence(
                    language=language,
                    transcript="",
                    segments=segments,
                    claims=[],
                    asr_backend=asr_backend,
                    notes=notes,
                ),
                AgentStatus.DEGRADED,
                warnings or [asr_error or "Transcripcion vacia."],
                None,
            )

        claims: list[Claim] = []
        flags = _detect_flags(transcript)
        framing: str | None = None
        coherence: float | None = None
        entities = _extract_entities(transcript)
        llm_backend = "heuristic"
        status = AgentStatus.DEGRADED

        if (
            context.settings.enable_llm_claims
            and context.settings.llm_provider != "none"
        ):
            payload, llm_backend, llm_error = _call_llm(
                transcript, segments, language, context
            )
            if payload is not None:
                claims, flags, framing, coherence, entities = _claims_from_payload(
                    payload,
                    segments,
                    context.settings.max_claims,
                    flags,
                    entities,
                )
                status = AgentStatus.OK
            else:
                warnings.append(
                    (llm_error or "El LLM no devolvio un JSON utilizable.")
                    + " Se usa extraccion heuristica."
                )
        else:
            warnings.append(
                "LLM deshabilitado; extraccion de afirmaciones heuristica."
            )

        if not claims:
            claims = _heuristic_claims(
                transcript, segments, context.settings.max_claims, entities
            )
            if llm_backend == "heuristic":
                status = AgentStatus.DEGRADED

        if not entities:
            entities = _extract_entities(transcript)
        for claim in claims:
            if not claim.search_queries:
                claim.search_queries = [claim.text[:280]]

        if status == AgentStatus.DEGRADED:
            warnings.append(
                "PLN degradado: las afirmaciones/banderas provienen de heuristicas."
            )

        return (
            TextEvidence(
                language=language,
                transcript=transcript,
                segments=segments,
                claims=claims,
                framing=framing or "heurístico",
                coherence_score=coherence,
                flags=flags,
                entities=entities[:20],
                llm_backend=llm_backend,
                asr_backend=asr_backend,
                mock=False,
                notes=[
                    "Afirmaciones verificables limitadas a "
                    f"{context.settings.max_claims} por video."
                ],
            ),
            status,
            warnings,
            None,
        )

    # ------------------------------------------------------------------ mock
    def _mock(self, context: AgentContext) -> tuple[TextEvidence, AgentStatus]:
        profile = filename_profile(context.media.filename)
        rng = rng_for(context.sha256, self.name, context.settings.mock_random_seed)
        stem = Path(context.media.filename).stem
        if profile["no_audio"]:
            return (
                TextEvidence(
                    transcript="",
                    claims=[],
                    flags={},
                    mock=True,
                    notes=["MODO MOCK: archivo marcado como sin audio."],
                ),
                AgentStatus.SKIPPED,
            )

        if profile["synthetic"] or profile["manipulation"]:
            transcript = (
                f"[MOCK] Transcripción simulada para '{stem}'. "
                "El video afirma que un acontecimiento ocurrió en una fecha y lugar "
                "específicos, aunque no se muestra la fuente original. "
                "Una voz asegura que la grabación fue publicada por un medio nacional."
            )
            flags = {
                "satire": False,
                "impersonation": False,
                "false_connection": True,
                "false_context": True,
                "false_attribution": rng.random() < 0.5,
                "misleading": True,
            }
            claims = [
                Claim(
                    text="El acontecimiento mostrado ocurrió en la fecha y lugar indicados.",
                    start=0.0,
                    end=6.0,
                    verifiable=True,
                    confidence=0.62,
                    entities=["Medio Nacional"],
                    search_queries=["acontecimiento fecha y lugar indicados"],
                ),
                Claim(
                    text="La grabación fue publicada por un medio nacional.",
                    start=6.0,
                    end=12.0,
                    verifiable=True,
                    confidence=0.58,
                    entities=["Medio Nacional"],
                    search_queries=["grabación publicada medio nacional"],
                ),
            ]
        else:
            transcript = (
                f"[MOCK] Transcripción simulada para '{stem}'. "
                "El video describe un evento cotidiano y cita declaraciones generales "
                "sin cifras controvertidas."
            )
            flags = {
                "satire": False,
                "impersonation": False,
                "false_connection": False,
                "false_context": False,
                "false_attribution": False,
                "misleading": False,
            }
            claims = [
                Claim(
                    text="El video describe un evento cotidiano sin cifras controvertidas.",
                    start=0.0,
                    end=5.0,
                    verifiable=False,
                    confidence=0.4,
                    entities=[],
                    search_queries=["evento cotidiano"],
                )
            ]

        return (
            TextEvidence(
                language="es",
                transcript=transcript,
                segments=[
                    TranscriptSegment(start=0.0, end=6.0, text=transcript.split(".")[0] + "."),
                    TranscriptSegment(start=6.0, end=12.0, text=" ".join(transcript.split(".")[2:])),
                ],
                claims=claims[: context.settings.max_claims],
                framing="mock",
                coherence_score=0.55,
                flags=flags,
                entities=["Medio Nacional"] if flags["false_attribution"] else [],
                llm_backend="mock",
                asr_backend="mock",
                mock=True,
                notes=[
                    "MODO MOCK: transcripcion, afirmaciones y banderas simuladas; "
                    "no constituyen evidencia."
                ],
            ),
            AgentStatus.OK,
        )


def _transcribe(
    audio_path: str,
    context: AgentContext,
    warnings: list[str],
) -> tuple[list[TranscriptSegment], str | None, str | None, str | None]:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        message = "faster-whisper no esta instalado; no se puede transcribir."
        warnings.append(message)
        return [], None, None, message

    device = context.settings.resolved_device
    compute_type = context.settings.whisper_compute_type
    if device == "cpu" and compute_type in {"float16", "bfloat16"}:
        compute_type = "int8"
        warnings.append(
            "WHISPER_COMPUTE_TYPE float16 no es estable en CPU; se usa int8."
        )
    try:
        model = WhisperModel(
            context.settings.whisper_model,
            device=device,
            compute_type=compute_type,
        )
        iterator, info = model.transcribe(
            str(audio_path),
            language=None,
            vad_filter=True,
            beam_size=5,
        )
        segments: list[TranscriptSegment] = []
        for segment in iterator:
            text = (getattr(segment, "text", "") or "").strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start=max(0.0, float(getattr(segment, "start", 0.0) or 0.0)),
                    end=max(0.0, float(getattr(segment, "end", 0.0) or 0.0)),
                    text=text,
                )
            )
            if len(segments) >= 500:
                break
        language = getattr(info, "language", None)
        backend = f"faster-whisper:{context.settings.whisper_model}:{compute_type}"
        return segments, language, backend, None
    except Exception as exc:  # noqa: BLE001
        message = f"Faster-Whisper fallo ({type(exc).__name__}: {exc})."
        warnings.append(message)
        return [], None, None, message


def _call_llm(
    transcript: str,
    segments: list[TranscriptSegment],
    language: str | None,
    context: AgentContext,
) -> tuple[dict[str, Any] | None, str, str | None]:
    settings = context.settings
    base_url = settings.ollama_base_url.rstrip("/")
    system_prompt = (
        "Eres un analista de desinformacion audiovisual. Extrae hasta "
        f"{settings.max_claims} afirmaciones verificables del texto, con marcas "
        "temporales aproximadas. Evalua encuadre, coherencia y banderas retoricas. "
        "No determines veracidad: solo describE indicios observables. "
        "Devuelve SOLO JSON valido con este esquema: "
        '{"claims":[{"text":"...","start":0.0,"end":1.0,"verifiable":true,'
        '"entities":["..."],"search_queries":["..."]}],'
        '"framing":"...","coherence_score":0.0,'
        '"flags":{"satire":false,"impersonation":false,"false_connection":false,'
        '"false_context":false,"false_attribution":false,"misleading":false}}.'
    )
    segment_text = "\n".join(
        f"[{segment.start:.1f}-{segment.end:.1f}] {segment.text}" for segment in segments
    )[:12000]
    user_prompt = (
        f"Idioma detectado: {language or 'desconocido'}\n"
        f"Transcripcion:\n{segment_text or transcript[:12000]}"
    )

    if settings.llm_provider == "ollama":
        url = f"{base_url}/api/chat"
        payload = {
            "model": settings.llm_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": settings.llm_temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        backend = f"ollama:{settings.llm_model}"
    elif settings.llm_provider == "openai_compatible":
        url = f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions"
        payload = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        backend = f"openai_compatible:{settings.llm_model}"
    else:
        return None, "heuristic", "LLM_PROVIDER=none"

    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=settings.llm_timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if settings.llm_provider == "ollama":
            content = (data.get("message") or {}).get("content", "")
        else:
            choices = data.get("choices") or []
            content = ((choices[0] if choices else {}).get("message") or {}).get("content", "")
        parsed = json.loads(_strip_code_fences(str(content)))
        if not isinstance(parsed, dict):
            return None, backend, "El LLM devolvio un JSON que no es objeto."
        return parsed, backend, None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return None, backend, f"LLM no disponible ({type(exc).__name__}: {exc})."


def _claims_from_payload(
    payload: dict[str, Any],
    segments: list[TranscriptSegment],
    max_claims: int,
    base_flags: dict[str, bool],
    base_entities: list[str],
) -> tuple[list[Claim], dict[str, bool], str | None, float | None, list[str]]:
    claims: list[Claim] = []
    raw_claims = payload.get("claims")
    if isinstance(raw_claims, list):
        for raw in raw_claims[:max_claims]:
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("text", "")).strip()
            if len(text) < 8:
                continue
            start = _as_optional_float(raw.get("start"))
            end = _as_optional_float(raw.get("end"))
            if start is None or end is None:
                start, end = _timestamps_for_text(text, segments)
            entities = [
                str(entity).strip()
                for entity in (raw.get("entities") or [])
                if str(entity).strip()
            ][:10]
            queries = [
                str(query).strip()
                for query in (raw.get("search_queries") or [])
                if str(query).strip()
            ][:3]
            try:
                claim = Claim(
                    text=text,
                    start=start,
                    end=end,
                    verifiable=bool(raw.get("verifiable", True)),
                    confidence=0.7,
                    entities=entities,
                    search_queries=queries,
                )
            except ValueError:
                continue
            claims.append(claim)

    flags = dict(base_flags)
    raw_flags = payload.get("flags")
    if isinstance(raw_flags, dict):
        for name in _FLAG_KEYWORDS:
            if name in raw_flags:
                flags[name] = bool(raw_flags[name])

    framing = str(payload.get("framing")).strip() if payload.get("framing") else None
    coherence = _as_optional_float(payload.get("coherence_score"))
    if coherence is not None:
        coherence = round(clamp(coherence), 3)
    entities = [
        str(entity).strip()
        for entity in (payload.get("entities") or [])
        if str(entity).strip()
    ][:20]
    if not entities:
        entities = base_entities
    return claims, flags, framing, coherence, entities


def _as_optional_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _timestamps_for_text(
    text: str, segments: list[TranscriptSegment]
) -> tuple[float | None, float | None]:
    probe = _normalize(text)[:40]
    for segment in segments:
        if probe and probe in _normalize(segment.text):
            return segment.start, segment.end
    return None, None


def _heuristic_claims(
    transcript: str,
    segments: list[TranscriptSegment],
    max_claims: int,
    entities: list[str],
) -> list[Claim]:
    candidates: list[tuple[float, str]] = []
    for sentence in _SENTENCE_SPLIT.split(transcript):
        sentence = sentence.strip()
        if len(sentence) < 24:
            continue
        normalized = _normalize(sentence)
        score = 0.0
        if re.search(r"\d", sentence):
            score += 2.0
        if "%" in sentence or "por ciento" in normalized:
            score += 1.0
        if any(entity.lower() in normalized for entity in entities[:10]):
            score += 1.0
        if any(
            verb in normalized
            for verb in ("afirma", "asegura", "ocurrio", "publico", "dijo", "revelo", "fue")
        ):
            score += 0.8
        score += min(len(sentence) / 220.0, 1.0)
        candidates.append((score, sentence))
    candidates.sort(key=lambda item: item[0], reverse=True)

    claims: list[Claim] = []
    for score, sentence in candidates[:max_claims]:
        start, end = _timestamps_for_text(sentence, segments)
        claims.append(
            Claim(
                text=sentence[:500],
                start=start,
                end=end,
                verifiable=score >= 1.0,
                confidence=round(clamp(0.35 + score * 0.08), 3),
                entities=[entity for entity in entities if entity.lower() in _normalize(sentence)][:6],
                search_queries=[sentence[:280]],
            )
        )
    return claims


def _extract_entities(transcript: str) -> list[str]:
    seen: list[str] = []
    for match in _ENTITY_RE.findall(transcript):
        if match not in seen:
            seen.append(match)
    return seen[:20]
