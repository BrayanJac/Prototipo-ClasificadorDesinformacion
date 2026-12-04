"""Agente de transcripcion, PLN y extraccion de afirmaciones.

- ASR: Faster-Whisper con marcas temporales (GPU/CPU).
- Fallback: extraccion heuristica de afirmaciones y banderas retoricas.

La verificacion externa se delega a ``fact_lookup.py``.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from agents.base import AgentContext, BaseAgent
from core.gpu import GPU_LOCK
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
        status = AgentStatus.DEGRADED

        warnings.append("Extracción de afirmaciones heurística.")

        if not claims:
            claims = _heuristic_claims(
                transcript, segments, context.settings.max_claims, entities
            )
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
                asr_backend=asr_backend,
                notes=[
                    "Afirmaciones verificables limitadas a "
                    f"{context.settings.max_claims} por video."
                ],
            ),
            status,
            warnings,
            None,
        )


def _ensure_windows_cuda_dlls() -> None:
    """Expone las DLL de CUDA que trae torch a CTranslate2 en Windows.

    CTranslate2 carga ``cublas64_12.dll``/``cudnn64_9.dll`` en tiempo de
    ejecucion. En Linux las encuentra el loader del sistema; en Windows viven
    dentro de ``torch/lib`` y hay que registrarlas antes de importar
    ``faster_whisper``. Agregar la carpeta solo a ``PATH`` no basta porque
    Windows usa busqueda segura para extensiones nativas.
    """
    if os.name != "nt":
        return
    try:
        import torch  # importacion diferida
    except Exception:  # noqa: BLE001 - sin torch se usa el fallback de ASR
        return
    lib = Path(torch.__file__).parent / "lib"
    if not lib.is_dir():
        return
    os.environ["PATH"] = f"{lib}{os.pathsep}" + os.environ.get("PATH", "")
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        try:
            # El handle debe seguir vivo mientras se use CTranslate2.
            _DLL_HANDLES.append(add_dll_directory(str(lib)))
        except OSError:
            pass


_DLL_HANDLES: list[Any] = []


def _transcribe(
    audio_path: str,
    context: AgentContext,
    warnings: list[str],
) -> tuple[list[TranscriptSegment], str | None, str | None, str | None]:
    # Intentar usar faster-whisper primero (recomendado), fallback a openai-whisper
    try:
        _ensure_windows_cuda_dlls()
        from faster_whisper import WhisperModel
        device = context.settings.resolved_device
        compute_type = context.settings.whisper_compute_type
        if device == "cpu" and compute_type in {"float16", "bfloat16"}:
            compute_type = "int8"
            warnings.append(
                "WHISPER_COMPUTE_TYPE float16 no es estable en CPU; se usa int8."
            )
        try:
            download_root = str(context.settings.models_dir / "whisper")
            # La GPU es compartida con VideoMAE; el candado evita OOM en 4 GB.
            with GPU_LOCK:
                model = WhisperModel(
                    context.settings.whisper_model,
                    device=device,
                    compute_type=compute_type,
                    download_root=download_root,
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
            raise
    except ImportError:
        message = "faster-whisper no esta instalado (Python 3.15 incompatible); intentando openai-whisper..."
        warnings.append(message)
    except Exception as exc:  # noqa: BLE001
        message = f"Faster-Whisper fallo ({type(exc).__name__}: {exc}). Intentando openai-whisper..."
        warnings.append(message)

    # Fallback a openai-whisper (compatible con Python 3.15)
    try:
        import whisper
    except ImportError:
        message = "whisper no esta instalado; no se puede transcribir."
        warnings.append(message)
        return [], None, None, message

    device = context.settings.resolved_device
    try:
        download_root = str(context.settings.models_dir / "whisper")
        model = whisper.load_model(
            context.settings.whisper_model,
            download_root=download_root,
            device=device,
        )
        result = model.transcribe(
            str(audio_path),
            language=None,
            word_timestamps=True,
        )
        segments: list[TranscriptSegment] = []
        for segment in result.get("segments", []):
            text = segment.get("text", "").strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start=max(0.0, float(segment.get("start", 0.0) or 0.0)),
                    end=max(0.0, float(segment.get("end", 0.0) or 0.0)),
                    text=text,
                )
            )
            if len(segments) >= 500:
                break
        language = result.get("language", None)
        backend = f"whisper:{context.settings.whisper_model}"
        return segments, language, backend, None
    except Exception as exc:  # noqa: BLE001
        message = f"Whisper fallo ({type(exc).__name__}: {exc})."
        warnings.append(message)
        return [], None, None, message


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
