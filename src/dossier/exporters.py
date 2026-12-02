"""Exportadores del expediente: JSON estructurado, Markdown y HTML seguro."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from core.schemas import Dossier, Mode
from core.utils import atomic_write_text, human_duration
from dossier.builder import dossier_slug


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/d"
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    if value is None:
        return "n/d"
    return f"{value * 100:.1f}%"


def _value(value: object) -> str:
    if value is None:
        return "n/d"
    if isinstance(value, bool):
        return "sí" if value else "no"
    return str(value)


def _md_cell(value: object) -> str:
    text = _value(value).replace("|", "\\|").replace("\n", "<br>")
    return text


def _md_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    header = "| " + " | ".join(_md_cell(item) for item in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(_md_cell(item) for item in row) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _e(value: object) -> str:
    return html.escape(_value(value), quote=True)


def _safe_url(value: str | None) -> str | None:
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return html.escape(value, quote=True)
    return None


def _html_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    head = "".join(f"<th>{_e(item)}</th>" for item in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{_e(item)}</td>" for item in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        "<table><thead><tr>"
        + head
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


def dossier_to_json(dossier: Dossier) -> str:
    return json.dumps(dossier.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def _mode_label(dossier: Dossier) -> str:
    return "As-Is (matriz original)" if dossier.mode == Mode.AS_IS else "To-Be (matriz optimizada)"


def _hybrid_label(dossier: Dossier) -> str:
    if dossier.mode == Mode.AS_IS or dossier.hybridization is None:
        return "No aplica (As-Is)"
    text = dossier.hybridization.value
    if dossier.secondary_hybridization is not None:
        text += f" (secundario: {dossier.secondary_hybridization.value})"
    return text


def _flags_text(dossier: Dossier) -> str:
    active = [name for name, value in dossier.evidence.text.flags.items() if value]
    return ", ".join(active) if active else "ninguna"


def _external_rows(dossier: Dossier) -> list[list[object]]:
    rows: list[list[object]] = []
    for hit in dossier.evidence.external.fact_check_hits:
        rows.append(
            [
                hit.claim_text[:160],
                hit.rating or "sin rating",
                hit.publisher or "n/d",
                hit.review_date or "n/d",
                hit.url or "n/d",
            ]
        )
    return rows


def _wiki_rows(dossier: Dossier) -> list[list[object]]:
    return [
        [hit.title, hit.query or "", (hit.snippet or "")[:240], hit.url or "n/d"]
        for hit in dossier.evidence.external.wikipedia_hits
    ]


def _alert_rows(dossier: Dossier) -> list[list[object]]:
    return [
        [
            region.frame_index,
            f"{region.timestamp:.2f}s",
            f"({region.x:.2f}, {region.y:.2f})",
            f"{region.width:.2f}x{region.height:.2f}",
            f"{region.score:.2f}",
            region.label,
        ]
        for region in dossier.evidence.vision.alert_regions
    ]


def dossier_to_markdown(dossier: Dossier) -> str:
    vision = dossier.evidence.vision
    audio = dossier.evidence.audio
    text = dossier.evidence.text
    external = dossier.evidence.external

    lines: list[str] = []
    lines.append("# Expediente de Verificación")
    lines.append("")
    lines.append(f"**ID:** `{dossier.id}`  ")
    lines.append(f"**Video:** `{dossier.video.filename}`  ")
    lines.append(f"**SHA-256:** `{dossier.video.sha256}`  ")
    lines.append(f"**Generado (UTC):** {dossier.generated_at.isoformat()}  ")
    lines.append(f"**Esquema:** {dossier.schema_version}")
    lines.append("")
    if dossier.mock:
        lines.append("> **ADVERTENCIA:** expediente generado con datos simulados (mock).")
        lines.append("")

    lines.append("## 1. Resultado")
    lines.append("")
    lines.append(
        _md_table(
            ["Campo", "Valor"],
            [
                ["Modo", _mode_label(dossier)],
                ["Nivel de hibridación", _hybrid_label(dossier)],
                ["Regla activada", dossier.rule_id.value],
                ["Categoría First Draft", f"{dossier.category_label} (`{dossier.category.value}`)"],
                ["Confianza", f"{_pct(dossier.confidence)} ({dossier.confidence_level.value})"],
                ["Revisión humana", "Sí" if dossier.requires_human_review else "No"],
                ["Estado externo", external.status.value],
                ["Duración total", human_duration(dossier.timings.total_ms / 1000.0)],
            ],
        )
    )
    lines.append("")
    lines.append(f"**Definición de la categoría:** {dossier.category_definition}")
    lines.append("")
    lines.append(f"**Justificación:** {dossier.category_rationale}")
    lines.append("")
    lines.append(f"**Regla:** {dossier.rule_explanation}")
    lines.append("")
    lines.append("**Compatibilidad taxonómica:**")
    for note in dossier.compatibility_notes:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## 2. Evidencia de agentes")
    lines.append("")
    lines.append("### 2.1 Visión forense")
    lines.append("")
    lines.append(
        _md_table(
            ["Señal", "Valor", "Interpretación"],
            [
                ["S_man", _fmt(vision.s_man), "manipulación facial localizada"],
                ["S_gen", _fmt(vision.s_gen), "generación visual global"],
                ["face_coverage", _fmt(vision.face_coverage), "proporción de fotogramas con rostro"],
                ["real_scene", _value(vision.real_scene), "base real de cámara"],
                ["escena estática generada", _value(vision.scene_is_static_generated), "posible imagen generada"],
                ["backend", vision.backend.value, "modelo/mock/heurística"],
                ["fotogramas", vision.frames_analyzed, "analizados"],
            ],
        )
    )
    lines.append("")
    if vision.alert_regions:
        lines.append("**Regiones de alerta (XAI aproximada):**")
        lines.append("")
        lines.append(
            _md_table(
                ["Fotograma", "Tiempo", "Origen (x, y)", "Tamaño", "Score", "Etiqueta"],
                _alert_rows(dossier),
            )
        )
        lines.append("")
    if vision.notes:
        lines.extend(f"- {note}" for note in vision.notes)
        lines.append("")

    lines.append("### 2.2 Audio y sincronía AV")
    lines.append("")
    lines.append(
        _md_table(
            ["Señal", "Valor", "Interpretación"],
            [
                ["S_aud", _fmt(audio.s_aud), "voz sintética/clonada"],
                ["lip_sync_score", _fmt(audio.lip_sync_score), "sincronía labial"],
                ["audio_quality", _fmt(audio.audio_quality), "calidad analizable"],
                ["habla detectada", _value(audio.speech_detected), "VAD"],
                ["backend", audio.backend.value, "modelo/mock/heurística"],
                ["lip_sync backend", audio.lip_sync_backend or "n/d", "método"],
            ],
        )
    )
    lines.append("")
    if audio.anomalies:
        lines.append(
            _md_table(
                ["Inicio", "Fin", "Motivo", "Severidad"],
                [
                    [f"{item.start:.2f}s", f"{item.end:.2f}s", item.reason, _fmt(item.severity)]
                    for item in audio.anomalies
                ],
            )
        )
        lines.append("")
    if audio.notes:
        lines.extend(f"- {note}" for note in audio.notes)
        lines.append("")

    lines.append("### 2.3 Transcripción y PLN")
    lines.append("")
    lines.append(
        _md_table(
            ["Campo", "Valor"],
            [
                ["Idioma", text.language or "n/d"],
                ["ASR", text.asr_backend or "n/d"],
                ["LLM/PLN", text.llm_backend or "n/d"],
                ["Encuadre", text.framing or "n/d"],
                ["Coherencia", _fmt(text.coherence_score)],
                ["Banderas", _flags_text(dossier)],
            ],
        )
    )
    lines.append("")
    transcript = text.transcript.strip()
    if transcript:
        clipped = transcript[:4500] + ("..." if len(transcript) > 4500 else "")
        lines.append("**Transcripción:**")
        lines.append("")
        lines.append("```text")
        lines.append(clipped)
        lines.append("```")
        lines.append("")
    if text.claims:
        lines.append("**Afirmaciones verificables:**")
        lines.append("")
        rows = []
        for index, claim in enumerate(text.claims, start=1):
            rows.append(
                [
                    index,
                    claim.text[:500],
                    f"{claim.start:.1f}-{claim.end:.1f}s" if claim.start is not None else "n/d",
                    _value(claim.verifiable),
                ]
            )
        lines.append(_md_table(["#", "Afirmación", "Marcas", "Verificable"], rows))
        lines.append("")

    lines.append("### 2.4 Contraste externo")
    lines.append("")
    lines.append(f"**Estado:** `{external.status.value}`  ")
    lines.append(f"**Consultas:** {', '.join(external.queries) if external.queries else 'ninguna'}")
    lines.append("")
    if external.fact_check_hits:
        lines.append("**Google Fact Check:**")
        lines.append("")
        lines.append(
            _md_table(
                ["Afirmación", "Calificación", "Publicador", "Fecha", "URL"],
                _external_rows(dossier),
            )
        )
        lines.append("")
    if external.wikipedia_hits:
        lines.append("**Wikipedia (apoyo documental):**")
        lines.append("")
        lines.append(
            _md_table(
                ["Título", "Consulta", "Extracto", "URL"],
                _wiki_rows(dossier),
            )
        )
        lines.append("")
    if external.notes:
        lines.extend(f"- {note}" for note in external.notes)
        lines.append("")

    lines.append("## 3. Estado de agentes")
    lines.append("")
    lines.append(
        _md_table(
            ["Agente", "Estado"],
            [[name, status.value] for name, status in dossier.agent_status.items()],
        )
    )
    lines.append("")
    lines.extend(
        f"- **{name}:** {status.value}" for name, status in dossier.agent_status.items()
    )
    lines.append("")

    lines.append("## 4. Configuración reproducible")
    lines.append("")
    lines.append(
        _md_table(
            ["Parámetro", "Valor"],
            [
                ["Dispositivo solicitado", dossier.config.device],
                ["Dispositivo resuelto", dossier.config.resolved_device],
                ["Mock models", _value(dossier.config.mock_models)],
                ["Mock data", _value(dossier.config.mock_data)],
                ["Fingerprint", dossier.config.fingerprint],
                ["Whisper", dossier.config.models.get("whisper")],
                ["Modelo S_man", dossier.config.models.get("vision_manip")],
                ["Modelo S_gen", dossier.config.models.get("vision_gen")],
                ["Modelo S_aud", dossier.config.models.get("audio_synth")],
                ["LLM", f"{dossier.config.llm.get('provider')}:{dossier.config.llm.get('model')}"],
                *[[f"Umbral {key}", value] for key, value in dossier.config.thresholds.items()],
            ],
        )
    )
    lines.append("")
    lines.append("**Tiempos (ms):**")
    lines.append("")
    lines.append(
        _md_table(
            ["Ingesta", "Preproceso", "Visión", "Audio", "Texto", "Externo", "Reglas", "Total"],
            [
                [
                    dossier.timings.ingest_ms,
                    dossier.timings.preprocess_ms,
                    dossier.timings.vision_ms,
                    dossier.timings.audio_ms,
                    dossier.timings.text_ms,
                    dossier.timings.external_ms,
                    dossier.timings.rules_ms,
                    dossier.timings.total_ms,
                ]
            ],
        )
    )
    lines.append("")

    lines.append("## 5. Advertencias y limitaciones")
    lines.append("")
    if dossier.warnings:
        lines.extend(f"- {warning}" for warning in dossier.warnings)
    else:
        lines.append("- Sin advertencias registradas.")
    lines.extend(f"- {limitation}" for limitation in dossier.limitations)
    lines.append("")
    lines.append("---")
    lines.append(
        "Expediente generado automáticamente. La decisión final sobre desinformación "
        "requiere revisión humana y contexto editorial."
    )
    lines.append("")
    return "\n".join(lines)


def _html_page(dossier: Dossier, body: str) -> str:
    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Expediente {_e(dossier.id)}</title>
<style>
:root {{
  --bg: #f5f7fa; --card: #ffffff; --ink: #1f2933; --muted: #52606d;
  --line: #d9e2ec; --accent: #1f6feb; --warn: #b54708; --bad: #b42318; --ok: #067647;
}}
body {{ margin: 0; background: var(--bg); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 32px 20px 64px; }}
header {{ background: linear-gradient(135deg, #0b3d91, #1f6feb); color: white;
  padding: 28px 32px; border-radius: 16px; margin-bottom: 24px; }}
header h1 {{ margin: 0 0 8px; font-size: 1.8rem; }}
header p {{ margin: 4px 0; opacity: .92; }}
section {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 22px 26px; margin: 18px 0; box-shadow: 0 1px 2px rgba(16,24,40,.05); }}
h2 {{ margin-top: 0; border-bottom: 1px solid var(--line); padding-bottom: 8px; }}
h3 {{ margin-bottom: 6px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0 16px; font-size: .94rem; }}
th, td {{ border: 1px solid var(--line); padding: 8px 10px; text-align: left; vertical-align: top; }}
th {{ background: #eef2f7; }}
code, pre {{ background: #eef2f7; border-radius: 6px; }}
code {{ padding: 2px 5px; }}
pre {{ padding: 14px; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 600;
  font-size: .86rem; background: #eef2f7; }}
.badge.high {{ background: #dcfae6; color: var(--ok); }}
.badge.medium {{ background: #fef0c7; color: var(--warn); }}
.badge.low {{ background: #fee4e2; color: var(--bad); }}
.notice {{ border-left: 5px solid var(--warn); background: #fffaeb; padding: 12px 16px;
  border-radius: 8px; margin: 12px 0; }}
.muted {{ color: var(--muted); }}
ul {{ padding-left: 22px; }}
details summary {{ cursor: pointer; font-weight: 600; margin: 8px 0; }}
footer {{ color: var(--muted); font-size: .9rem; text-align: center; margin-top: 28px; }}
</style>
</head>
<body>
<main>
{body}
<footer>Expediente generado automáticamente. Requiere revisión humana para decisiones de alto impacto.</footer>
</main>
</body>
</html>
"""


def dossier_to_html(dossier: Dossier) -> str:
    vision = dossier.evidence.vision
    audio = dossier.evidence.audio
    text = dossier.evidence.text
    external = dossier.evidence.external

    parts: list[str] = []
    parts.append("<header>")
    parts.append("<h1>Expediente de Verificación</h1>")
    parts.append(f"<p><strong>ID:</strong> {_e(dossier.id)}</p>")
    parts.append(f"<p><strong>Video:</strong> {_e(dossier.video.filename)}</p>")
    parts.append(f"<p><strong>SHA-256:</strong> {_e(dossier.video.sha256)}</p>")
    parts.append(f"<p><strong>Generado (UTC):</strong> {_e(dossier.generated_at.isoformat())}</p>")
    parts.append("</header>")

    if dossier.mock:
        parts.append(
            '<div class="notice"><strong>ADVERTENCIA:</strong> expediente generado con '
            "datos simulados (mock). No usar como resultado forense.</div>"
        )

    level = dossier.confidence_level.value
    parts.append("<section><h2>1. Resultado</h2>")
    parts.append(
        _html_table(
            ["Campo", "Valor"],
            [
                ["Modo", _mode_label(dossier)],
                ["Nivel de hibridación", _hybrid_label(dossier)],
                ["Regla activada", dossier.rule_id.value],
                ["Categoría First Draft", f"{dossier.category_label} ({dossier.category.value})"],
                ["Confianza", f"{_pct(dossier.confidence)} ({level})"],
                ["Revisión humana", "Sí" if dossier.requires_human_review else "No"],
                ["Estado externo", external.status.value],
                ["Duración total", human_duration(dossier.timings.total_ms / 1000.0)],
            ],
        )
    )
    parts.append(
        f'<p><span class="badge {_e(level)}">confianza {_e(level)}</span> '
        f'<span class="badge">{_e(dossier.category_label)}</span> '
        f'<span class="badge">{_e(_hybrid_label(dossier))}</span></p>'
    )
    parts.append(f"<p><strong>Definición:</strong> {_e(dossier.category_definition)}</p>")
    parts.append(f"<p><strong>Justificación:</strong> {_e(dossier.category_rationale)}</p>")
    parts.append(f"<p><strong>Regla:</strong> {_e(dossier.rule_explanation)}</p>")
    parts.append("<h3>Compatibilidad taxonómica</h3><ul>")
    parts.extend(f"<li>{_e(note)}</li>" for note in dossier.compatibility_notes)
    parts.append("</ul></section>")

    parts.append("<section><h2>2. Evidencia de agentes</h2>")
    parts.append("<h3>2.1 Visión forense</h3>")
    parts.append(
        _html_table(
            ["Señal", "Valor", "Interpretación"],
            [
                ["S_man", _fmt(vision.s_man), "manipulación facial localizada"],
                ["S_gen", _fmt(vision.s_gen), "generación visual global"],
                ["face_coverage", _fmt(vision.face_coverage), "fotogramas con rostro"],
                ["real_scene", _value(vision.real_scene), "base real de cámara"],
                ["escena estática generada", _value(vision.scene_is_static_generated), "posible imagen generada"],
                ["backend", vision.backend.value, "modelo/mock/heurística"],
                ["fotogramas", vision.frames_analyzed, "analizados"],
            ],
        )
    )
    if vision.alert_regions:
        parts.append("<h4>Regiones de alerta (XAI aproximada)</h4>")
        parts.append(
            _html_table(
                ["Fotograma", "Tiempo", "Origen (x, y)", "Tamaño", "Score", "Etiqueta"],
                _alert_rows(dossier),
            )
        )
    if vision.notes:
        parts.append("<ul>")
        parts.extend(f"<li>{_e(note)}</li>" for note in vision.notes)
        parts.append("</ul>")

    parts.append("<h3>2.2 Audio y sincronía AV</h3>")
    parts.append(
        _html_table(
            ["Señal", "Valor", "Interpretación"],
            [
                ["S_aud", _fmt(audio.s_aud), "voz sintética/clonada"],
                ["lip_sync_score", _fmt(audio.lip_sync_score), "sincronía labial"],
                ["audio_quality", _fmt(audio.audio_quality), "calidad analizable"],
                ["habla detectada", _value(audio.speech_detected), "VAD"],
                ["backend", audio.backend.value, "modelo/mock/heurística"],
                ["lip_sync backend", audio.lip_sync_backend or "n/d", "método"],
            ],
        )
    )
    if audio.anomalies:
        parts.append(
            _html_table(
                ["Inicio", "Fin", "Motivo", "Severidad"],
                [
                    [f"{item.start:.2f}s", f"{item.end:.2f}s", item.reason, _fmt(item.severity)]
                    for item in audio.anomalies
                ],
            )
        )
    if audio.notes:
        parts.append("<ul>")
        parts.extend(f"<li>{_e(note)}</li>" for note in audio.notes)
        parts.append("</ul>")

    parts.append("<h3>2.3 Transcripción y PLN</h3>")
    parts.append(
        _html_table(
            ["Campo", "Valor"],
            [
                ["Idioma", text.language or "n/d"],
                ["ASR", text.asr_backend or "n/d"],
                ["LLM/PLN", text.llm_backend or "n/d"],
                ["Encuadre", text.framing or "n/d"],
                ["Coherencia", _fmt(text.coherence_score)],
                ["Banderas", _flags_text(dossier)],
            ],
        )
    )
    if text.transcript.strip():
        clipped = text.transcript.strip()[:4500]
        if len(text.transcript) > 4500:
            clipped += "..."
        parts.append(f"<h4>Transcripción</h4><pre>{_e(clipped)}</pre>")
    if text.claims:
        parts.append("<h4>Afirmaciones verificables</h4>")
        rows = []
        for index, claim in enumerate(text.claims, start=1):
            rows.append(
                [
                    index,
                    claim.text[:500],
                    f"{claim.start:.1f}-{claim.end:.1f}s" if claim.start is not None else "n/d",
                    _value(claim.verifiable),
                ]
            )
        parts.append(_html_table(["#", "Afirmación", "Marcas", "Verificable"], rows))

    parts.append("<h3>2.4 Contraste externo</h3>")
    parts.append(
        _html_table(
            ["Campo", "Valor"],
            [
                ["Estado", external.status.value],
                ["Consultas", ", ".join(external.queries) if external.queries else "ninguna"],
                ["Afirmaciones consultadas", external.checked_claims],
            ],
        )
    )
    if external.fact_check_hits:
        parts.append("<h4>Google Fact Check</h4>")
        rows = []
        for hit in external.fact_check_hits:
            safe = _safe_url(hit.url)
            url_display = (
                f'<a href="{safe}" rel="noopener noreferrer">enlace</a>' if safe else _e(hit.url or "n/d")
            )
            rows.append(
                [
                    hit.claim_text[:160],
                    hit.rating or "sin rating",
                    hit.publisher or "n/d",
                    hit.review_date or "n/d",
                    url_display,
                ]
            )
        head = "".join(f"<th>{_e(item)}</th>" for item in ["Afirmación", "Calificación", "Publicador", "Fecha", "URL"])
        body = "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        parts.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    if external.wikipedia_hits:
        parts.append("<h4>Wikipedia (apoyo documental)</h4>")
        rows = []
        for hit in external.wikipedia_hits:
            safe = _safe_url(hit.url)
            link = f'<a href="{safe}" rel="noopener noreferrer">enlace</a>' if safe else _e(hit.url or "n/d")
            rows.append([hit.title, hit.query or "", (hit.snippet or "")[:300], link])
        head = "".join(f"<th>{_e(item)}</th>" for item in ["Título", "Consulta", "Extracto", "URL"])
        body = "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        parts.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    if external.notes:
        parts.append("<ul>")
        parts.extend(f"<li>{_e(note)}</li>" for note in external.notes)
        parts.append("</ul>")

    parts.append("<h3>Estado de agentes</h3>")
    parts.append(
        _html_table(
            ["Agente", "Estado"],
            [[name, status.value] for name, status in dossier.agent_status.items()],
        )
    )
    parts.append("</section>")

    parts.append("<section><h2>3. Configuración reproducible</h2>")
    config_rows: list[list[object]] = [
        ["Dispositivo solicitado", dossier.config.device],
        ["Dispositivo resuelto", dossier.config.resolved_device],
        ["Mock models", _value(dossier.config.mock_models)],
        ["Mock data", _value(dossier.config.mock_data)],
        ["Fingerprint", dossier.config.fingerprint],
        ["Whisper", dossier.config.models.get("whisper")],
        ["Modelo S_man", dossier.config.models.get("vision_manip")],
        ["Modelo S_gen", dossier.config.models.get("vision_gen")],
        ["Modelo S_aud", dossier.config.models.get("audio_synth")],
        ["LLM", f"{dossier.config.llm.get('provider')}:{dossier.config.llm.get('model')}"],
    ]
    config_rows.extend(
        [f"Umbral {key}", value] for key, value in dossier.config.thresholds.items()
    )
    parts.append(_html_table(["Parámetro", "Valor"], config_rows))
    parts.append(
        _html_table(
            ["Ingesta", "Preproceso", "Visión", "Audio", "Texto", "Externo", "Reglas", "Total (ms)"],
            [
                [
                    dossier.timings.ingest_ms,
                    dossier.timings.preprocess_ms,
                    dossier.timings.vision_ms,
                    dossier.timings.audio_ms,
                    dossier.timings.text_ms,
                    dossier.timings.external_ms,
                    dossier.timings.rules_ms,
                    dossier.timings.total_ms,
                ]
            ],
        )
    )
    parts.append("</section>")

    parts.append("<section><h2>4. Advertencias y limitaciones</h2><ul>")
    if dossier.warnings:
        parts.extend(f"<li>{_e(warning)}</li>" for warning in dossier.warnings)
    else:
        parts.append("<li>Sin advertencias registradas.</li>")
    parts.extend(f"<li>{_e(limitation)}</li>" for limitation in dossier.limitations)
    parts.append("</ul></section>")

    parts.append("<section><details><summary>JSON completo del expediente</summary>")
    parts.append(f"<pre>{_e(dossier_to_json(dossier))}</pre>")
    parts.append("</details></section>")

    return _html_page(dossier, "\n".join(parts))


def write_dossier(
    dossier: Dossier,
    directory: str | Path,
    *,
    formats: tuple[str, ...] = ("json", "md", "html"),
) -> dict[str, Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    base = dossier_slug(dossier)
    outputs: dict[str, Path] = {}
    if "json" in formats:
        outputs["json"] = atomic_write_text(target / f"{base}.json", dossier_to_json(dossier))
    if "md" in formats:
        outputs["md"] = atomic_write_text(target / f"{base}.md", dossier_to_markdown(dossier))
    if "html" in formats:
        outputs["html"] = atomic_write_text(target / f"{base}.html", dossier_to_html(dossier))
    return outputs


def export_dossier(
    dossier: Dossier,
    output_dir: str | Path,
    *,
    formats: tuple[str, ...] = ("json", "md", "html"),
) -> dict[str, Path]:
    return write_dossier(dossier, Path(output_dir), formats=formats)
