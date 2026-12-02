"""Interfaz Streamlit: cargar un video, ajustar umbrales y comparar modos."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover - depende del entorno
    raise RuntimeError(
        "Streamlit no esta instalado en la imagen. "
        "Reconstruye con INSTALL_EXTRAS=ui,dev o all."
    ) from exc

from agents.orchestrator import Orchestrator
from config.settings import Settings, get_settings
from core.schemas import Dossier, Mode
from core.utils import human_duration, safe_slug, utc_now
from dossier.builder import build_dossier
from dossier.exporters import (
    dossier_to_html,
    dossier_to_json,
    dossier_to_markdown,
    write_dossier,
)


def _save_upload(uploaded: Any, settings: Settings) -> Path:
    data = bytes(uploaded.getbuffer())
    digest = hashlib.sha256(data).hexdigest()
    suffix = Path(uploaded.name).suffix or ".mp4"
    stem = safe_slug(Path(uploaded.name).stem, 60)
    target = settings.uploads_dir / f"{digest[:12]}_{stem}{suffix.lower()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def _make_settings(base: Settings, values: dict[str, Any]) -> Settings:
    return base.with_overrides(**values)


def _row_table(rows: list[list[Any]], headers: list[str]) -> list[dict[str, Any]]:
    return [dict(zip(headers, row, strict=False)) for row in rows]


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/d" if value is None else f"{value:.{digits}f}"


def _render_summary(dossier: Dossier) -> None:
    st.subheader(dossier.mode.value)
    hybrid = dossier.hybridization.value if dossier.hybridization else "no aplica"
    st.metric("Categoría First Draft", dossier.category_label)
    cols = st.columns(3)
    cols[0].metric("Confianza", f"{dossier.confidence:.2f}", dossier.confidence_level.value)
    cols[1].metric("Hibridación", hybrid)
    cols[2].metric("Regla", dossier.rule_id.value)
    if dossier.requires_human_review:
        st.warning("Requiere revisión humana antes de usarse como decisión.")
    st.caption(dossier.category_rationale)
    st.markdown(f"**Definición:** {dossier.category_definition}")
    st.markdown(f"**Regla aplicada:** {dossier.rule_explanation}")
    if dossier.compatibility_notes:
        st.markdown("**Compatibilidad taxonómica**")
        for note in dossier.compatibility_notes:
            st.markdown(f"- {note}")
    if dossier.mock:
        st.error("Expediente MOCK: los valores son simulados, no evidencia forense.")
    with st.expander("Advertencias y limitaciones"):
        for warning in dossier.warnings:
            st.markdown(f"- {warning}")
        for limitation in dossier.limitations:
            st.markdown(f"- {limitation}")


def _render_evidence(dossier: Dossier) -> None:
    vision = dossier.evidence.vision
    audio = dossier.evidence.audio
    text = dossier.evidence.text
    external = dossier.evidence.external

    tabs = st.tabs(["Visión forense", "Audio / AV", "Texto / PLN", "Externo", "Configuración"])
    with tabs[0]:
        st.table(
            _row_table(
                [
                    ["S_man", _fmt(vision.s_man), "manipulación facial localizada"],
                    ["S_gen", _fmt(vision.s_gen), "generación visual global"],
                    ["face_coverage", _fmt(vision.face_coverage), "proporción con rostro"],
                    ["real_scene", str(vision.real_scene), "base real de cámara"],
                    [
                        "escena estática generada",
                        str(vision.scene_is_static_generated),
                        "posible imagen generada",
                    ],
                    ["backend", vision.backend.value, "modelo/mock/heurística"],
                    ["fotogramas", vision.frames_analyzed, "analizados"],
                ],
                ["Señal", "Valor", "Interpretación"],
            )
        )
        if vision.alert_regions:
            st.markdown("**Regiones de alerta (XAI aproximada)**")
            st.table(
                _row_table(
                    [
                        [
                            region.frame_index,
                            f"{region.timestamp:.2f}s",
                            f"({region.x:.2f}, {region.y:.2f})",
                            f"{region.width:.2f}x{region.height:.2f}",
                            f"{region.score:.2f}",
                            region.label,
                        ]
                        for region in vision.alert_regions
                    ],
                    ["Fotograma", "Tiempo", "Origen", "Tamaño", "Score", "Etiqueta"],
                )
            )
        for note in vision.notes:
            st.caption(note)

    with tabs[1]:
        st.table(
            _row_table(
                [
                    ["S_aud", _fmt(audio.s_aud), "voz sintética/clonada"],
                    ["lip_sync_score", _fmt(audio.lip_sync_score), "sincronía labial"],
                    ["audio_quality", _fmt(audio.audio_quality), "calidad analizable"],
                    ["habla detectada", str(audio.speech_detected), "VAD"],
                    ["backend", audio.backend.value, "modelo/mock/heurística"],
                    ["lip_sync backend", audio.lip_sync_backend or "n/d", "método"],
                ],
                ["Señal", "Valor", "Interpretación"],
            )
        )
        if audio.anomalies:
            st.markdown("**Tramos anómalos**")
            st.table(
                _row_table(
                    [
                        [
                            f"{item.start:.2f}s",
                            f"{item.end:.2f}s",
                            item.reason,
                            f"{item.severity:.2f}",
                        ]
                        for item in audio.anomalies
                    ],
                    ["Inicio", "Fin", "Motivo", "Severidad"],
                )
            )
        for note in audio.notes:
            st.caption(note)

    with tabs[2]:
        st.markdown(
            f"**Idioma:** {text.language or 'n/d'} | **ASR:** {text.asr_backend or 'n/d'} | "
            f"**LLM/PLN:** {text.llm_backend or 'n/d'} | **Coherencia:** {_fmt(text.coherence_score)}"
        )
        if text.framing:
            st.markdown(f"**Encuadre:** {text.framing}")
        flags = [name for name, active in text.flags.items() if active]
        st.markdown(f"**Banderas semánticas:** {', '.join(flags) if flags else 'ninguna'}")
        if text.transcript.strip():
            st.markdown("**Transcripción**")
            st.code(text.transcript[:6000], language="text")
        if text.claims:
            st.markdown("**Afirmaciones verificables**")
            st.table(
                _row_table(
                    [
                        [
                            index,
                            claim.text[:300],
                            (
                                f"{claim.start:.1f}-{claim.end:.1f}s"
                                if claim.start is not None
                                else "n/d"
                            ),
                            str(claim.verifiable),
                        ]
                        for index, claim in enumerate(text.claims, start=1)
                    ],
                    ["#", "Afirmación", "Marcas", "Verificable"],
                )
            )
        for note in text.notes:
            st.caption(note)

    with tabs[3]:
        st.markdown(f"**Estado:** `{external.status.value}`")
        if external.queries:
            st.markdown("**Consultas:**")
            for query in external.queries:
                st.markdown(f"- {query}")
        if external.fact_check_hits:
            st.markdown("**Google Fact Check**")
            st.table(
                _row_table(
                    [
                        [
                            hit.claim_text[:180],
                            hit.rating or "s/d",
                            hit.publisher or "n/d",
                            hit.review_date or "n/d",
                            hit.url or "n/d",
                        ]
                        for hit in external.fact_check_hits
                    ],
                    ["Afirmación", "Calificación", "Publicador", "Fecha", "URL"],
                )
            )
        if external.wikipedia_hits:
            st.markdown("**Wikipedia (apoyo documental)**")
            st.table(
                _row_table(
                    [
                        [
                            hit.title,
                            hit.query or "",
                            (hit.snippet or "")[:220],
                            hit.url or "n/d",
                        ]
                        for hit in external.wikipedia_hits
                    ],
                    ["Título", "Consulta", "Extracto", "URL"],
                )
            )
        for note in external.notes:
            st.caption(note)

    with tabs[4]:
        st.json(dossier.config.model_dump(mode="json"))
        st.markdown("**Tiempos (ms)**")
        st.json(dossier.timings.model_dump(mode="json"))


def _render_downloads(dossier: Dossier, outputs: dict[str, Path]) -> None:
    key = f"{dossier.mode.value}-{dossier.id}"
    cols = st.columns(3)
    cols[0].download_button(
        "Descargar JSON",
        data=dossier_to_json(dossier),
        file_name=f"{dossier.id}.json",
        mime="application/json",
        key=f"json-{key}",
    )
    cols[1].download_button(
        "Descargar Markdown",
        data=dossier_to_markdown(dossier),
        file_name=f"{dossier.id}.md",
        mime="text/markdown",
        key=f"md-{key}",
    )
    cols[2].download_button(
        "Descargar HTML",
        data=dossier_to_html(dossier),
        file_name=f"{dossier.id}.html",
        mime="text/html",
        key=f"html-{key}",
    )
    if outputs:
        st.caption("Guardado en: " + ", ".join(str(path) for path in outputs.values()))


def _render_result(
    dossier: Dossier,
    outputs: dict[str, Path],
) -> None:
    _render_summary(dossier)
    _render_downloads(dossier, outputs)
    with st.expander("Ver evidencia de agentes", expanded=False):
        _render_evidence(dossier)
    with st.expander("JSON completo", expanded=False):
        st.json(dossier.model_dump(mode="json"))


def _threshold_controls(base: Settings) -> dict[str, Any]:
    st.sidebar.header("Umbrales del motor R0-R7")
    tau_medio = st.sidebar.slider(
        "TAU_MEDIO", 0.05, 0.95, float(base.tau_medio), 0.01
    )
    tau_alto = st.sidebar.slider(
        "TAU_ALTO", 0.05, 0.99, float(base.tau_alto), 0.01
    )
    min_face = st.sidebar.slider(
        "MIN_FACE_COVERAGE", 0.0, 1.0, float(base.min_face_coverage), 0.01
    )
    min_audio = st.sidebar.slider(
        "MIN_AUDIO_QUALITY", 0.0, 1.0, float(base.min_audio_quality), 0.01
    )
    lip_sync = st.sidebar.slider(
        "LIP_SYNC_THRESHOLD", 0.0, 1.0, float(base.lip_sync_threshold), 0.01
    )
    confidence_low = st.sidebar.slider(
        "CONFIDENCE_LOW_THRESHOLD", 0.0, 1.0, float(base.confidence_low_threshold), 0.01
    )
    confidence_high = st.sidebar.slider(
        "CONFIDENCE_HIGH_THRESHOLD", 0.0, 1.0, float(base.confidence_high_threshold), 0.01
    )
    return {
        "tau_medio": tau_medio,
        "tau_alto": tau_alto,
        "min_face_coverage": min_face,
        "min_audio_quality": min_audio,
        "lip_sync_threshold": lip_sync,
        "confidence_low_threshold": confidence_low,
        "confidence_high_threshold": confidence_high,
    }


def _execution_controls(base: Settings) -> dict[str, Any]:
    st.sidebar.header("Ejecución")
    use_mock = st.sidebar.toggle(
        "USE_MOCK_MODELS (sin descargar pesos)",
        value=bool(base.use_mock_models),
        help="Los expedientes mock se marcan y fuerzan revisión humana.",
    )
    device = st.sidebar.selectbox(
        "DEVICE",
        options=["auto", "cuda", "mps", "cpu"],
        index=["auto", "cuda", "mps", "cpu"].index(base.device),
    )
    external = st.sidebar.toggle(
        "Verificación externa",
        value=bool(base.enable_external_factcheck),
        help="Google Fact Check y Wikipedia (requiere red y, opcionalmente, API key).",
    )
    with st.sidebar.expander("Preprocesamiento y modelos"):
        sample_fps = st.slider("SAMPLE_FPS", 0.25, 5.0, float(base.sample_fps), 0.25)
        max_frames = st.slider("MAX_FRAMES", 8, 300, int(base.max_frames), 4)
        vision_frames = st.slider("VISION_MAX_FRAMES", 1, 32, int(base.vision_max_frames), 1)
        max_claims = st.slider("MAX_CLAIMS", 1, 5, int(base.max_claims), 1)
        whisper_model = st.text_input("WHISPER_MODEL", value=base.whisper_model)
        llm_model = st.text_input("LLM_MODEL", value=base.llm_model)
    return {
        "use_mock_models": use_mock,
        "device": device,
        "enable_external_factcheck": external,
        "sample_fps": sample_fps,
        "max_frames": max_frames,
        "vision_max_frames": vision_frames,
        "max_claims": max_claims,
        "whisper_model": whisper_model,
        "llm_model": llm_model,
    }


def main() -> None:
    st.set_page_config(
        page_title="Clasificador de desinformación audiovisual",
        page_icon="🔎",
        layout="wide",
    )
    st.title("Clasificador de desinformación audiovisual")
    st.caption(
        "Matriz de First Draft + hibridación tecnológica. Compara la matriz original "
        "(As-Is) con la versión optimizada (To-Be) sobre el mismo video."
    )

    try:
        base = get_settings()
    except Exception as exc:  # noqa: BLE001
        st.error(f"No se pudo cargar la configuración: {type(exc).__name__}: {exc}")
        st.stop()
        return

    thresholds = _threshold_controls(base)
    execution = _execution_controls(base)

    st.sidebar.header("Comparación")
    compare_both = st.sidebar.checkbox("Comparar As-Is vs To-Be", value=True)
    single_mode = None
    if not compare_both:
        single_mode = st.sidebar.radio(
            "Modo", options=[Mode.AS_IS.value, Mode.TO_BE.value], horizontal=True
        )

    if thresholds["tau_medio"] >= thresholds["tau_alto"]:
        st.sidebar.error("TAU_MEDIO debe ser menor que TAU_ALTO.")
        st.stop()
    if thresholds["confidence_low_threshold"] > thresholds["confidence_high_threshold"]:
        st.sidebar.error("CONFIDENCE_LOW_THRESHOLD no puede superar a CONFIDENCE_HIGH_THRESHOLD.")
        st.stop()

    left, right = st.columns([1.1, 1])
    with left:
        uploaded = st.file_uploader(
            "Sube un video",
            type=["mp4", "mkv", "avi", "mov", "webm", "m4v", "mpg", "mpeg", "wmv", "flv", "ts"],
            help="El archivo se guarda en UPLOADS_DIR para trazabilidad.",
        )
    with right:
        existing_path = st.text_input(
            "o usa una ruta local existente",
            placeholder=r"data\samples\video.mp4",
        )
    analyze_clicked = st.button("Analizar", type="primary", use_container_width=True)

    if analyze_clicked:
        if uploaded is None and not existing_path.strip():
            st.warning("Sube un video o indica una ruta local.")
            st.stop()
            return

        values = {**thresholds, **execution}
        try:
            settings = _make_settings(base, values)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Configuración inválida: {type(exc).__name__}: {exc}")
            st.stop()
            return
        settings.ensure_directories()

        if uploaded is not None:
            video_path = _save_upload(uploaded, settings)
        else:
            video_path = Path(existing_path.strip()).expanduser()
            if not video_path.is_absolute():
                video_path = (Path.cwd() / video_path).resolve()

        if not video_path.exists():
            st.error(f"No existe el video: {video_path}")
            st.stop()
            return

        modes = [Mode.AS_IS, Mode.TO_BE] if compare_both else [Mode(single_mode)]
        with st.spinner("Ejecutando agentes y motor de reglas..."):
            try:
                orchestrator = Orchestrator(settings)
                results = orchestrator.analyze(str(video_path), modes)
                dossiers = [build_dossier(results[mode], settings) for mode in modes]
                export_dir = settings.output_dir / "ui" / utc_now().strftime("%Y%m%d_%H%M%S")
                outputs_by_mode = {
                    dossier.mode: write_dossier(dossier, export_dir) for dossier in dossiers
                }
            except Exception as exc:  # noqa: BLE001
                st.error(f"El análisis falló: {type(exc).__name__}: {exc}")
                with st.expander("Detalle técnico"):
                    st.exception(exc)
                st.stop()
                return

        first = dossiers[0]
        st.success("Análisis completado.")
        meta_cols = st.columns(4)
        meta_cols[0].metric("Video", first.video.filename)
        meta_cols[1].metric("Duración", human_duration(first.video.duration_seconds))
        meta_cols[2].metric("Resolución", first.video.resolution or "n/d")
        meta_cols[3].metric("SHA-256", first.video.sha256[:16] + "...")
        st.caption(f"Ruta analizada: {video_path}")

        if compare_both and len(dossiers) == 2:
            as_is, to_be = dossiers
            if as_is.category == to_be.category:
                st.info(
                    "Ambos modos coinciden en la categoría. To-Be añade la lectura de "
                    "hibridación tecnológica y sus restricciones de compatibilidad."
                )
            else:
                st.warning(
                    "Los modos divergen en la categoría. Es el comportamiento esperado "
                    "cuando To-Be detecta una hibridación incompatible con la categoría "
                    "clásica asignada por As-Is."
                )
            if _was_adjusted(to_be):
                st.caption("To-Be aplicó una restricción taxonómica sobre la categoría candidata.")

        columns = st.columns(len(dossiers))
        for column, dossier in zip(columns, dossiers, strict=False):
            with column:
                _render_result(dossier, outputs_by_mode[dossier.mode])

        if compare_both and len(dossiers) == 2:
            st.divider()
            st.subheader("Comparación directa")
            as_is, to_be = dossiers
            comparison = [
                ["Categoría", as_is.category_label, to_be.category_label],
                [
                    "Confianza",
                    f"{as_is.confidence:.3f}",
                    f"{to_be.confidence:.3f}",
                ],
                ["Regla", as_is.rule_id.value, to_be.rule_id.value],
                [
                    "Hibridación",
                    "no aplica",
                    to_be.hybridization.value if to_be.hybridization else "n/d",
                ],
                [
                    "Revisión humana",
                    "sí" if as_is.requires_human_review else "no",
                    "sí" if to_be.requires_human_review else "no",
                ],
            ]
            st.table(_row_table(comparison, ["Campo", "As-Is", "To-Be"]))
            st.caption(
                "La coincidencia o divergencia se documenta en cada expediente; no se "
                "asume que una categoría sea verdadera por ausencia de evidencia externa."
            )

        with st.expander("Configuración efectiva del análisis"):
            st.json(
                {
                    "thresholds": settings.thresholds(),
                    "models": settings.models(),
                    "device": settings.device,
                    "resolved_device": settings.resolved_device,
                    "mock": settings.use_mock_models,
                    "fingerprint": settings.config_fingerprint(),
                    "outputs": {mode.value: str(path.parent) for mode, path in outputs_by_mode.items()},
                }
            )


def _was_adjusted(dossier: Dossier) -> bool:
    """La restriccion taxonomica se documenta en compatibility_notes."""

    return any("Restricción taxonómica" in note for note in dossier.compatibility_notes)


if __name__ == "__main__":
    main()
