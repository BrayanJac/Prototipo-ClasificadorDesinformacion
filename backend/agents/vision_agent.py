"""Agente de vision forense.

Modelos objetivo (configurables):
- manipulacion facial localizada (EfficientNet-B4 / XceptionNet / ViT deepfake).
- generacion visual global (Swin / ViT / detectores GAN-difusion).

Si los pesos no estan configurados o fallan, se calcula una linea base
heuristicamente y el agente se marca ``degraded``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import AgentContext, BaseAgent
from core.schemas import AgentStatus, AlertRegion, ModelBackend, VisionEvidence
from core.utils import clamp

_POSITIVE_TOKENS = (
    "fake",
    "deepfake",
    "deep fake",
    "manip",
    "synthetic",
    "generated",
    "artificial",
    "spoof",
    "diffusion",
    "gan",
    "ai",
)
_REAL_TOKENS = ("real", "authentic", "genuine", "natural", "human", "original")


class VisionAgent(BaseAgent):
    name = "vision"

    def fallback(self) -> VisionEvidence:
        return VisionEvidence(backend=ModelBackend.NONE, notes=["Agente de vision sin evidencia."])

    def _run(
        self, context: AgentContext
    ) -> tuple[VisionEvidence, AgentStatus, list[str], str | None]:
        if not context.preprocess.frames:
            return (
                VisionEvidence(
                    backend=ModelBackend.NONE,
                    notes=["No hay fotogramas preprocesados; no se pudo evaluar la imagen."],
                ),
                AgentStatus.DEGRADED,
                ["Sin fotogramas para el agente de vision."],
                None,
            )

        heuristic, status, warnings = self._analyze(context)
        return heuristic, status, warnings, None

    # ---------------------------------------------------------------- real
    def _analyze(
        self, context: AgentContext
    ) -> tuple[VisionEvidence, AgentStatus, list[str]]:
        try:
            import cv2
        except Exception as exc:  # noqa: BLE001 - ABI rota de OpenCV/NumPy
            raise RuntimeError(
                f"OpenCV no esta disponible para el analisis visual "
                f"({type(exc).__name__}: {exc})"
            ) from exc

        warnings: list[str] = []
        artifacts = context.preprocess.frames[: context.settings.vision_max_frames]
        loaded: list[tuple[Any, np.ndarray]] = []
        for artifact in artifacts:
            if not Path(artifact.path).exists():
                continue
            image = cv2.imread(artifact.path)
            if image is not None:
                loaded.append((artifact, image))
        if not loaded:
            return (
                VisionEvidence(backend=ModelBackend.NONE, notes=["Fotogramas ilegibles."]),
                AgentStatus.DEGRADED,
                ["No se pudieron leer los fotogramas para vision."],
            )

        face_coverage, face_boxes = _face_coverage(cv2, loaded)
        stats = [_frame_stats(cv2, image) for _, image in loaded]
        s_gen_heuristic = float(np.mean([item["s_gen"] for item in stats]))
        s_man_heuristic, man_samples = _heuristic_manipulation(
            cv2, loaded, face_boxes, face_coverage
        )
        static_scene = _is_static_scene(cv2, loaded, context)
        regions = _heuristic_regions(
            cv2,
            loaded,
            grid=context.settings.xai_grid,
            label="visual_anomaly",
        )

        s_gen = s_gen_heuristic
        s_man = s_man_heuristic if face_coverage > 0 else 0.0
        backend = ModelBackend.HEURISTIC
        models_used: list[str] = []
        heuristic_parts: list[str] = []
        model_notes: list[str] = []

        manip_model = (context.settings.vision_manip_model or "").strip()
        gen_model = (context.settings.vision_gen_model or "").strip()
        if manip_model or gen_model:
            try:
                if manip_model:
                    model_man = _classify_images(
                        [item[0].path for item in loaded], manip_model, context
                    )
                    s_man = model_man
                    models_used.append(manip_model)
                else:
                    heuristic_parts.append("S_man heurístico")
                if gen_model:
                    model_gen, gen_note = _classify_video(
                        gen_model, context, loaded
                    )
                    s_gen = model_gen
                    models_used.append(gen_model)
                    if gen_note:
                        model_notes.append(gen_note)
                else:
                    heuristic_parts.append("S_gen heurístico")
                if models_used:
                    backend = ModelBackend.TRANSFORMERS
            except Exception as exc:  # noqa: BLE001
                message = (
                    f"Fallo al cargar/ejecutar modelos visuales ({type(exc).__name__}: {exc})."
                )
                if not context.settings.allow_heuristic_fallback:
                    raise RuntimeError(message) from exc
                warnings.append(message + " Se usa la línea base heurística.")
                heuristic_parts.extend(["S_man heurístico", "S_gen heurístico"])
                backend = ModelBackend.HEURISTIC
        else:
            heuristic_parts.extend(["S_man heurístico", "S_gen heurístico"])
            warnings.append(
                "VISION_MANIP_MODEL/VISION_GEN_MODEL no configurados; "
                "se usa línea base heurística (no validada como detector forense)."
            )

        scene_is_static_generated = bool(
            static_scene and s_gen is not None and s_gen >= context.settings.tau_medio
        )
        # ``real_scene`` solo se afirma cuando un modelo forense real produjo
        # S_gen. En modo heuristico queda en None: un S_gen bajo no demuestra
        # autenticidad (podria ser un generador fuera de distribucion).
        real_backend = backend == ModelBackend.TRANSFORMERS and bool(models_used)
        real_scene = (
            s_gen < context.settings.tau_medio and not scene_is_static_generated
            if real_backend and s_gen is not None
            else None
        )
        if face_coverage <= 0:
            s_man = 0.0

        notes = [
            "Cobertura facial = proporción de fotogramas muestreados con rostro detectable."
        ]
        if models_used:
            notes.append("Modelos visuales: " + ", ".join(models_used) + ".")
        notes.extend(model_notes)
        if heuristic_parts:
            notes.append("Componentes heurísticos: " + ", ".join(sorted(set(heuristic_parts))) + ".")
        if real_scene is not None:
            notes.append(
                "real_scene se deriva de S_gen < TAU_MEDIO: indica ausencia de "
                "evidencia de generacion, no prueba de autenticidad."
            )
        if man_samples:
            notes.append(
                f"Inconsistencia facial media por fotograma: {np.mean(man_samples):.3f}."
            )

        status = AgentStatus.OK if backend == ModelBackend.TRANSFORMERS and models_used else AgentStatus.DEGRADED
        if heuristic_parts and backend == ModelBackend.HEURISTIC:
            warnings.append(
                "Resultado visual degradado: la heurística no sustituye a un modelo "
                "forense entrenado."
            )
        return (
            VisionEvidence(
                s_man=round(clamp(s_man), 4) if s_man is not None else None,
                s_gen=round(clamp(s_gen), 4) if s_gen is not None else None,
                face_coverage=round(clamp(face_coverage), 4),
                real_scene=real_scene,
                scene_is_static_generated=scene_is_static_generated,
                alert_regions=regions,
                backend=backend,
                model_manip=manip_model or None,
                model_gen=gen_model or None,
                frames_analyzed=len(loaded),
                notes=notes,
            ),
            status,
            warnings,
        )


def _face_coverage(cv2: Any, loaded: list[tuple[Any, np.ndarray]]) -> tuple[float, list[Any]]:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    boxes: list[Any] = []
    if cascade.empty():
        return 0.0, boxes
    for _, image in loaded:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
        )
        if len(faces) > 0:
            boxes.append(max(faces, key=lambda item: int(item[2]) * int(item[3])))
        else:
            boxes.append(None)
    usable = sum(1 for box in boxes if box is not None)
    return usable / max(1, len(loaded)), boxes


def _frame_stats(cv2: Any, image: np.ndarray) -> dict[str, float]:
    height, width = image.shape[:2]
    max_side = max(height, width)
    if max_side > 512:
        scale = 512.0 / max_side
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    lap_variance = float(np.var(cv2.Laplacian(gray_f, cv2.CV_32F)))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray_f)))
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y_grid, x_grid = np.ogrid[:h, :w]
    radius = np.sqrt((y_grid - cy) ** 2 + (x_grid - cx) ** 2)
    low_mask = radius <= min(h, w) * 0.08
    high_energy = float(spectrum[~low_mask].sum())
    total_energy = float(spectrum.sum()) + 1e-6
    high_ratio = high_energy / total_energy

    blurred = cv2.GaussianBlur(gray_f, (0, 0), 1.2)
    noise_std = float(np.std(gray_f - blurred))

    b, g = image[:, :, 0].astype(np.float32), image[:, :, 1].astype(np.float32)
    if float(np.std(b)) > 1e-6 and float(np.std(g)) > 1e-6:
        color_corr = abs(float(np.corrcoef(b.ravel(), g.ravel())[0, 1]))
    else:
        color_corr = 1.0

    smoothness = 1.0 - clamp(high_ratio / 0.9)
    noise_suspicion = 1.0 - clamp(noise_std / 18.0)
    color_suspicion = clamp((color_corr - 0.5) / 0.5)
    raw_gen = 0.45 * smoothness + 0.35 * noise_suspicion + 0.2 * color_suspicion
    return {
        "lap_variance": lap_variance,
        "high_ratio": high_ratio,
        "noise_std": noise_std,
        "color_corr": color_corr,
        "s_gen": clamp(0.08 + 0.85 * raw_gen),
    }


def _heuristic_manipulation(
    cv2: Any,
    loaded: list[tuple[Any, np.ndarray]],
    boxes: list[Any],
    face_coverage: float,
) -> tuple[float, list[float]]:
    if face_coverage <= 0:
        return 0.0, []
    samples: list[float] = []
    for (_, image), box in zip(loaded, boxes):
        if box is None:
            continue
        x, y, w, h = (int(value) for value in box)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        face = gray[y : y + h, x : x + w]
        if face.size < 16:
            continue
        lap_face = float(np.var(cv2.Laplacian(face, cv2.CV_32F)))
        lap_frame = float(np.var(cv2.Laplacian(gray, cv2.CV_32F))) + 1e-6
        smooth_face = clamp(1.0 - (lap_face / (lap_frame + 1e-6)))

        face_noise = float(np.std(face - cv2.GaussianBlur(face, (0, 0), 1.2)))
        border = np.concatenate(
            [gray[:y, :].ravel(), gray[y + h :, :].ravel()]
        ) if y > 0 or y + h < gray.shape[0] else gray.ravel()
        if border.size:
            # GaussianBlur devuelve (N, 1); hay que comparar con otra matriz
            # (N, 1) y no con el vector (N,), o NumPy difunde a (N, N).
            border_col = border.reshape(-1, 1).astype(np.float32, copy=False)
            bg_noise = float(
                np.std(border_col - cv2.GaussianBlur(border_col, (0, 0), 1.2))
            )
        else:
            bg_noise = 0.0
        noise_ratio = abs(face_noise - bg_noise) / (face_noise + bg_noise + 1e-6)
        area_ratio = (w * h) / float(image.shape[0] * image.shape[1])
        raw = 0.55 * smooth_face + 0.30 * noise_ratio + 0.15 * clamp(1.0 - area_ratio * 8.0)
        samples.append(float(clamp(0.08 + 0.78 * raw)))
    return (float(np.mean(samples)) if samples else 0.0), samples


def _is_static_scene(cv2: Any, loaded: list[tuple[Any, np.ndarray]], context: AgentContext) -> bool:
    if len(loaded) < 3:
        return False
    timestamps = [artifact.timestamp for artifact, _ in loaded]
    if max(timestamps) - min(timestamps) < 2.0:
        return False
    previous = None
    diffs: list[float] = []
    for _, image in loaded:
        small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if previous is not None:
            diffs.append(float(np.mean(np.abs(gray - previous))))
        previous = gray
    return bool(diffs and float(np.median(diffs)) < 0.9)


def _heuristic_regions(
    cv2: Any,
    loaded: list[tuple[Any, np.ndarray]],
    grid: int,
    label: str,
) -> list[AlertRegion]:
    regions: list[AlertRegion] = []
    for artifact, image in loaded[:2]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        scores: list[tuple[float, int, int, int, int]] = []
        for row in range(grid):
            for col in range(grid):
                x0 = int(col * w / grid)
                x1 = int((col + 1) * w / grid)
                y0 = int(row * h / grid)
                y1 = int((row + 1) * h / grid)
                tile = gray[y0:y1, x0:x1]
                if tile.size == 0:
                    continue
                score = float(np.var(cv2.Laplacian(tile, cv2.CV_32F)))
                scores.append((score, x0, y0, x1 - x0, y1 - y0))
        if not scores:
            continue
        max_score = max(item[0] for item in scores) + 1e-6
        for score, x, y, width, height in sorted(scores, reverse=True)[:3]:
            normalized = clamp(score / max_score)
            if normalized < 0.45:
                continue
            regions.append(
                AlertRegion(
                    frame_index=artifact.index,
                    timestamp=artifact.timestamp,
                    x=round(x / w, 4),
                    y=round(y / h, 4),
                    width=round(width / w, 4),
                    height=round(height / h, 4),
                    score=round(normalized, 4),
                    label=label,
                )
            )
    return regions[:8]


def _positive_probability(predictions: Any) -> float:
    if isinstance(predictions, list) and predictions and isinstance(predictions[0], list):
        predictions = predictions[0]
    if not isinstance(predictions, list):
        return 0.5
    normalized = [
        (str(item.get("label", "")).lower(), float(item.get("score", 0.0)))
        for item in predictions
        if isinstance(item, dict)
    ]
    for label, score in normalized:
        if any(token in label for token in _POSITIVE_TOKENS):
            return clamp(score)
    for label, score in normalized:
        if any(token in label for token in _REAL_TOKENS):
            return clamp(1.0 - score)
    return 0.5


def _classify_images(paths: list[str], model_id: str, context: AgentContext) -> float:
    from transformers import pipeline  # importacion diferida

    device = 0 if context.settings.resolved_device == "cuda" else -1
    classifier = pipeline("image-classification", model=model_id, device=device)
    scores: list[float] = []
    for image_path in paths:
        result = classifier(image_path)
        scores.append(_positive_probability(result))
    return round(float(np.mean(scores)) if scores else 0.5, 4)


def _resolve_model_reference(model_id: str, settings: Any) -> Path:
    path = Path(model_id).expanduser()
    if not path.is_absolute():
        candidate = Path(settings.project_root) / path
        if candidate.exists() or path.suffix.lower() in {".pth", ".pt", ".bin"}:
            path = candidate
    return path


def _is_videomae_model(reference: Path | str, original_id: str) -> bool:
    path = Path(reference)
    if path.is_dir():
        config_path = path / "config.json"
        if config_path.exists():
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if str(payload.get("model_type", "")).lower() == "videomae":
                return True
            architectures = payload.get("architectures") or []
            if any("VideoMAE" in str(item) for item in architectures):
                return True
    return "videomae" in original_id.lower()


def _sample_frames_for_videomae(
    context: AgentContext,
    loaded: list[tuple[Any, np.ndarray]],
    num_frames: int = 16,
) -> tuple[list[np.ndarray], str]:
    """Muestrea ``num_frames`` uniformes del video original (o de los frames)."""

    import cv2

    frames: list[np.ndarray] = []
    source = "fotogramas preprocesados"
    video_path = Path(context.media.path) if context.media.path else None
    if video_path is not None and video_path.exists():
        capture = cv2.VideoCapture(str(video_path))
        if capture.isOpened():
            try:
                fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                duration = context.media.duration_seconds or (
                    count / fps if fps > 0 and count > 0 else 0.0
                )
                if duration and duration > 0:
                    timestamps = [
                        duration * (index + 0.5) / num_frames
                        for index in range(num_frames)
                    ]
                else:
                    step = 1.0 / max(1.0, fps or 1.0)
                    timestamps = [index * step for index in range(num_frames)]
                for timestamp in timestamps:
                    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        continue
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if frames:
                    source = "video original"
            finally:
                capture.release()

    if not frames and loaded:
        indices = np.linspace(0, len(loaded) - 1, num_frames)
        for index in indices:
            image = loaded[int(round(index))][1]
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if not frames:
        raise RuntimeError("No hay fotogramas para VideoMAE.")
    if len(frames) < num_frames:
        repeats = int(np.ceil(num_frames / len(frames)))
        frames = (frames * repeats)[:num_frames]
    return frames[:num_frames], source


def _classify_video(
    model_id: str,
    context: AgentContext,
    loaded: list[tuple[Any, np.ndarray]],
) -> tuple[float, str | None]:
    """S_gen con VideoMAE (16 frames) o con un clasificador de imagenes."""

    reference = _resolve_model_reference(model_id, context.settings)
    if not _is_videomae_model(reference, model_id):
        paths = [item[0].path for item in loaded]
        return _classify_images(paths, model_id, context), None

    import torch
    from transformers import (  # importacion diferida
        VideoMAEForVideoClassification,
        VideoMAEImageProcessor,
    )

    from core.gpu import GPU_LOCK

    model_source = str(reference) if reference.exists() else model_id
    frames, source = _sample_frames_for_videomae(context, loaded)
    device = torch.device(context.settings.resolved_device)

    with GPU_LOCK:
        processor = VideoMAEImageProcessor.from_pretrained(model_source)
        model = VideoMAEForVideoClassification.from_pretrained(model_source)
        model.to(device)
        model.eval()
        inputs = processor(frames, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        fake_index = int(model.config.label2id.get("fake", 1))
        probability = torch.softmax(logits.float(), dim=-1)[0, fake_index].item()
        del model, inputs, logits
        if device.type == "cuda":
            torch.cuda.empty_cache()

    note = (
        f"S_gen por VideoMAE ({len(frames)} fotogramas, fuente: {source})."
    )
    return round(float(clamp(probability)), 4), note
