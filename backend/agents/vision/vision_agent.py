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
        # Muestreo uniforme sobre toda la secuencia en lugar de tomar solo el prefijo
        frames = context.preprocess.frames
        max_frames = context.settings.vision_max_frames
        if len(frames) <= max_frames:
            artifacts = frames
        else:
            # Muestreo uniforme: espaciar los índices para cubrir toda la duración
            step = len(frames) / max_frames
            indices = [int(i * step) for i in range(max_frames)]
            artifacts = [frames[i] for i in indices]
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
        discovered = _discover_vision_checkpoints(context.settings)

        # Auto-conectar modelos presentes en models/vision/ si no hay config explicita.
        if not gen_model and "videomae" in discovered:
            gen_model = str(discovered["videomae"])

        gen_scores: list[tuple[str, float]] = []
        manip_scores: list[tuple[str, float]] = []
        model_errors: list[str] = []

        if manip_model or gen_model:
            try:
                if manip_model:
                    model_man = _classify_images(
                        [item[0].path for item in loaded], manip_model, context
                    )
                    manip_scores.append((f"manip_model:{manip_model}", float(model_man)))
                else:
                    heuristic_parts.append("S_man heuristico")
                if gen_model:
                    model_gen, gen_note = _classify_video(gen_model, context, loaded)
                    gen_scores.append((f"VideoMAE:{gen_model}", float(model_gen)))
                    if gen_note:
                        model_notes.append(gen_note)
                else:
                    heuristic_parts.append("S_gen heuristico")
            except Exception as exc:  # noqa: BLE001
                message = (
                    f"Fallo al cargar/ejecutar modelos visuales ({type(exc).__name__}: {exc})."
                )
                if not context.settings.allow_heuristic_fallback:
                    raise RuntimeError(message) from exc
                warnings.append(message + " Se usa la linea base heuristica.")
                heuristic_parts.extend(["S_man heuristico", "S_gen heuristico"])

        # Modelos forenses adicionales (Xception/Effort/LipForensics) desde models/.
        # Se ejecutan secuencialmente para no agotar la VRAM de 4 GB.
        # Modelos extra en CPU para no competir con VideoMAE por la VRAM de 4 GB.
        extra_device = "cpu"
        if "xception" in discovered:
            try:
                xs = _score_xception_frames(loaded, discovered["xception"], extra_device)
                manip_scores.append(("Xception", xs))
                model_notes.append(f"S_man por Xception ({discovered['xception'].name}): {xs:.4f}.")
            except Exception as exc:  # noqa: BLE001
                model_errors.append(f"Xception ({type(exc).__name__}: {exc})")

        if "effort" in discovered:
            try:
                es = _score_effort_frames(loaded, discovered["effort"], extra_device)
                gen_scores.append(("Effort", es))
                model_notes.append(f"S_gen por Effort ({discovered['effort'].name}): {es:.4f}.")
            except Exception as exc:  # noqa: BLE001
                model_errors.append(f"Effort ({type(exc).__name__}: {exc})")

        if "lipforensics" in discovered:
            try:
                ls = _score_lipforensics(context, loaded, discovered["lipforensics"], extra_device)
                if ls is None:
                    model_notes.append("LipForensics: sin suficientes recortes de boca; no aporta score.")
                else:
                    manip_scores.append(("LipForensics", ls))
                    model_notes.append(f"Score LipForensics: {ls:.4f}.")
            except Exception as exc:  # noqa: BLE001
                model_errors.append(f"LipForensics ({type(exc).__name__}: {exc})")

        if model_errors:
            warnings.append(
                "Modelos visuales adicionales con error (se ignoran): " + "; ".join(model_errors)
            )

        if manip_scores:
            s_man = max(score for _, score in manip_scores)
            models_used.extend(name for name, _ in manip_scores)
            if len(manip_scores) > 1:
                model_notes.append(
                    "S_man fusionado por maximo: "
                    + ", ".join(f"{n}={v:.4f}" for n, v in manip_scores)
                    + f" -> {s_man:.4f}."
                )
        else:
            if face_coverage > 0:
                heuristic_parts.append("S_man heuristico")
            # s_man ya es heuristico

        if gen_scores:
            s_gen = max(score for _, score in gen_scores)
            models_used.extend(name for name, _ in gen_scores)
            if len(gen_scores) > 1:
                model_notes.append(
                    "S_gen fusionado por maximo: "
                    + ", ".join(f"{n}={v:.4f}" for n, v in gen_scores)
                    + f" -> {s_gen:.4f}."
                )
        else:
            heuristic_parts.append("S_gen heuristico")

        if models_used:
            backend = ModelBackend.TRANSFORMERS
        else:
            heuristic_parts.extend(["S_man heuristico", "S_gen heuristico"])

        scene_is_static_generated = bool(
            static_scene and s_gen is not None and s_gen >= context.settings.tau_medio
        )
        # ``real_scene`` solo se afirma cuando un modelo forense real produjo
        # S_gen. En modo heuristico queda en None: un S_gen bajo no demuestra
        # autenticidad (podria ser un generador fuera de distribucion).
        # Se usa TAU_GEN_ALTO (no TAU_MEDIO) para no marcar como "no real" la
        # zona gris de generacion; la organicidad estricta la decide R6 con
        # S_gen < TAU_MEDIO.
        real_backend = backend == ModelBackend.TRANSFORMERS and bool(models_used)
        real_scene = (
            s_gen < context.settings.tau_gen_alto and not scene_is_static_generated
            if real_backend and s_gen is not None
            else None
        )
        # Solo anular S_man por falta de caras cuando no hay detector forense real.
        if face_coverage <= 0 and not any(
            name.startswith(("Xception", "LipForensics", "manip_model:"))
            for name, _ in manip_scores
        ):
            # mantener score heuristico global solo si algun modelo real corrio; si no, 0.
            if not manip_scores:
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
                "real_scene indica ausencia de evidencia fuerte de generacion "
                "(S_gen < TAU_GEN_ALTO), no prueba de autenticidad."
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
        manip_model_name = manip_model or None
        if manip_scores:
            manip_model_name = ", ".join(name for name, _ in manip_scores)
        gen_model_name = gen_model or None
        if gen_scores:
            gen_model_name = ", ".join(name for name, _ in gen_scores)

        # Registrar timestamps reales de los fotogramas procesados
        frame_timestamps = [artifact.timestamp for artifact, _ in loaded]

        return (
            VisionEvidence(
                s_man=round(clamp(s_man), 4) if s_man is not None else None,
                s_gen=round(clamp(s_gen), 4) if s_gen is not None else None,
                face_coverage=round(clamp(face_coverage), 4),
                real_scene=real_scene,
                scene_is_static_generated=scene_is_static_generated,
                alert_regions=regions,
                backend=backend,
                model_manip=manip_model_name,
                model_gen=gen_model_name,
                frames_analyzed=len(loaded),
                frame_timestamps=frame_timestamps,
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


def _discover_vision_checkpoints(settings: Any) -> dict[str, Path]:
    found: dict[str, Path] = {}
    candidates = {
        "xception": [Path(settings.models_dir) / "vision" / "xception" / "checkpoint.pth"],
        "effort": [Path(settings.models_dir) / "vision" / "effort" / "effort_clip_L14_trainOn_FaceForensic.pth"],
        "lipforensics": [Path(settings.models_dir) / "vision" / "lipforensics" / "lipforensics_ff.pth"],
        "videomae": [Path(settings.models_dir) / "vision" / "videomae"],
    }
    for name, paths in candidates.items():
        for path in paths:
            if path.exists():
                found[name] = path
                break
    return found


def _classify_images(paths: list[str], model_id: str, context: AgentContext) -> float:
    from transformers import pipeline  # importacion diferida

    device = 0 if context.settings.resolved_device == "cuda" else -1
    classifier = pipeline("image-classification", model=model_id, device=device)
    scores: list[float] = []
    for image_path in paths:
        result = classifier(image_path)
        scores.append(_positive_probability(result))
    return round(float(np.mean(scores)) if scores else 0.5, 4)


def _score_xception_frames(loaded: list[tuple[Any, np.ndarray]], checkpoint: Path, device: str) -> float:
    import torch
    import cv2
    from agents.vision.xception_net import Xception
    from core.gpu import GPU_LOCK

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    dev = torch.device(device)
    with GPU_LOCK:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model = Xception(num_classes=2)
        model.load_state_dict(state, strict=True)
        model.to(dev).eval()
        scores: list[float] = []
        with torch.no_grad():
            for _, frame in loaded:
                rgb = cv2.cvtColor(cv2.resize(frame, (299, 299)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                x = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(dev)
                prob = torch.softmax(model(x).float(), dim=1)[0, 1].item()
                scores.append(float(clamp(prob)))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def _score_effort_frames(loaded: list[tuple[Any, np.ndarray]], checkpoint: Path, device: str) -> float:
    import torch
    import cv2
    from agents.vision.effort_net import EffortModel
    from core.gpu import GPU_LOCK

    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    dev = torch.device(device)
    with GPU_LOCK:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = {k[len("module."):]: v for k, v in ckpt.items() if k.startswith("module.")}
        if not state and isinstance(ckpt, dict):
            state = ckpt
        model = EffortModel(r=1024 - 1, device=None)
        model.load_state_dict(state, strict=False)
        model.to(dev).eval()
        scores: list[float] = []
        with torch.no_grad():
            for _, frame in loaded:
                rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                x = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(dev)
                prob = torch.softmax(model(x).float(), dim=1)[0, 1].item()
                scores.append(float(clamp(prob)))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def _score_lipforensics(context: AgentContext, loaded: list[tuple[Any, np.ndarray]], checkpoint: Path, device: str) -> float | None:
    """Score LipForensics; devuelve None si no hay caras/boca suficientes."""
    import torch
    import cv2
    from agents.vision.lipforensics_net import Lipreading
    from core.gpu import GPU_LOCK

    # extraer recortes de boca (aprox. tercio inferior del rostro detectado)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None
    mouth_crops: list[np.ndarray] = []
    for _, frame in loaded:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        mouth_y = y + int(h * 0.55)
        mouth_h = int(h * 0.35)
        mouth_x = x + int(w * 0.15)
        mouth_w = int(w * 0.70)
        h_img, w_img = frame.shape[:2]
        mouth_x = max(0, min(mouth_x, w_img - 1))
        mouth_y = max(0, min(mouth_y, h_img - 1))
        mouth_w = min(mouth_w, w_img - mouth_x)
        mouth_h = min(mouth_h, h_img - mouth_y)
        if mouth_w <= 0 or mouth_h <= 0:
            continue
        mouth = frame[mouth_y:mouth_y + mouth_h, mouth_x:mouth_x + mouth_w]
        gray_mouth = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)
        mouth_crops.append(cv2.resize(gray_mouth, (88, 88)))
    if len(mouth_crops) < 5:
        return None

    # normalizacion LipForensics
    crops = [((c.astype(np.float32) / 255.0) - 0.421) / 0.165 for c in mouth_crops]
    # usar clips de 25 frames
    clip_len = min(25, len(crops))
    stride = max(1, clip_len // 2)
    dev = torch.device(device)
    with GPU_LOCK:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model = Lipreading(num_classes=1)
        model.load_state_dict(state, strict=True)
        model.to(dev).eval()
        clip_scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(crops) - clip_len + 1, stride):
                clip = np.stack(crops[start:start + clip_len], axis=0)
                arr = clip.reshape(1, 1, clip_len, 88, 88)
                tensor = torch.from_numpy(arr).to(dev)
                logit = model(tensor, lengths=[clip_len])
                prob = torch.sigmoid(logit.float()).item()
                clip_scores.append(float(clamp(prob)))
        if not clip_scores:
            clip = np.stack(crops[:clip_len], axis=0)
            arr = clip.reshape(1, 1, clip_len, 88, 88)
            tensor = torch.from_numpy(arr).to(dev)
            with torch.no_grad():
                prob = torch.sigmoid(model(tensor, lengths=[clip_len]).float()).item()
            clip_scores.append(float(clamp(prob)))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return round(float(np.mean(clip_scores)), 4)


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
