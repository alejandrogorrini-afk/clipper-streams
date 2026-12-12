"""Comprobación de lo que necesita Clipper. La usan `clipper doctor` y la app."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


@dataclass
class Check:
    label: str
    ok: bool
    hint: str = ""
    required: bool = True  # False = mejora opcional; sin ella igual se generan clips


def _which(cmd: str) -> bool:
    return bool(shutil.which(cmd) or Path(cmd).is_file())


def run_checks(s: Settings) -> list[Check]:
    from . import transcribe
    from .llm import ollama_available

    out: list[Check] = []
    ff = _which(s.ffmpeg_bin)
    out.append(Check("ffmpeg", ff, "Instálalo: ver docs/INSTALAR.md"))
    if ff:
        try:
            filters = subprocess.run([s.ffmpeg_bin, "-hide_banner", "-filters"], capture_output=True,
                                     text=True, errors="replace", timeout=30).stdout
        except Exception:  # noqa: BLE001
            filters = ""
        out.append(Check("ffmpeg con subtítulos (libass)", " ass " in filters,
                         "Tu ffmpeg no trae libass. Mac: brew install ffmpeg-full (ver docs/INSTALAR.md)"))
    out.append(Check("ffprobe", _which(s.ffprobe_bin), "Viene con ffmpeg"))

    wc, fw = transcribe.whisper_cpp_ready(s), transcribe.faster_whisper_ready()
    if s.whisper_backend == "whispercpp":
        out.append(Check("Transcripción: whisper.cpp + modelo", wc,
                         "Instala whisper-cli y ejecuta `clipper setup`"))
    elif s.whisper_backend == "fasterwhisper":
        out.append(Check("Transcripción: faster-whisper", fw, "uv sync"))
    elif s.whisper_backend == "auto":
        label = "whisper.cpp (rápido)" if wc else "faster-whisper (CPU)" if fw else "ninguno"
        out.append(Check(f"Transcripción: {label}", wc or fw, "uv sync"))

    out.append(Check("Fuentes de subtítulos", (s.fonts_dir / "Montserrat-SemiBold.ttf").exists(),
                     "clipper setup"))
    out.append(Check("Detector de caras (cámara automática)",
                     (s.models_dir / "face_detection_yunet_2023mar.onnx").exists(), "clipper setup"))
    out.append(Check("Reconocimiento de caras (varias cámaras)",
                     (s.models_dir / "face_recognition_sface_2021dec.onnx").exists(), "clipper setup",
                     required=False))
    llm_ok = s.llm_enabled and ollama_available(s)
    out.append(Check(f"IA local: Ollama con {s.ollama_model}", llm_ok,
                     f"Instala Ollama y ejecuta: ollama pull {s.ollama_model}. Sin esto los clips salen "
                     "sin título ni gancho y se eligen peor", required=False))
    out.append(Check("deno (necesario para YouTube)", _which("deno"),
                     "Instala deno (ver docs/INSTALAR.md)", required=False))
    return out


def ready(checks: list[Check]) -> bool:
    return all(c.ok for c in checks if c.required)
