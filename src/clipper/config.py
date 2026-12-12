"""Configuración global (variables de entorno / archivo .env)."""

from __future__ import annotations

import os
import platform
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_prefix="CLIPPER_", extra="ignore"
    )

    # --- Rutas ---
    work_dir: Path = ROOT / "work"
    # Carpeta donde quedan los clips (puede ser una carpeta sincronizada con Drive/Dropbox)
    output_dir: Path = ROOT / "output"
    fonts_dir: Path = ROOT / "assets" / "fonts"
    models_dir: Path = ROOT / "models"
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # --- Descarga ---
    cookies_file: Path | None = None  # cookies.txt (VODs de solo-subs, YouTube con bloqueo)
    cookies_from_browser: str | None = None  # p.ej. "firefox", "chrome"
    max_height: int = 1080

    # --- Detección de candidatos ---
    candidates_factor: float = 4.0  # candidatos = n_clips * factor (más opciones para elegir)
    candidates_per_hour: float = 4.0  # ...o 4 por hora de VOD, lo que sea mayor
    max_candidates: int = 40  # tope (cada candidato = 1 transcripción + 1 llamada al LLM)
    # n_clips = auto: se entregan TODOS los momentos que pasan el umbral (no una cantidad fija).
    # Calibrado con VODs reales de 3 a 11 h (entre 1 y 15 clips por VOD).
    auto_min_score: float = 0.62  # puntaje combinado (curation.json)
    auto_min_laugh: float = 5.0  # pico de risas del chat, en múltiplos del promedio del stream
    auto_max_dead: float = 0.25  # fracción máxima de aire muerto
    auto_min_clips: int = 2  # siempre se entregan al menos estos (los mejores, aunque no pasen)
    auto_clips_per_hour: float = 2.0  # tope: 2 por hora de VOD...
    auto_max_clips: int = 20  # ...y nunca más de esto
    min_gap_s: float = 20.0  # separación mínima entre clips
    # Directos en curso (live.py): se procesa lo emitido hasta ese momento; pegar el link otra vez
    # más tarde procesa solo lo nuevo, sin repetir clips.
    live_follow_min: int = 60

    # --- Twitch (opcional: clips de viewers vía API Helix) ---
    twitch_client_id: str | None = None
    twitch_client_secret: str | None = None

    # --- Transcripción ---
    whisper_backend: Literal["auto", "whispercpp", "fasterwhisper", "none"] = "auto"
    whisper_cpp_bin: str = "whisper-cli"
    whisper_model_path: Path = ROOT / "models" / "ggml-large-v3-turbo.bin"
    # VAD desactivado por defecto: en whisper.cpp 1.9.x los tiempos por token NO se
    # reajustan con --vad (solo los de segmento) y los subtítulos quedan desfasados.
    whisper_vad_model_path: Path | None = None
    faster_whisper_model: str = "large-v3-turbo"
    whisper_threads: int = max(2, min(8, (os.cpu_count() or 4) - 1))

    # --- LLM (Ollama) ---
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout_s: float = 300.0
    llm_enabled: bool = True

    # --- Render ---
    encoder: Literal["auto", "amf", "videotoolbox", "x264", "nvenc"] = "auto"
    video_bitrate: str = "10M"
    out_width: int = 1080
    out_height: int = 1920
    caption_font: str = "Montserrat ExtraBold"
    caption_words_per_chunk: int = 3
    chat_font: str = "Montserrat SemiBold"
    chat_font_size: int = 46
    chat_max_msgs_per_s: float = 3.0  # en picos de hype se muestra una muestra legible
    # Emotes del chat como imagen: el panel se dibuja con Pillow en vez de ASS (experimental).
    chat_emotes: bool = False

    # --- Housekeeping ---
    keep_work_files: bool = False  # borrar audio/vídeo intermedio al terminar

    @property
    def is_windows(self) -> bool:
        return platform.system() == "Windows"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.work_dir.mkdir(parents=True, exist_ok=True)
    s.output_dir.mkdir(parents=True, exist_ok=True)
    return s
