"""Modelos de datos compartidos."""

from __future__ import annotations

import re
import uuid
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# facecam: "auto" | "ninguna" | preset de zona ("sup-izq"...) | "x,y,w,h" en % del frame
# chat:    "auto" (chat replay dibujado) | "no" | "x,y,w,h" (recortar el chat que se ve en pantalla)
Layout = Literal["auto", "cam-juego-chat", "facecam-split", "juego-chat", "blur-fit", "center-crop", "titulo-video"]
Language = Literal["auto", "es", "en"]  # auto = lo detecta Whisper al empezar
Platform = Literal["twitch", "youtube", "kick", "local", "other"]


class Status(str, Enum):
    PENDING = "Pendiente"
    PROCESSING = "Procesando"
    DONE = "Listo"
    ERROR = "Error"


def new_job_id() -> str:
    return uuid.uuid4().hex[:8]


def detect_platform(url: str) -> Platform:
    u = url.lower().strip()
    if not u.startswith(("http://", "https://")):
        from .ingest import local_path

        if u.startswith("file://") or local_path(url) is not None:
            return "local"
    if "twitch.tv" in u:
        return "twitch"
    if "youtube.com" in u or "youtu.be" in u:
        return "youtube"
    if "kick.com" in u:
        return "kick"
    return "other"


class JobSpec(BaseModel):
    """Lo que pide el usuario (un trabajo)."""

    job_id: str = Field(default_factory=new_job_id)
    url: str
    language: Language = "auto"
    n_clips: int = Field(default=0, ge=0, le=30)  # 0 = auto: según la calidad del contenido
    dur_min: float = Field(default=20, ge=5, le=180)
    dur_max: float = Field(default=60, ge=10, le=180)
    facecam: str = "auto"
    chat: str = "auto"
    layout: Layout = "auto"
    tema: str = "auto"  # juego/tema del stream (títulos y hashtags): auto = se deduce del VOD
    promo: str = "auto"  # barra del canal: auto | no | kick.com/xqc, twitch.tv/x, youtube.com/@x

    @field_validator("n_clips", mode="before")
    @classmethod
    def _n_clips(cls, v):
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
            return 0
        return v

    @property
    def auto_clips(self) -> bool:
        return self.n_clips == 0

    @field_validator("tema")
    @classmethod
    def _tema(cls, v: str) -> str:
        v = re.sub(r"\s+", " ", (v or "").strip())[:40]
        return "auto" if not v or v.lower() == "auto" else v

    @field_validator("promo")
    @classmethod
    def _promo(cls, v: str) -> str:
        from .promo import is_valid_spec

        v = (v or "auto").strip()
        if v.lower() in ("si", "sí", "yes", "auto"):
            return "auto"
        if v.lower() in ("no", "ninguna"):
            return "no"
        if not is_valid_spec(v):
            raise ValueError("promo debe ser auto, no o un link como kick.com/xqc, twitch.tv/xqc, youtube.com/@canal")
        return v

    @field_validator("facecam")
    @classmethod
    def _facecam(cls, v: str) -> str:
        from .facecam import is_valid_spec

        v = (v or "auto").strip().lower()
        if not is_valid_spec(v):
            raise ValueError("facecam debe ser auto, ninguna, una zona (sup-izq...) o x,y,w,h en %")
        return v

    @field_validator("chat")
    @classmethod
    def _chat(cls, v: str) -> str:
        from .facecam import parse_rect

        v = (v or "auto").strip().lower()
        if v in ("si", "sí", "yes"):
            v = "auto"
        if v not in ("auto", "no") and parse_rect(v) is None:
            raise ValueError("chat debe ser auto, no o x,y,w,h en %")
        return v

    @field_validator("job_id")
    @classmethod
    def _safe_id(cls, v: str) -> str:
        v = re.sub(r"[^A-Za-z0-9_-]", "", v)
        return v or new_job_id()

    @field_validator("dur_max")
    @classmethod
    def _max_ge_min(cls, v: float, info) -> float:
        dmin = info.data.get("dur_min", 5)
        return max(v, dmin + 5)

    @property
    def platform(self) -> Platform:
        return detect_platform(self.url)



class Word(BaseModel):
    start: float
    end: float
    text: str


class Candidate(BaseModel):
    """Ventana prometedora detectada por las señales (tiempos absolutos del VOD)."""

    idx: int
    start: float
    end: float
    peak: float
    score: float
    reasons: list[str] = []


class ClipPlan(BaseModel):
    """Clip final decidido (tiempos absolutos del VOD)."""

    idx: int
    start: float
    end: float
    score: float
    title: str = ""
    hook: str = ""
    hashtags: list[str] = []
    reason: str = ""
    standout: bool = True  # False = no pasó el umbral de calidad (solo para completar el mínimo)
    metrics: dict = {}  # risa_chat, aire_muerto, rubrica, senal (para calibrar con las notas)
    words: list[Word] = []

    @property
    def duration(self) -> float:
        return self.end - self.start
