"""Transcripción con timestamps por palabra.

Backends:
- whisper.cpp (`whisper-cli`): el más rápido; acelera con Metal en Mac y Vulkan en Windows.
- faster-whisper: viene incluido (pip) y funciona en cualquier equipo, en CPU.
`auto` (por defecto) usa whisper.cpp si está instalado con su modelo y si no, faster-whisper.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .config import Settings
from .models import Word
from .utils import read_json, run

log = logging.getLogger(__name__)

_SPECIAL = re.compile(r"^\[_.*_\]$|^<\|.*\|>$")
# Alucinaciones típicas de Whisper en silencio / música
_HALLUCINATIONS = re.compile(
    r"(subt[ií]tulos|amara\.org|gracias por ver|thanks for watching|suscr[ií]bete|"
    r"subscribe|♪)", re.IGNORECASE)


_LANG_RE = re.compile(r"auto-detected language: (\w+) \(p = ([\d.]+)\)")


def whisper_cpp_ready(s: Settings) -> bool:
    import shutil

    return bool(shutil.which(s.whisper_cpp_bin) or Path(s.whisper_cpp_bin).is_file()) \
        and s.whisper_model_path.exists()


def faster_whisper_ready() -> bool:
    import importlib.util

    return importlib.util.find_spec("faster_whisper") is not None


def backend(s: Settings) -> str:
    """Backend efectivo: resuelve `auto`."""
    if s.whisper_backend != "auto":
        return s.whisper_backend
    if whisper_cpp_ready(s):
        return "whispercpp"
    if faster_whisper_ready():
        return "fasterwhisper"
    raise RuntimeError("No hay transcriptor: instala whisper.cpp o faster-whisper (ver docs/INSTALAR.md)")


def detect_chunk(wav: Path, s: Settings) -> tuple[str, float] | None:
    """Idioma hablado en un trozo corto de audio (~30 s): (código, probabilidad) o None."""
    b = backend(s)
    if b == "none":
        return None
    if b == "fasterwhisper":
        global _fw_model
        from faster_whisper import WhisperModel

        if _fw_model is None:
            _fw_model = WhisperModel(s.faster_whisper_model, device="cpu", compute_type="int8",
                                     cpu_threads=s.whisper_threads)
        _, info = _fw_model.transcribe(str(wav), language=None)
        return info.language, float(info.language_probability)
    p = run([s.whisper_cpp_bin, "-m", s.whisper_model_path, "-f", wav, "-l", "auto", "-dl",
             "-t", str(s.whisper_threads)])
    m = _LANG_RE.search((p.stderr or "") + (p.stdout or ""))
    return (m.group(1), float(m.group(2))) if m else None


def pick_language(votes: list[tuple[str, float]], default: str = "es") -> str:
    """Suma las probabilidades por idioma. Solo hay títulos/subtítulos en es y en: cualquier otro
    idioma se trata como inglés."""
    if not votes:
        return default
    total: dict[str, float] = {}
    for lang, p in votes:
        total[lang] = total.get(lang, 0.0) + p
    best = max(total, key=total.get)
    return best if best in ("es", "en") else "en"


def transcribe(wav: Path, language: str, out_json: Path, s: Settings) -> list[Word]:
    """Devuelve palabras con tiempos relativos al inicio de `wav`."""
    if out_json.exists():
        return [Word(**w) for w in read_json(out_json)]
    b = backend(s)
    if b == "none":
        words: list[Word] = []
    elif b == "fasterwhisper":
        words = _faster_whisper(wav, language, s)
    else:
        words = _whisper_cpp(wav, language, s)
    words = _clean(words)
    from .utils import write_json
    write_json(out_json, [w.model_dump() for w in words])
    return words


def _clean(words: list[Word]) -> list[Word]:
    text = " ".join(w.text for w in words)
    if _HALLUCINATIONS.search(text) and len(words) < 15:
        return []
    out: list[Word] = []
    for w in words:
        t = w.text.strip()
        if not t or _SPECIAL.match(t):
            continue
        if out and out[-1].text == t and w.start - out[-1].end < 0.05 and len(out) > 3 \
                and out[-2].text == t and out[-3].text == t:
            continue  # bucles de repetición
        out.append(Word(start=w.start, end=max(w.end, w.start + 0.05), text=t))
    return out


# ---------------------------------------------------------------- whisper.cpp
def _whisper_cpp(wav: Path, language: str, s: Settings) -> list[Word]:
    if not s.whisper_model_path.exists():
        raise FileNotFoundError(
            f"Modelo de Whisper no encontrado en {s.whisper_model_path}. "
            "Ejecuta: clipper setup")
    prefix = wav.with_suffix("")
    cmd: list = [s.whisper_cpp_bin, "-m", s.whisper_model_path, "-f", wav, "-l", language,
                 "-t", str(s.whisper_threads), "-ojf", "-of", prefix, "-np"]
    dtw = _dtw_preset(s.whisper_model_path.name)
    if dtw:
        # DTW da timestamps por palabra precisos; requiere desactivar flash-attention
        cmd += ["-dtw", dtw, "-nfa"]
    if s.whisper_vad_model_path and Path(s.whisper_vad_model_path).exists():
        cmd += ["--vad", "-vm", s.whisper_vad_model_path]
    run(cmd)
    data = read_json(prefix.with_suffix(".json"))
    prefix.with_suffix(".json").unlink(missing_ok=True)
    return parse_whisper_cpp_json(data)


def _dtw_preset(model_name: str) -> str | None:
    name = model_name.lower()
    for key, preset in [("large-v3-turbo", "large.v3.turbo"), ("large-v3", "large.v3"),
                        ("large-v2", "large.v2"), ("medium", "medium"), ("small", "small"),
                        ("base", "base"), ("tiny", "tiny")]:
        if key in name:
            return preset
    return None


def parse_whisper_cpp_json(data: dict) -> list[Word]:
    """Une los tokens BPE de whisper.cpp en palabras (un token que empieza con espacio abre palabra).

    Tiempos: si hay DTW (`t_dtw`, en centésimas) se usa como inicio de palabra; es mucho más
    preciso que `offsets`, que tiende a estirar la primera palabra tras un silencio.
    """
    words: list[Word] = []
    for seg in data.get("transcription", []):
        cur_text, cur_start, cur_end = "", None, None
        for tok in seg.get("tokens", []):
            text = tok.get("text", "")
            if not text or _SPECIAL.match(text.strip()) or text.startswith("[_"):
                continue
            off = tok.get("offsets") or {}
            t0, t1 = off.get("from", 0) / 1000.0, off.get("to", 0) / 1000.0
            dtw = tok.get("t_dtw")
            if dtw is not None and dtw >= 0:
                t0 = dtw / 100.0
            if text.startswith(" ") and cur_text:
                words.append(Word(start=cur_start, end=cur_end, text=cur_text.strip()))
                cur_text, cur_start = "", None
            if cur_start is None:
                cur_start = t0
            cur_text += text
            cur_end = max(t1, cur_start)
        if cur_text.strip():
            words.append(Word(start=cur_start, end=cur_end, text=cur_text.strip()))
    return fix_word_times(words)


def fix_word_times(words: list[Word], max_word: float = 1.2) -> list[Word]:
    """Tiempos monótonos y plausibles.

    Sin DTW, la primera palabra tras un silencio suele venir "estirada" (empieza donde
    acabó la frase anterior): si una palabra dura más de `max_word` s se recorta su inicio.
    """
    for i, w in enumerate(words):
        if i and w.start < words[i - 1].start:
            w.start = words[i - 1].start
        if w.end <= w.start:
            w.end = w.start + 0.25
        if w.end - w.start > max_word:
            w.start = w.end - 0.5
        nxt = words[i + 1].start if i + 1 < len(words) else None
        if nxt is not None and w.end > nxt:
            w.end = max(nxt, w.start + 0.05)
    return words


# ---------------------------------------------------------------- faster-whisper
_fw_model = None


def _faster_whisper(wav: Path, language: str, s: Settings) -> list[Word]:
    global _fw_model
    from faster_whisper import WhisperModel  # import perezoso (carga pesada)

    if _fw_model is None:
        _fw_model = WhisperModel(s.faster_whisper_model, device="cpu", compute_type="int8",
                                 cpu_threads=s.whisper_threads)
    segments, _ = _fw_model.transcribe(str(wav), language=language, word_timestamps=True,
                                       vad_filter=True, beam_size=5)
    return [Word(start=w.start, end=w.end, text=w.word.strip())
            for seg in segments for w in (seg.words or [])]
