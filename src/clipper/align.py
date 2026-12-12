"""Alineación exacta de un tramo descargado con el VOD completo por correlación de audio.

`yt-dlp --download-sections` corta en keyframes, así que el tramo puede empezar unos
segundos antes de lo pedido. Comparamos su audio con el audio completo (que ya tenemos)
para saber el desfase real con precisión de ~10 ms.
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path

import numpy as np

from .config import Settings
from .ingest import AUDIO_SR, extract_wav

log = logging.getLogger(__name__)

ENV_SR = 100  # resolución de la envolvente (10 ms)


def read_wav_range(path: Path, start: float, dur: float) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        a = max(0, int(start * sr))
        w.setpos(min(a, w.getnframes()))
        frames = w.readframes(int(dur * sr))
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _envelope(x: np.ndarray, sr: int = AUDIO_SR) -> np.ndarray:
    hop = sr // ENV_SR
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    e = np.abs(x[: n * hop]).reshape(n, hop).mean(axis=1)
    e = np.log1p(e * 100)
    return (e - e.mean()) / (e.std() + 1e-6)


def find_offset(ref: np.ndarray, probe: np.ndarray) -> tuple[float, float]:
    """Desfase (s) de `probe` dentro de `ref` y la calidad del match (correlación 0-1)."""
    r, p = _envelope(ref), _envelope(probe)
    if len(p) == 0 or len(r) < len(p):
        return 0.0, 0.0
    n = len(r) + len(p)
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(r, nfft) * np.conj(np.fft.rfft(p, nfft)), nfft)[: len(r) - len(p) + 1]
    lag = int(np.argmax(corr))
    quality = float(corr[lag] / len(p))
    return lag / ENV_SR, quality


def section_true_start(full_wav: Path, section: Path, requested_start: float, s: Settings,
                       search: float = 15.0, probe_len: float = 20.0) -> tuple[float, bool]:
    """Devuelve (instante del VOD en el que realmente empieza `section`, alineación_fiable)."""
    probe_wav = section.with_suffix(".probe.wav")
    try:
        extract_wav(section, probe_wav, s, start=0, duration=probe_len)
        with wave.open(str(probe_wav), "rb") as w:
            probe = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        ref_start = max(0.0, requested_start - search)
        ref = read_wav_range(full_wav, ref_start, probe_len + 2 * search)
        lag, q = find_offset(ref, probe)
        if q < 0.3:
            log.warning("Alineación poco fiable (q=%.2f) para %s", q, section.name)
            return requested_start, False
        true_start = ref_start + lag
        log.debug("Tramo: pedido %.2f → real %.2f (q=%.2f)", requested_start, true_start, q)
        return true_start, True
    except Exception as e:  # noqa: BLE001
        log.warning("Fallo alineando tramo (%s); se asume el inicio pedido", e)
        return requested_start, False
    finally:
        probe_wav.unlink(missing_ok=True)
