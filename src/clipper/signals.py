"""Señales por segundo y selección de ventanas candidatas.

Cada señal se normaliza con un z-score robusto (mediana/MAD) y se suaviza; luego se
combinan con pesos. Las ventanas se eligen por picos con supresión de no-máximos.
"""

from __future__ import annotations

import logging
import math
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import Candidate

log = logging.getLogger(__name__)

# Los viewers reaccionan unos segundos después de lo que ven. El retraso real varía mucho según
# la plataforma (medido: YouTube ~18 s, Kick ~5 s, Twitch/xQc ~2-4 s) → se estima por stream con
# `estimate_chat_delay`; estos valores son el respaldo si la estimación no es confiable.
CHAT_DELAY_S = 6
DEFAULT_DELAY = {"youtube": 15, "twitch": 4, "kick": 5}

# Reacciones del chat. Se buscan como subcadenas (sin \b) para cazar también los emotes propios
# de cada canal: "collectiblesGoldenKEKW", "elzeeinjaaa", "xqcL"...
# Medido en 3 VODs: el pico de RISAS del chat acierta mucho más que el volumen total de mensajes,
# que se dispara cuando el streamer pide "pongan X en el chat" (votaciones, preguntas, códigos).
LAUGH_RE = re.compile(
    r"kek|lul|omegalul|lmao|lmfao|\blol|icant|pepelaugh|xd|jaja|ja{3,}|jsjs|\bj[aj]{3,}|haha|ahah"
    r"|kkkk|😂|🤣|💀|😭|\brisa", re.IGNORECASE)
SHOCK_RE = re.compile(
    r"\bomg|wtf|holy|no way|\?{2,}|!{3,}|monkas|😳|😱|\bno{3,}\b|qu[eé] pas[oó]|\bpog|\bw{1,3}\b|"
    r"\bdios\b|\bctm\b|insane|clutch", re.IGNORECASE)
CLIP_RE = re.compile(r"\bclip|\bclipp?ea", re.IGNORECASE)


def reaction_weight(text: str) -> float:
    """Peso de un mensaje como reacción: risa 1.0, sorpresa 0.6, pedir clip 1.5 (se suman)."""
    w = 0.0
    if LAUGH_RE.search(text):
        w += 1.0
    elif SHOCK_RE.search(text):
        w += 0.6
    if CLIP_RE.search(text):
        w += 1.5
    return w


# ---------------------------------------------------------------- señales crudas
def loudness_per_second(wav_path: Path) -> np.ndarray:
    """RMS en dBFS por segundo, leyendo el WAV por bloques (no carga 4 h en RAM)."""
    with wave.open(str(wav_path), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        out = np.empty(math.ceil(n / sr), dtype=np.float32)
        i = 0
        while True:
            frames = w.readframes(sr * 60)
            if not frames:
                break
            x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            secs = math.ceil(len(x) / sr)
            x = np.pad(x, (0, secs * sr - len(x)))
            rms = np.sqrt(np.mean(x.reshape(secs, sr) ** 2, axis=1) + 1e-10)
            out[i:i + secs] = 20 * np.log10(rms)
            i += secs
    return out[:i]


def transients_per_second(wav_path: Path, jump_db: float = 14.0) -> np.ndarray:
    """Cuenta subidas bruscas de energía (>jump_db en 10 ms) por segundo.

    Disparos, explosiones, choques y golpes producen ráfagas de transitorios; la voz
    y la música mucho menos. Es un detector de "acción" barato y sin modelos.
    """
    with wave.open(str(wav_path), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        hop = sr // 100
        out = np.zeros(math.ceil(n / sr), dtype=np.float32)
        prev_tail = None
        sec = 0
        while True:
            frames = w.readframes(sr * 60)
            if not frames:
                break
            x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            nf = len(x) // hop
            e = 10 * np.log10(np.mean(x[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-9)
            if prev_tail is not None:
                e = np.concatenate([[prev_tail], e])
                d = np.diff(e)
            else:
                d = np.concatenate([[0.0], np.diff(e)])
            prev_tail = e[-1] if len(e) else None
            # Solo cuenta transitorios que llegan a un nivel audible
            hits = (d > jump_db) & (e[-len(d):] > -35)
            secs = math.ceil(len(hits) / 100)
            hits = np.pad(hits, (0, secs * 100 - len(hits)))
            out[sec:sec + secs] = hits.reshape(secs, 100).sum(axis=1)
            sec += secs
    return out[:sec]


def shout_per_second(wav_path: Path) -> np.ndarray:
    """Nivel de "grito" por segundo, para VODs sin chat. Sin modelos.

    La banda de voz (300-3000 Hz) sube y gana agudos (2-4 kHz): alto y agudo. `build_signals`
    lo compara con la mediana de 5 min del propio stream.
    Probado en el VOD de IShowSpeed (speed2): de los 10 picos, ~6 eran gritos/emoción
    ("OH MY GOD", "Yes! There we go!") contra ~2 de 10 al azar. Una versión que buscaba risas por
    el ritmo "ja-ja-ja" de la envolvente se descartó: encontraba habla rápida, no risas.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        hop, win = sr // 100, 512 if sr <= 16000 else 1024
        freqs = np.fft.rfftfreq(win, 1 / sr)
        vband = (freqs >= 300) & (freqs <= 3000)
        hband = (freqs >= 2000) & (freqs <= 4000)
        window = np.hanning(win).astype(np.float32)
        out: list[np.ndarray] = []
        while True:
            frames = w.readframes(sr * 60)
            if not frames:
                break
            x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            nf = (len(x) // sr) * 100  # solo segundos completos
            if nf == 0:
                break
            fr = sliding_window_view(np.pad(x, (0, win)), win)[::hop][:nf] * window
            spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2
            ev = spec[:, vband].sum(axis=1)
            lvl = (10 * np.log10(ev + 1e-9)).reshape(-1, 100).mean(axis=1)
            hf = (spec[:, hband].sum(axis=1) / (ev + 1e-9)).reshape(-1, 100).mean(axis=1)
            out.append((lvl + 10 * np.log10(hf + 1e-6)).astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def chat_per_second(msgs: list[tuple], n_seconds: int, language: str = "es",
                    delay: int = CHAT_DELAY_S) -> tuple[np.ndarray, np.ndarray]:
    """(reacciones por segundo, mensajes por segundo), desplazados por el retraso del chat."""
    react = np.zeros(n_seconds, dtype=np.float32)
    volume = np.zeros(n_seconds, dtype=np.float32)
    for m in msgs:
        i = int(m[0]) - delay
        if 0 <= i < n_seconds:
            volume[i] += 1.0
            react[i] += reaction_weight(m[1] or "")
    return react, volume


def estimate_chat_delay(loud_db: np.ndarray, msgs: list[tuple], platform: str = "",
                        lo: int = 1, hi: int = 25) -> int:
    """Retraso (s) entre lo que pasa en el stream y la reacción del chat, por correlación cruzada
    entre los picos de volumen del audio (gritos, risas) y las reacciones del chat."""
    fallback = DEFAULT_DELAY.get(platform, CHAT_DELAY_S)
    n = len(loud_db)
    if n < 600 or len(msgs) < 200:
        return fallback
    react = np.zeros(n, dtype=np.float32)
    for m in msgs:
        i = int(m[0])
        if 0 <= i < n:
            react[i] += reaction_weight(m[1] or "")
    x = robust_z(smooth(loud_db - rolling_median(loud_db, 300), 3))
    y = robust_z(smooth(react, 3))
    corr = np.array([np.corrcoef(x[:n - lag], y[lag:])[0, 1] for lag in range(0, hi + 1)])
    corr = np.nan_to_num(corr)
    best = int(np.argmax(corr[lo:]) + lo)
    # Solo se confía si hay un pico claro (más alto que sin retraso y que el ruido de fondo)
    if corr[best] < 0.04 or corr[best] - min(corr[0], np.median(corr)) < 0.015:
        log.info("Retraso del chat: estimación poco clara (r=%.3f), se usa %d s", corr[best], fallback)
        return fallback
    log.info("Retraso del chat estimado: %d s (r=%.3f)", best, corr[best])
    return best


def reaction_baseline(msgs: list[tuple]) -> float:
    """Reacciones por segundo promedio en todo el stream (referencia para comparar ventanas)."""
    if not msgs:
        return 0.0
    dur = max(float(m[0]) for m in msgs) - min(float(m[0]) for m in msgs) + 1
    return sum(reaction_weight(m[1] or "") for m in msgs) / max(dur, 1.0)


def reaction_peak(msgs: list[tuple], start: float, end: float, baseline: float, span: int = 15,
                  delay: int = CHAT_DELAY_S) -> float:
    """Máximo de reacciones en `span` s dentro de la ventana, en múltiplos del promedio del stream."""
    if baseline <= 0:
        return 0.0
    a, b = start + delay - 2, end + delay + 2
    per_s: dict[int, float] = {}
    for m in msgs:
        if a <= m[0] < b:
            per_s[int(m[0])] = per_s.get(int(m[0]), 0.0) + reaction_weight(m[1] or "")
    if not per_s:
        return 0.0
    best = 0.0
    for s0 in range(int(a), int(b)):
        best = max(best, sum(per_s.get(s0 + k, 0.0) for k in range(span)))
    return best / span / baseline


def chat_reaction_summary(msgs: list[tuple], start: float, end: float, k: int = 12,
                          delay: int = CHAT_DELAY_S) -> str:
    """Resumen compacto para el LLM: nº de mensajes y los más repetidos con su cuenta."""
    import collections

    win = [m for m in msgs if start + delay - 2 <= m[0] < end + delay + 2]
    if not win:
        return "no chat data"
    counts: collections.Counter[str] = collections.Counter()
    for m in win:
        txt = re.sub(r"\[emote:\d+:([^\]]+)\]", r"\1", m[1] or "").strip()
        txt = re.sub(r"(\b\S+\b)(\s+\1\b)+", r"\1", txt)  # "KEKW KEKW KEKW" → "KEKW"
        if txt:
            counts[txt[:60]] += 1
    top = ", ".join(f'"{t}" x{n}' if n > 1 else f'"{t}"' for t, n in counts.most_common(k))
    return f"{len(win)} messages; most repeated: {top}"


def heatmap_per_second(heatmap: list[dict], n_seconds: int) -> np.ndarray:
    arr = np.zeros(n_seconds, dtype=np.float32)
    for h in heatmap:
        a, b = int(h.get("start_time", 0)), int(math.ceil(h.get("end_time", 0)))
        arr[max(a, 0):min(b, n_seconds)] = float(h.get("value", 0))
    return arr


def points_per_second(points: list[float], n_seconds: int, spread: int = 15) -> np.ndarray:
    arr = np.zeros(n_seconds, dtype=np.float32)
    for p in points:
        i = int(p)
        arr[max(i - spread, 0):min(i + spread, n_seconds)] += 1.0
    return arr


def dead_air(words: list, loud_db: np.ndarray, start: float, end: float,
             ref_db: np.ndarray | None = None) -> tuple[float, int, float, float]:
    """Segundos "muertos" del clip: nadie habla Y el audio está por debajo de lo normal del stream
    (el típico momento del streamer callado mirando el chat). Las palabras en tramos muy bajos no
    cuentan (Whisper sin VAD a veces alucina texto en el silencio).

    Devuelve (fracción muerta, racha más larga en s, segundos muertos al inicio, al final)."""
    n = int(round(end - start))
    if n <= 0 or len(loud_db) == 0:
        return 0.0, 0, 0.0, 0.0
    a = int(start)
    seg = loud_db[a:a + n]
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)), constant_values=-90)
    ref = ref_db[a:a + n] if ref_db is not None and len(ref_db) >= a + n else np.full(n, np.median(seg))
    rel = seg - ref
    speech = np.zeros(n, dtype=bool)
    for w in words:
        s0, e0 = w.start - start, w.end - start
        if e0 <= 0 or s0 >= n:
            continue
        speech[max(0, int(s0)):min(n, int(math.ceil(e0)))] = True
    speech &= rel > -12
    dead = ~speech & (rel < 0)
    run = best = 0
    for d in dead:
        run = run + 1 if d else 0
        best = max(best, run)
    head = next((i for i, d in enumerate(dead) if not d), n)
    tail = next((i for i, d in enumerate(dead[::-1]) if not d), n)
    return float(dead.mean()), best, float(head), float(tail)


# ---------------------------------------------------------------- normalización
def smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) == 0:
        return x.astype(np.float32)
    k = np.ones(win, dtype=np.float32) / win
    return np.convolve(x, k, mode="same").astype(np.float32)


def rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """Mediana móvil aproximada por bloques (barata para series de horas)."""
    if len(x) == 0:
        return x
    step = max(win // 4, 1)
    centers, meds = [], []
    for c in range(0, len(x), step):
        a, b = max(0, c - win // 2), min(len(x), c + win // 2)
        centers.append(c)
        meds.append(np.median(x[a:b]))
    return np.interp(np.arange(len(x)), centers, meds).astype(np.float32)


def robust_z(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-6:
        sd = float(np.std(x))
        if sd < 1e-6:
            return np.zeros_like(x)
        mad = sd
    return np.clip((x - med) / mad, -2, 8).astype(np.float32)


@dataclass
class SignalSet:
    n_seconds: int
    components: dict[str, np.ndarray] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, z: np.ndarray, weight: float) -> None:
        if len(z) == 0 or not np.any(z):
            return
        self.components[name] = z[: self.n_seconds]
        self.weights[name] = weight

    def combined(self) -> np.ndarray:
        if not self.components:
            return np.zeros(self.n_seconds, dtype=np.float32)
        total = sum(self.weights.values())
        acc = np.zeros(self.n_seconds, dtype=np.float32)
        for k, z in self.components.items():
            acc[: len(z)] += self.weights[k] * z
        return acc / total


def build_signals(*, loud_db: np.ndarray, transients: np.ndarray | None = None, chat: list[tuple[float, str]] | None,
                  heatmap: list[dict] | None, clip_points: list[float] | None,
                  comment_points: list[tuple] | None = None,
                  shout: np.ndarray | None = None,
                  language: str, chat_delay: int = CHAT_DELAY_S) -> SignalSet:
    n = len(loud_db)
    ss = SignalSet(n_seconds=n)

    # Volumen relativo al nivel típico de los últimos ~5 minutos (gritos, explosiones)
    rel = loud_db - rolling_median(loud_db, 300)
    silent = loud_db < -55  # tramos mudos (p.ej. silenciados por copyright) no deben puntuar
    ss.add("volumen", robust_z(smooth(rel, 5)), 0.7)

    if transients is not None and len(transients):
        tr = np.zeros(n, dtype=np.float32)
        tr[: min(n, len(transients))] = transients[:n]
        ss.add("accion", robust_z(smooth(tr, 8)), 0.6)
    if chat:
        react, volume = chat_per_second(chat, n, language, delay=chat_delay)
        ss.add("risas_chat", robust_z(smooth(react, 12)), 1.6)
        ss.add("chat", robust_z(smooth(volume, 10)), 0.3)
    if heatmap:
        ss.add("heatmap", robust_z(heatmap_per_second(heatmap, n)), 1.3)
    if clip_points:
        ss.add("clips_viewers", robust_z(points_per_second(clip_points, n)), 1.5)
    if comment_points:
        # Un comentario "46:31 grita" cita el inicio del momento: el pico va un poco después
        arr = np.zeros(n, dtype=np.float32)
        for t, w, *_ in comment_points:
            a = int(t)
            arr[max(a - 5, 0):min(a + 30, n)] += float(w)
        ss.add("comentarios", robust_z(arr), 1.5)
    if shout is not None and len(shout):
        # Sin chat: los gritos del propio streamer. Solo se pasa sin chat (lo decide
        # `stage_signals`) para no tocar los pesos calibrados de los VODs con chat.
        sh = np.pad(shout[:n], (0, max(0, n - len(shout))))
        ss.add("grito", robust_z(smooth(sh - rolling_median(sh, 300), 4)), 0.6)
    if silent.any():
        # Penaliza los segundos mudos en todas las señales (el chat puede explotar
        # justo cuando Twitch silencia el audio, pero ese clip no sirve).
        pen = smooth(silent.astype(np.float32), 15) > 0.5
        for k in ss.components:
            z = ss.components[k].copy()
            z[pen[: len(z)]] = -2
            ss.components[k] = z
    log.info("Señales activas: %s", ", ".join(f"{k}×{v}" for k, v in ss.weights.items()))
    return ss


# ---------------------------------------------------------------- candidatos
def pick_candidates(ss: SignalSet, *, n: int, dur_max: float, min_gap: float,
                    skip_head: float = 0, skip_tail: float = 0) -> list[Candidate]:
    """Elige `n` ventanas alrededor de los picos más altos sin solaparse.

    La ventana incluye más contexto antes del pico (el "setup") que después
    (el remate); el LLM luego recorta dentro de ella.
    """
    score = smooth(ss.combined(), 7)
    total = len(score)
    if total == 0:
        return []
    pre, post = dur_max * 0.85, dur_max * 0.55
    masked = score.copy()
    lo, hi = int(skip_head), int(total - skip_tail)
    masked[:max(lo, 0)] = -np.inf
    masked[max(hi, 0):] = -np.inf

    cands: list[Candidate] = []
    for _ in range(n):
        peak = int(np.argmax(masked))
        if not np.isfinite(masked[peak]):
            break
        start = max(0.0, peak - pre)
        end = min(float(total), peak + post)
        reasons = [k for k, z in ss.components.items()
                   if z[max(0, peak - 10):peak + 10].max(initial=0) > 2.0]
        cands.append(Candidate(idx=len(cands), start=start, end=end, peak=float(peak),
                               score=float(score[peak]), reasons=reasons))
        # Un pico futuro p genera la ventana [p-pre, p+post]; para que no se solape
        # con ésta (+ separación mínima) se excluyen los picos en ese rango.
        a = int(max(0, start - min_gap - post))
        b = int(min(total, end + min_gap + pre))
        masked[a:b] = -np.inf
    cands.sort(key=lambda c: c.start)
    for i, c in enumerate(cands):
        c.idx = i
    return cands
