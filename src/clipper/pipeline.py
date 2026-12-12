"""Orquestación del pipeline completo para un trabajo.

Cada etapa guarda sus artefactos en work/<job_id>/ y se salta si ya existen,
así un trabajo interrumpido se reanuda donde quedó.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import time
import unicodedata
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from . import align, captions, chat, chatpanel, emotes, facecam, header, ingest, live, llm, promo, render, signals, transcribe
from .config import Settings
from .models import Candidate, ClipPlan, JobSpec, Word
from .utils import fmt_ts, read_json, write_json

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, float], None]


def _noop(stage: str, pct: float) -> None:
    pass


def slugify(text: str, max_len: int = 40) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-").lower()
    return t[:max_len].strip("-") or "clip"


def _norm_tags(tags: list[str], required: str | None = None) -> list[str]:
    out: list[str] = []
    for tg in tags:
        tg = "#" + re.sub(r"[^\w]", "", tg.lstrip("#"))
        if len(tg) > 1 and tg.lower() not in (o.lower() for o in out):
            out.append(tg)
    if required and required.lower() not in (o.lower() for o in out):
        out.insert(0, required)
    return out[:6]


def _clip_tags(spec: JobSpec, meta: dict | None, tags: list[str], topic_tag: str | None,
               words: list[Word]) -> list[str]:
    """Hashtags del clip: los del LLM normalizados, más el del tema."""
    return _norm_tags(tags, topic_tag)


VIDEO_MIN_FACE_W = 0.06  # cara ≥ 6 % del ancho: la persona está en plano (vlog) → recorte a la cara


def is_edited_video(spec: JobSpec, meta: dict | None) -> bool:
    """Video normal de YouTube (vlog, reacción, gameplay editado), no el VOD de un directo.
    Sin chat ni facecam fija: el LLM no debe hablar del chat y las cámaras "estimadas" no se usan.
    Con meta.json viejo (sin `was_live`) no se sabe → se trata como stream, que es lo de siempre."""
    meta = meta or {}
    return (spec.platform == "youtube" and "was_live" in meta
            and not meta["was_live"] and not meta.get("has_live_chat"))


def video_layout(det: "facecam.Detection | None") -> tuple[str, "facecam.Detection | None"]:
    """Encuadre para un video normal. Solo una cámara con marco claro (`exact`) es facecam; una
    "estimada" es la persona grabada en el propio video → recorte vertical a su cara si está en
    plano. Sin cámara ni cara en plano (gameplay, un póster del juego) → `titulo-video`: canal y
    título arriba y el video en 4:3 al medio (el fondo difuminado se veía pobre).
    Es lo que hacen OpenShorts/Skate: recorte a la cara y, sin cara clara, un respaldo."""
    if det is None:
        return "titulo-video", None
    if det.exact:
        return "", det
    if det.face is not None and det.face.w >= VIDEO_MIN_FACE_W:
        return "center-crop", det
    return "titulo-video", None


def topic_of(spec: JobSpec, meta: dict | None) -> tuple[str, str | None]:
    """(descripción del tema para el LLM, hashtag obligatorio o None).

    `tema` = auto: se deduce del título/categoría del VOD (el LLM recibe el título y elige
    el hashtag del juego)."""
    meta = meta or {}
    if spec.tema != "auto":
        tag = "#" + re.sub(r"[^\w]", "", unicodedata.normalize("NFKD", spec.tema)
                           .encode("ascii", "ignore").decode()).lower()
        return spec.tema, tag if len(tag) > 1 else None
    title = str(meta.get("title") or "")
    cats = ", ".join(str(c) for c in (meta.get("categories") or []) if c)
    hint = f'infer it from the VOD title "{title[:150]}"' + (f" and category {cats}" if cats else "")
    return hint, None


# ---------------------------------------------------------------- ajuste de bordes
def words_in(words: list[Word], a: float, b: float) -> list[Word]:
    return [w for w in words if w.end > a and w.start < b]


def snap_bounds(start: float, end: float, words: list[Word], *, dur_min: float, dur_max: float,
                lo: float, hi: float) -> tuple[float, float]:
    """Ajusta inicio/fin para no cortar palabras y respetar duraciones.

    - El inicio retrocede al comienzo de la frase (pausa > 0.4 s o puntuación previa).
    - El fin avanza hasta terminar la palabra en curso (+ un respiro de 0.6 s).
    """
    start, end = max(lo, start), min(hi, end)
    if words:
        # Inicio: palabra que contiene/sigue a `start`, retrocediendo hasta inicio de frase (máx 4 s)
        idx = next((i for i, w in enumerate(words) if w.end > start), None)
        if idx is not None:
            j = idx
            while j > 0 and words[j].start - words[j - 1].end < 0.4 \
                    and words[j - 1].text[-1:] not in ".?!" and start - words[j - 1].start < 4:
                j -= 1
            if words[j].start <= start + 1.0:
                start = max(lo, words[j].start - 0.15)
        # Fin: si cae en medio de una palabra, extender hasta su final
        for w in words:
            if w.start < end < w.end:
                end = w.end
                break
        end = min(hi, end + 0.6)
    # Duraciones
    if end - start < dur_min:
        missing = dur_min - (end - start)
        end = min(hi, end + missing * 0.6)
        start = max(lo, start - (dur_min - (end - start)))
    if end - start > dur_max:
        end = start + dur_max
    return round(start, 2), round(end, 2)


SILENCE_DB = -55.0


def _load_loudness(job_dir: Path) -> np.ndarray | None:
    try:
        return np.load(job_dir / "signals.npz")["loud_db"]
    except Exception:  # noqa: BLE001
        return None


def silent_fraction(loud_db: np.ndarray, a: float, b: float) -> float:
    seg = loud_db[int(max(a, 0)):int(b)]
    return float(np.mean(seg < SILENCE_DB)) if len(seg) else 1.0


def expand_to_target(start: float, end: float, dur_min: float, dur_max: float, *,
                     lo: float, hi: float, fill: float = 0.4) -> tuple[float, float]:
    """Los LLM pequeños eligen rangos demasiado cortos. Si el clip queda por debajo de
    dur_min + fill·(dur_max-dur_min), se amplía: 65 % hacia atrás (contexto) y 35 %
    hacia delante (reacción), sin salir de la ventana [lo, hi]."""
    target = dur_min + fill * (dur_max - dur_min)
    missing = target - (end - start)
    if missing <= 0:
        return start, end
    new_start = max(lo, start - missing * 0.65)
    new_end = min(hi, end + (missing - (start - new_start)))
    new_start = max(lo, new_end - max(target, end - start)) if new_end - new_start < target else new_start
    return new_start, new_end


def chat_delay(job_dir: Path, loud: np.ndarray | None, msgs: list, platform: str) -> int:
    """Retraso del chat de este stream (estimado una vez y guardado en chat_delay.json)."""
    path = job_dir / "chat_delay.json"
    if path.exists():
        return int(read_json(path)["delay_s"])
    if loud is None:
        return signals.DEFAULT_DELAY.get(platform, signals.CHAT_DELAY_S)
    d = signals.estimate_chat_delay(loud, msgs, platform)
    write_json(path, {"delay_s": d})
    return d


def n_candidates(n_clips: int, vod_s: float, s: Settings, has_chat: bool = True) -> int:
    """Más candidatos en VODs largos: en 10 h de stream hay muchos más momentos buenos que
    n_clips × 4 (antes, 16 candidatos para 10.8 h de xQc). n_clips=0 (auto) → solo por duración."""
    # Sin chat las señales son más débiles: se le dan más opciones al LLM
    by_len = int(round(vod_s / 3600 * s.candidates_per_hour * (1.0 if has_chat else 1.5)))
    if n_clips == 0:
        n_clips = max(s.auto_min_clips, 3)
    return min(max(n_clips + 1, int(round(n_clips * s.candidates_factor)), by_len),
               max(s.max_candidates, n_clips + 1))


def include_anchor(start: float, end: float, comments: list[tuple], lo: float, hi: float,
                   dur_min: float, dur_max: float, min_weight: float = 2.0) -> tuple[float, float]:
    """Si un comentario con peso ("46:31 grita 😂") marca un momento dentro de la ventana y el
    rango elegido por el LLM lo deja fuera, se mueve el clip para incluirlo: el LLM local a veces
    ignora esa pista y recorta justo después del momento que la gente recuerda."""
    anchors = [p for p in comments if lo <= p[0] <= hi and p[1] >= min_weight]
    if not anchors:
        return start, end
    a = max(anchors, key=lambda p: p[1])[0]
    if start <= a - 3 and a + 8 <= end:
        return start, end
    length = min(max(end - start, (dur_min + dur_max) / 2), dur_max)
    new_start = max(lo, a - 6)
    return new_start, min(hi + 5, new_start + length)


# ---------------------------------------------------------------- etapas
def stage_signals(spec: JobSpec, meta: dict, wav: Path, job_dir: Path, s: Settings) -> list[Candidate]:
    path = job_dir / "candidates.json"
    if path.exists():
        return [Candidate(**c) for c in read_json(path)]
    loud = signals.loudness_per_second(wav)
    msgs = chat.fetch_chat(spec.platform, spec.url, meta, job_dir, s)
    clip_pts = chat.fetch_twitch_clip_offsets(meta, s) if spec.platform == "twitch" else []
    trans = signals.transients_per_second(wav)
    delay = chat_delay(job_dir, loud, msgs, spec.platform)
    comments = chat.fetch_comment_points(spec.platform, spec.url, meta, job_dir, s)
    shout = signals.shout_per_second(wav) if len(msgs) < 200 else None  # VOD sin chat
    ss = signals.build_signals(loud_db=loud, transients=trans, chat=msgs, heatmap=meta.get("heatmap"),
                               clip_points=clip_pts, comment_points=comments, shout=shout,
                               language=spec.language, chat_delay=delay)
    np.savez_compressed(job_dir / "signals.npz", combined=ss.combined(), loud_db=loud,
                        **{k: v for k, v in ss.components.items()})
    dur = len(loud)
    long_vod = dur > 20 * 60
    skip_head, skip_tail = (150, 240) if long_vod else (0, 0)
    # Directo: lo ya revisado por rondas anteriores se salta (con margen) y el final, recién
    # emitido, solo se deja un minuto (la reacción del chat llega con retraso).
    prev_until, _ = live.previous_coverage(s, spec.platform, meta, spec.job_id)
    if prev_until > 0:
        skip_head = max(skip_head, prev_until - live.OVERLAP_S)
        log.info("Directo ya revisado hasta %s: solo se buscan momentos nuevos", fmt_ts(prev_until))
    if meta.get("live"):
        skip_tail = min(skip_tail, live.TAIL_SKIP_S)
    n_cands = n_candidates(spec.n_clips, max(dur - skip_head, 60), s, has_chat=len(msgs) >= 200)
    cands = signals.pick_candidates(
        ss, n=n_cands, dur_max=spec.dur_max, min_gap=s.min_gap_s,
        skip_head=skip_head, skip_tail=skip_tail)
    write_json(path, [c.model_dump() for c in cands])
    log.info("Candidatos: %s", ", ".join(f"{fmt_ts(c.peak)}({c.score:.1f})" for c in cands))
    return cands


def stage_transcribe(spec: JobSpec, cands: list[Candidate], wav: Path, job_dir: Path,
                     s: Settings, progress: ProgressFn) -> dict[int, list[Word]]:
    out: dict[int, list[Word]] = {}
    tdir = job_dir / "transcripts"
    tdir.mkdir(exist_ok=True)
    for i, c in enumerate(cands):
        progress("Transcribiendo", i / max(len(cands), 1))
        key = f"w_{int(c.start)}_{int(c.end)}"  # caché por ventana, no por índice
        jpath = tdir / f"{key}.json"
        cwav = tdir / f"{key}.wav"
        if not jpath.exists():
            ingest.extract_wav(wav, cwav, s, start=c.start, duration=c.end - c.start)
        words = transcribe.transcribe(cwav, spec.language, jpath, s)
        cwav.unlink(missing_ok=True)
        out[c.idx] = [Word(start=w.start + c.start, end=w.end + c.start, text=w.text) for w in words]
    return out


def stage_curate(spec: JobSpec, cands: list[Candidate], words: dict[int, list[Word]],
                 job_dir: Path, s: Settings, progress: ProgressFn, meta: dict | None = None) -> list[ClipPlan]:
    path = job_dir / "plan.json"
    if path.exists():
        return [ClipPlan(**p) for p in read_json(path)]
    use_llm = s.llm_enabled and llm.ollama_available(s)
    if s.llm_enabled and not use_llm:
        log.warning("Ollama no disponible: se usan solo las señales (sin títulos)")
    max_sig = max((c.score for c in cands), default=1.0) or 1.0
    plans: list[ClipPlan] = []
    quality: dict[int, dict] = {}
    raw_verdicts: dict[int, dict | None] = {}
    breakdown: list[dict] = []
    loud = _load_loudness(job_dir)
    msgs = chat.fetch_chat(spec.platform, spec.url, meta, job_dir, s) if meta is not None else []
    has_chat = len(msgs) >= 200
    base = signals.reaction_baseline(msgs) if has_chat else 0.0
    delay = chat_delay(job_dir, loud, msgs, spec.platform)
    comments = chat.fetch_comment_points(spec.platform, spec.url, meta or {}, job_dir, s) \
        if meta is not None else []
    ref_db = signals.rolling_median(loud, 300) if loud is not None else None
    topic, topic_tag = topic_of(spec, meta)
    video = is_edited_video(spec, meta)
    if video:
        log.info("Video normal de YouTube (no es un directo): modo video")
    cache_path = job_dir / "llm_cache.json"
    llm_cache: dict = read_json(cache_path) if cache_path.exists() else {}
    for i, c in enumerate(cands):
        progress("Analizando con IA", i / max(len(cands), 1))
        w = words.get(c.idx, [])
        if loud is not None and silent_fraction(loud, c.start, c.end) > 0.35:
            log.info("Candidato %d descartado: audio silenciado (¿mute por copyright?)", c.idx)
            continue
        summary = signals.chat_reaction_summary(msgs, c.start, c.end, delay=delay) if has_chat else ""
        cm_text = chat.comments_summary(comments, c.start, c.end)
        if cm_text:
            summary = (summary or "no chat data") + "\n" + \
                f"Viewers' comments that timestamp this moment (after the {'video' if video else 'stream'}): {cm_text}"
        key = f"{c.start:.0f}_{c.end:.0f}_{spec.dur_min:.0f}_{spec.dur_max:.0f}"
        if spec.tema != "auto":
            key += f"_{spec.tema}"
        if video:
            key += "_video"
        verdict = None
        if key in llm_cache:  # caché por tramo: re-ajustar pesos no repite las llamadas al LLM
            try:
                verdict = llm.LLMVerdict(**llm_cache[key])
            except Exception:  # noqa: BLE001 - formato viejo
                verdict = None
        if verdict is None and use_llm:
            verdict = llm.judge(c, w, language=spec.language, dur_min=spec.dur_min,
                                dur_max=spec.dur_max, s=s, chat_summary=summary,
                                topic=topic, topic_tag=topic_tag, video=video)
            if verdict:
                llm_cache[key] = verdict.model_dump()
                write_json(cache_path, llm_cache)
        raw_verdicts[c.idx] = verdict.model_dump() if verdict else None
        if verdict:
            start, end = c.start + verdict.start, c.start + verdict.end
            if not (c.start - 1 <= start < end <= c.end + 1):
                start, end = c.peak - spec.dur_max * 0.6, c.peak + spec.dur_max * 0.4
        else:
            target = (spec.dur_min + spec.dur_max) / 2
            start, end = c.peak - target * 0.65, c.peak + target * 0.35
        start, end = include_anchor(start, end, comments, c.start, c.end, spec.dur_min, spec.dur_max)
        start, end = expand_to_target(start, end, spec.dur_min, spec.dur_max,
                                      lo=c.start, hi=c.end)
        start, end = snap_bounds(start, end, w, dur_min=spec.dur_min, dur_max=spec.dur_max,
                                 lo=max(0.0, c.start - 5), hi=c.end + 5)
        # Aire muerto: recorta el silencio del inicio/final (streamer callado mirando el chat)
        # y penaliza los clips con mucho silencio en medio.
        dead, dead_run = 0.0, 0
        if loud is not None:
            _, _, head, tail = signals.dead_air(w, loud, start, end, ref_db)
            if tail > 1.5:
                end = max(start + spec.dur_min, end - (tail - 0.8))
            if head > 1.5:
                start = min(end - spec.dur_min, start + (head - 0.5))
            dead, dead_run, _, _ = signals.dead_air(w, loud, start, end, ref_db)
        # Puntaje final. Lo que más acierta (medido a mano en 3 VODs) es el pico de RISAS del chat;
        # el LLM aporta sobre todo descartar lo aburrido (gestión del stream, explicaciones).
        sig = c.score / max_sig
        peak = signals.reaction_peak(msgs, c.start, c.end, base, delay=delay) if has_chat else 0.0
        react = peak / (peak + 4.0)
        rub = llm.rubric_score(verdict) if verdict else None
        cm_w = chat.comment_score(comments, start, end)
        cm = cm_w / (cm_w + 3.0)  # un comentario con ~5 likes ≈ 0.5
        if not has_chat and comments:
            # Sin chat: los comentarios con minuto hacen de "reacción del público"
            score = (0.45 * rub + 0.20 * sig + 0.35 * cm) if rub is not None else 0.6 * sig + 0.4 * cm
        elif rub is not None and has_chat:
            score = 0.65 * react + 0.25 * rub + 0.10 * sig
        elif rub is not None:
            score = 0.75 * rub + 0.25 * sig
        elif has_chat:
            score = 0.7 * react + 0.3 * sig
        else:
            score = sig
        if verdict and verdict.stream_management:
            score *= 0.4
        # El chat se ríe igual cuando el streamer solo lee el chat en silencio: eso no es un clip
        score *= max(0.45, 1.0 - 1.5 * max(0.0, dead - 0.10))
        if dead_run >= 5:
            score *= 0.8
        if has_chat and cm > 0:  # con chat, los comentarios suman un poco
            score = min(1.0, score + 0.08 * cm)
        quality[c.idx] = {"laugh": peak, "dead": dead, "has_chat": has_chat, "comments": cm_w,
                          "boring": bool(verdict and verdict.stream_management)}
        breakdown.append({"idx": c.idx, "start": round(start, 1), "end": round(end, 1),
                          "score": round(score, 3), "risa_chat": round(peak, 2),
                          "rubrica": None if rub is None else round(rub, 3), "senal": round(sig, 3),
                          "aire_muerto": round(dead, 2), "silencio_max_s": dead_run,
                          "comentarios": round(cm_w, 2),
                          "que_pasa": verdict.what_happens if verdict else ""})
        plans.append(ClipPlan(
            idx=c.idx, start=start, end=end, score=round(score, 3),
            title=re.sub(r"\s*#\S+", "", verdict.title).strip() if verdict else "", hook=verdict.hook if verdict else "",
            hashtags=_clip_tags(spec, meta, verdict.hashtags if verdict else ["#shorts", "#fyp", "#stream"],
                                topic_tag, words_in(w, start, end)),
            reason=verdict.reason if verdict else ", ".join(c.reasons),
            metrics={"risa_chat": round(peak, 2), "aire_muerto": round(dead, 2),
                     "rubrica": None if rub is None else round(rub, 3), "senal": round(sig, 3),
                     "con_chat": has_chat, "comentarios": round(cm_w, 2)},
            words=words_in(w, start, end)))
    write_json(job_dir / "llm_raw.json", raw_verdicts)
    write_json(job_dir / "curation.json", sorted(breakdown, key=lambda b: -b["score"]))
    if use_llm:
        llm.unload(s)
    plans.sort(key=lambda p: p.score, reverse=True)
    vod_s = float((meta or {}).get("duration") or (len(loud) if loud is not None else 0))
    prev_until, prev_clips = live.previous_coverage(s, spec.platform, meta or {}, spec.job_id)
    if prev_until > 0:  # ronda de un directo: el tope de clips va por lo nuevo, sin repetir clips
        vod_s = max(vod_s - prev_until, 600.0)
    chosen = select_clips(plans, quality, spec, s, vod_s,
                          silent=lambda p: loud is not None and silent_fraction(loud, p.start, p.end) > 0.35,
                          blocked=prev_clips, min_clips=0 if prev_until > 0 else None)
    log.info("Clips elegidos: %d (%d destacados)%s", len(chosen), sum(p.standout for p in chosen),
             " [n_clips auto]" if spec.auto_clips else "")
    write_json(path, [p.model_dump() for p in chosen])
    return chosen


def is_standout(q: dict, score: float, s: Settings) -> bool:
    """¿El momento es bueno de verdad? (para n_clips = auto)"""
    if q.get("boring") or q.get("dead", 0) > s.auto_max_dead:
        return False
    if q.get("has_chat"):
        return score >= s.auto_min_score and q.get("laugh", 0) >= s.auto_min_laugh
    return score >= s.auto_min_score + 0.08  # sin chat la señal es más débil: se exige más


def select_clips(plans: list[ClipPlan], quality: dict[int, dict], spec: JobSpec, s: Settings,
                 vod_s: float, silent: Callable[[ClipPlan], bool] = lambda p: False,
                 blocked: list[list[float]] | None = None, min_clips: int | None = None) -> list[ClipPlan]:
    """`plans` ordenados por puntaje. Cantidad fija (n_clips) o, en auto, todos los destacados
    (mínimo auto_min_clips, máximo auto_clips_per_hour por hora de VOD y auto_max_clips).
    `blocked`: tramos ya entregados (rondas anteriores de un directo) que no se repiten."""
    blocked = blocked or []
    min_clips = s.auto_min_clips if min_clips is None else min_clips  # rondas de un directo: 0 (sin relleno)
    if spec.auto_clips:
        cap = min(s.auto_max_clips, max(min_clips, math.ceil(vod_s / 3600 * s.auto_clips_per_hour)))
    else:
        cap = spec.n_clips
    chosen: list[ClipPlan] = []
    for p in plans:  # evita solapes entre clips elegidos y clips mudos
        if len(chosen) >= cap:
            break
        if silent(p) or not all(p.end <= q.start or p.start >= q.end for q in chosen) \
                or any(p.start < b and p.end > a for a, b in blocked):
            continue
        p.standout = is_standout(quality.get(p.idx, {}), p.score, s)
        if spec.auto_clips and not p.standout and len(chosen) >= min_clips:
            continue
        chosen.append(p)
    return chosen


def stage_render(spec: JobSpec, meta: dict, plans: list[ClipPlan], wav: Path, job_dir: Path,
                 out_dir: Path, s: Settings, progress: ProgressFn) -> list[dict]:
    vdir = job_dir / "video"
    vdir.mkdir(exist_ok=True)
    chat_crop = facecam.parse_rect(spec.chat) if spec.chat not in ("auto", "no") else None
    msgs: list = []
    if spec.chat == "auto":
        msgs = chat.fetch_chat(spec.platform, spec.url, meta, job_dir, s)
    chat_style = chatpanel.ChatStyle(font=s.chat_font, size=s.chat_font_size,
                                     max_rate=s.chat_max_msgs_per_s)
    emote_map: dict[str, str] = {}
    if s.chat_emotes and msgs:
        try:
            emote_map = emotes.channel_emotes(spec.platform, meta, s.work_dir / "channels")
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudieron cargar los emotes del canal: %s", e)
    bar = promo.resolve(spec.promo, spec.platform, meta)
    if bar:
        log.info("Barra promo: %s", bar.link)
    media = meta.get("media_url") or spec.url

    def get_section(a: float, b: float, out: Path) -> None:
        if meta.get("live"):  # directo congelado: los tramos salen de su lista de segmentos
            live.download_section(meta, job_dir, a, b, out, s)
        else:
            ingest.download_section(media, a, b, out, s)

    video = is_edited_video(spec, meta) and spec.facecam == "auto" and spec.layout == "auto"
    channel = header.fetch_channel(meta, s.work_dir / "channels", s) \
        if spec.platform == "youtube" and (video or spec.layout == "titulo-video") else None

    # Pasada 1: descargar tramos y detectar TODAS las cámaras posibles de cada clip
    todo: list[dict] = []
    done: dict[int, dict] = {}
    for rank, p in enumerate(plans, start=1):
        progress("Detectando cámara", (rank - 1) / max(len(plans), 1))
        name = f"clip_{rank:02d}_{slugify(p.title or f'momento-{fmt_ts(p.start)}')}"
        final = out_dir / f"{name}.mp4"
        if final.exists():
            done[rank] = {"file": final.name, **_clip_info(p, meta)}
            continue
        pad = 6.0
        sec_req = max(0.0, p.start - pad)
        # Caché por rango de tiempo (no por índice: los índices cambian entre ejecuciones)
        section = vdir / f"sec_{int(sec_req)}_{int(p.end + pad)}.mp4"
        was_cached = section.exists()
        get_section(sec_req, p.end + pad, section)
        true_start, ok = align.section_true_start(wav, section, sec_req, s)
        if not ok and was_cached:
            log.info("Tramo en caché no coincide con el audio; se vuelve a descargar")
            section.unlink(missing_ok=True)
            get_section(sec_req, p.end + pad, section)
            true_start, ok = align.section_true_start(wav, section, sec_req, s)
        offset = p.start - true_start
        # Cámara: se detecta en cada clip (hay streamers que la mueven según la escena)
        times = [offset + 0.5 + k * max(p.duration - 1, 1) / 12 for k in range(12)]
        cands = facecam.resolve_all(spec.facecam, section, s, times)
        todo.append({"rank": rank, "plan": p, "name": name, "final": final, "section": section,
                     "offset": offset, "cands": cands})

    # Pasada 2: si hay varias cámaras (streamer + invitado), elegir la del streamer por su cara
    handle = meta.get("channel_handle") or meta.get("uploader") or "canal"
    ref_path = s.work_dir / "channels" / f"{spec.platform}_{slugify(str(handle), 60)}.npy"
    ref = facecam.load_reference(ref_path)
    picks, streamer_emb = facecam.pick_streamer([t["cands"] for t in todo], ref)
    if spec.facecam == "auto" and not video:  # en videos la cara "estimada" puede ser cualquiera
        facecam.save_reference(ref_path, streamer_emb, ref)
    for t, det in zip(todo, picks):
        if len(t["cands"]) > 1 and det is not None:
            log.info("Clip %d: %d cámaras en pantalla; se usa %s", t["rank"], len(t["cands"]),
                     det.cam.to_pct())
        t["det"] = det

    # Pasada 3: render
    last_det: facecam.Detection | None = None
    for i, t in enumerate(todo):
        progress("Renderizando", i / max(len(todo), 1))
        rank, p, name, final = t["rank"], t["plan"], t["name"], t["final"]
        section, offset, det = t["section"], t["offset"], t["det"]
        if det is None and spec.facecam != "ninguna" and last_det is not None and last_det.exact:
            log.info("Facecam no encontrada en este clip; se reutiliza la del clip anterior")
            det = last_det
        if det is not None and det.exact:
            last_det = det
        n_chat = sum(1 for m in msgs if p.start <= m[0] < p.end)
        has_chat = chat_crop is not None or n_chat >= 3
        forced = ""
        if video:
            forced, det = video_layout(det)
        layout = forced or render.choose_layout(spec.layout, det is not None, has_chat)
        if not forced and det is not None and det.cam.w * det.cam.h >= render.FULLSCREEN_CAM_AREA:
            # La "facecam" es casi todo el frame (IRL): partirlo en cámara + juego repetiría la
            # misma imagen dos veces → recorte vertical centrado en la cara.
            log.info("Cámara a pantalla completa (%s): recorte vertical centrado en la cara",
                     det.cam.to_pct())
            layout = "center-crop"
        geo = render.geometry(layout, det.cam if det else None, s.out_width, s.out_height,
                              promo=bar is not None)
        crop_track: list[tuple[float, float, bool]] = []
        if layout == "center-crop" and spec.facecam in ("auto", *facecam.PRESETS):
            # Videos editados: la persona cambia de sitio entre planos → recorte por plano
            try:
                crop_track = facecam.track(section, s, offset, p.duration)
            except Exception as e:  # noqa: BLE001
                log.warning("No se pudo seguir la cara por plano (se usa el recorte fijo): %s", e)
        log.info("Clip %d: layout %s (cámara %s, chat %s)", rank, layout,
                 det.cam.to_pct() if det else "no", "recorte" if chat_crop else f"{n_chat} msgs")
        dbg = {"cam": det.cam} if det else {}
        if chat_crop:
            dbg["chat"] = chat_crop
        facecam.save_debug(section, offset + 1, dbg, job_dir / "deteccion" / f"clip_{rank:02d}.jpg", s)

        extra_styles, extra_events = {}, []
        chat_video = None
        if geo.chat is not None and chat_crop is None and s.chat_emotes:
            try:  # panel dibujado con Pillow, con emotes como imagen
                chat_video = chatpanel.render_video(
                    msgs, p.start, p.end, geo.chat, s.fonts_dir, vdir / f"chat_{p.idx:02d}.mp4",
                    str(s.ffmpeg_bin), spec.platform, emote_map, s.work_dir / "channels", chat_style)
            except Exception as e:  # noqa: BLE001
                log.warning("Panel de chat con emotes falló (se usa el de texto): %s", e)
        if geo.chat is not None and chat_crop is None and chat_video is None:
            extra_styles, extra_events = chatpanel.build_events(msgs, p.start, p.end, geo.chat,
                                                                s.fonts_dir, chat_style)
        if layout == "titulo-video" and channel is not None:
            h_styles, h_events = header.ass_events(channel, p.title or p.hook, s.out_width, p.duration)
            extra_styles = {**extra_styles, **h_styles}
            extra_events = [*extra_events, *h_events]
        if bar is not None and geo.promo_y is not None:
            p_styles, p_events = promo.ass_events(bar, geo.promo_y, s.out_width, p.duration)
            extra_styles = {**extra_styles, **p_styles}
            extra_events = [*extra_events, *p_events]
        rel_words = [Word(start=w.start - p.start, end=w.end - p.start, text=w.text) for w in p.words]
        style = captions.CaptionStyle(font=s.caption_font, y=geo.caption_y,
                                      words_per_chunk=s.caption_words_per_chunk)
        ass = captions.build_ass(rel_words, vdir / f"captions_{p.idx:02d}.ass", style=style,
                                 hook="" if layout == "titulo-video" else p.hook, hook_y=geo.hook_y, clip_duration=p.duration,
                                 extra_styles=extra_styles, extra_events=extra_events)
        render.render_clip(src=section, out=vdir / f"{name}.mp4", offset=offset,
                           duration=p.duration, geo=geo, cam=det.cam if det else None,
                           face=det.face if det else None, ass_path=ass, s=s,
                           chat_crop=chat_crop if geo.chat is not None else None, promo=bar,
                           avatar=channel.avatar if channel is not None else None,
                           chat_video=chat_video, track=crop_track or None)
        shutil.move(str(vdir / f"{name}.mp4"), final)
        done[rank] = {"file": final.name, **_clip_info(p, meta), "layout": layout,
                      "facecam": det.cam.to_pct() if det else "",
                      "aviso": "" if forced else _facecam_warning(spec.facecam, det, spec.layout)}
        if not s.keep_work_files:
            section.unlink(missing_ok=True)
    return [done[r] for r in sorted(done)]


def _facecam_warning(spec_facecam: str, det: "facecam.Detection | None", layout: str) -> str:
    """Aviso (clips.json) cuando la cámara se adivinó. Vacío si no hay duda.
    `layout` es el pedido (no el elegido: sin cámara se pasa solo a juego-chat)."""
    if spec_facecam != "auto" or layout in ("juego-chat", "blur-fit"):
        return ""  # cámara puesta a mano, o un layout que no usa cámara
    if det is None:
        return "⚠️ no se encontró la cámara: revisar o marcar facecam"
    if not det.exact:
        return f"⚠️ cámara estimada sin marco claro ({det.cam.to_pct()}): revisar facecam"
    return ""


def _clip_info(p: ClipPlan, meta: dict) -> dict:
    url = meta.get("webpage_url", "")
    ts_url = url
    # Directo de YouTube con más de 12 h: el análisis empieza donde empieza el DVR
    t = int(p.start + float(meta.get("time_offset") or 0))
    if "youtube" in url or "youtu.be" in url:
        ts_url = f"{url}{'&' if '?' in url else '?'}t={t}"
    elif "twitch.tv" in url:
        ts_url = f"{url}?t={t // 3600}h{(t % 3600) // 60}m{t % 60}s"
    return {"title": p.title, "hook": p.hook, "hashtags": p.hashtags, "reason": p.reason,
            "destacado": p.standout, "metricas": p.metrics,
            "score": p.score, "start": fmt_ts(p.start), "end": fmt_ts(p.end),
            "duration_s": round(p.duration, 1), "source_at": ts_url}


def _write_summary(out_dir: Path, spec: JobSpec, meta: dict, results: list[dict]) -> None:
    write_json(out_dir / "clips.json", {"job": spec.model_dump(), "vod": meta.get("title"),
                                        "clips": results})
    lines = [f"VOD: {meta.get('title')} ({meta.get('webpage_url')})", ""]
    for r in results:
        flag = "" if r.get("destacado", True) else "  (relleno: no pasó el umbral de calidad, revisar antes de subir)"
        lines += [f"▶ {r['file']}{flag}", f"  Título: {r['title']}",
                  f"  Hashtags: {' '.join(r['hashtags'])}",
                  f"  Momento: {r['start']} → {r['end']} ({r['duration_s']} s)  {r['source_at']}",
                  f"  Por qué: {r['reason']}", ""]
    (out_dir / "LEEME.txt").write_text("\n".join(lines), encoding="utf-8")


LANG_PROBES = (0.2, 0.4, 0.6, 0.8)  # partes del audio donde se escucha el idioma (30 s cada una)


def detect_language(wav: Path, meta: dict, job_dir: Path, s: Settings) -> str:
    """Idioma del stream con Whisper (columna `idioma` = auto). Se cachea en idioma.json."""
    path = job_dir / "idioma.json"
    if path.exists():
        return read_json(path)["idioma"]
    dur = float(meta.get("duration") or 0)
    if dur <= 0:
        try:
            with wave.open(str(wav)) as wf:
                dur = wf.getnframes() / float(wf.getframerate())
        except (wave.Error, OSError, EOFError):
            dur = 0.0
    votes: list[tuple[str, float]] = []
    probe = job_dir / "idioma_probe.wav"
    for frac in LANG_PROBES if dur > 60 else (0.0,):
        try:
            ingest.extract_wav(wav, probe, s, start=dur * frac, duration=30)
            v = transcribe.detect_chunk(probe, s)
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo detectar el idioma en %.0f s: %s", dur * frac, e)
            v = None
        if v:
            votes.append(v)
    probe.unlink(missing_ok=True)
    lang = transcribe.pick_language(votes)
    log.info("Idioma detectado: %s (%s)", lang, ", ".join(f"{a} {p:.2f}" for a, p in votes) or "sin datos")
    write_json(path, {"idioma": lang, "votos": votes})
    return lang


# ---------------------------------------------------------------- entrada principal
def run_job(spec: JobSpec, s: Settings, progress: ProgressFn = _noop) -> dict:
    t0 = time.time()
    job_dir = s.work_dir / spec.job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json(job_dir / "spec.json", spec.model_dump())
    log.info("== Job %s: %s (%s, %s clips, layout %s, facecam %s, chat %s, promo %s)", spec.job_id,
             spec.url, spec.language, spec.n_clips or "auto", spec.layout, spec.facecam, spec.chat,
             spec.promo)

    progress("Leyendo VOD", 0.0)
    meta = ingest.fetch_metadata(spec.url, job_dir, s)
    log.info("VOD: %s — %s", meta.get("title"), fmt_ts(meta.get("duration") or 0))

    if meta.get("live"):
        log.info("Directo en curso (congelado a las %s UTC, %s emitido)",
                 str(meta.get("live_snapshot_at", ""))[11:16], fmt_ts(meta.get("duration") or 0))
    progress("Descargando audio", 0.0)
    media_url = meta.get("media_url") or spec.url
    wav = live.download_audio(meta, job_dir, s) if meta.get("live") \
        else ingest.download_audio(media_url, job_dir, s)

    if spec.language == "auto":
        progress("Detectando idioma", 0.0)
        spec = spec.model_copy(update={"language": detect_language(wav, meta, job_dir, s)})
        write_json(job_dir / "spec.json", spec.model_dump())

    progress("Detectando momentos", 0.0)
    cands = stage_signals(spec, meta, wav, job_dir, s)
    if not cands and live.previous_coverage(s, spec.platform, meta, spec.job_id)[0] <= 0:
        raise RuntimeError("No se detectaron momentos candidatos (¿VOD vacío o sin audio?)")
    # (en una ronda de un directo puede no haber nada nuevo: se termina con 0 clips)

    words = stage_transcribe(spec, cands, wav, job_dir, s, progress)
    plans = stage_curate(spec, cands, words, job_dir, s, progress, meta)

    date = datetime.now().strftime("%Y-%m-%d")
    out_dir = s.output_dir / f"{date}_{spec.job_id}_{slugify(meta.get('uploader') or 'vod', 20)}"
    existing = list(s.output_dir.glob(f"*_{spec.job_id}_*"))
    if existing:
        out_dir = existing[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    results = stage_render(spec, meta, plans, wav, job_dir, out_dir, s, progress)
    _write_summary(out_dir, spec, meta, results)
    live.register_round(s, spec.platform, meta, spec.job_id, [(p.start, p.end) for p in plans])

    if not s.keep_work_files:
        wav.unlink(missing_ok=True)
    elapsed = time.time() - t0
    log.info("== Job %s listo en %.0f s → %s", spec.job_id, elapsed, out_dir)
    progress("Listo", 1.0)
    return {"folder": str(out_dir), "folder_name": out_dir.name, "clips": results,
            "streamer": meta.get("uploader") or "", "idioma": spec.language,
            "elapsed_s": round(elapsed), "live": bool(meta.get("live"))}
