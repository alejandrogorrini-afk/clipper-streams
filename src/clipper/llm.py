"""Curación de clips con un LLM local (Ollama) usando salida estructurada (JSON Schema)."""

from __future__ import annotations

import logging

import httpx
from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .models import Candidate, Word

log = logging.getLogger(__name__)


class LLMVerdict(BaseModel):
    # Rúbrica: preguntas concretas (un modelo de 8-14B las responde mucho mejor que un "puntúa 1-10",
    # que en las pruebas daba 7-8 a casi todo). El puntaje lo calcula `rubric_score`.
    what_happens: str = Field(description="One concrete sentence: what actually happens")
    stream_management: bool = Field(description="Mostly OBS/audio setup, asking for likes/subs/clips, "
                                    "reading codes or donations, polls, talking about the stream itself")
    explaining_or_logistics: bool = Field(description="Mostly explaining rules, planning, calm negotiation, "
                                          "small talk")
    idle_or_reading_chat: bool = Field(description="Long silences (see [silence] marks) where the streamer "
                                       "is quiet, just reading/watching chat, AFK, or nothing happens")
    has_payoff: bool = Field(description="There is a clear punchline, fail, twist, betrayal, rage burst, "
                             "absurd reveal or climax")
    standalone: bool = Field(description="A stranger understands and enjoys it without prior context")
    funny: int = Field(ge=0, le=3, description="0 not funny, 1 mildly, 2 funny, 3 hilarious")
    intensity: int = Field(ge=0, le=3, description="0 calm talk, 1 lively, 2 heated/exciting, "
                           "3 explosive (screaming, chaos, shootout)")
    start: float = Field(description="Clip start second, relative to the window")
    end: float = Field(description="Clip end second, relative to the window")
    title: str = Field(description="Short catchy title for Shorts/TikTok")
    hook: str = Field(description="2-6 word hook shown on screen at the start")
    hashtags: list[str] = Field(description="3-6 hashtags without spaces")
    reason: str = Field(description="Why this moment works (1 sentence)")


def rubric_score(v: LLMVerdict) -> float:
    """0-1. Ojo: con qwen3 8b/14b esta rúbrica discrimina poco (6/10 y 5/10 en la evaluación);
    sirve sobre todo para hundir lo aburrido. La señal fuerte es la risa del chat."""
    s = (2.0 * v.funny + 1.5 * v.intensity + 3.0 * v.has_payoff + 1.5 * v.standalone
         - 6.0 * v.stream_management - 3.0 * v.explaining_or_logistics - 4.0 * v.idle_or_reading_chat)
    return min(max((s + 3.0) / 16.5, 0.0), 1.0)


VIDEO_NOTE = """
IMPORTANT: this is NOT a live stream. It is an edited YouTube video (vlog, reaction, sketch, gameplay
video) by a creator/YouTuber. There is NO live chat: never say that chat or viewers reacted, laughed or
commented in real time, and never write "chat" or "stream" in the title, hook or reason. Call the person
"the creator" (or by name). Edited videos are dense: prefer a moment with a clear payoff or a funny line
that works on its own. Timestamped comments (if given) are the only audience evidence."""

SYSTEM_PROMPT = """You are a senior short-form video editor for live streams (gaming, IRL, just chatting).
Stream topic: {topic}.
You receive a transcript window from a stream VOD (second offsets relative to the window start; the streamer's mic,
other players' voices may appear) and a summary of how the live chat reacted (most repeated messages with counts).

1. Answer the analysis fields honestly and concretely. Most moments in a long stream are NOT clip-worthy:
   stream management (OBS/audio setup, asking for likes/subs/clips, reading codes or donations, polls),
   explaining rules, calm negotiation and small talk are boring even if chat is busy.
   Chat full of laughter (KEKW, LUL, LMAO, jaja, ICANT, custom laughing emotes) is strong evidence of a funny moment.
   Viewers' timestamped comments (if given) are strong evidence too: people remembered this moment.
   The [second N] of a comment is where the remembered moment STARTS: the clip must include from a
   few seconds before second N through the reaction.
   If there is "no chat data", NEVER claim that chat reacted or laughed: you cannot know it.
   A sparse transcript is NOT evidence of action: do not invent what you cannot see.
   [silence N s] marks a stretch where nobody talks: if the streamer is just silently reading chat or
   staring after the moment, that part is dead air. Chat laughing during a silent stretch usually means
   they are laughing at chat messages, not at something in the stream.
2. Choose the best sub-range [start, end] inside the window:
   - Duration MUST be between {dur_min:.0f} and {dur_max:.0f} seconds. Aim for about {dur_target:.0f} s:
     include the full setup AND the full reaction. Only go near {dur_min:.0f} s if the moment is truly short.
   - Start right before the setup (a sentence start, not mid-word). Viewers must understand what happens.
   - End right after the payoff/punchline/reaction. Do not leave dead air at the start or the end.
   - The flagged peak is at second {peak:.0f}; the clip should usually contain it.
3. Write in {lang_name}: a punchy title (max 70 chars, may use 1 emoji, NO hashtags in the title,
   no clickbait lies), a hook (2-6 words shown on screen during the first seconds),
   3-6 relevant hashtags (always include the hashtag of the game/topic{tag_hint}, plus e.g. #shorts #fyp),
   and a one-sentence reason."""


def _format_transcript(words: list[Word], offset: float) -> str:
    """Agrupa palabras en frases: '[12.3] texto...' con tiempos relativos a la ventana."""
    lines, cur, cur_t = [], [], None
    prev_end = None
    for w in words:
        gap = (w.start - prev_end) if prev_end is not None else 0
        if cur and (gap > 0.7 or len(cur) >= 14 or cur[-1][-1:] in ".?!"):
            lines.append(f"[{cur_t:6.1f}] {' '.join(cur)}")
            cur, cur_t = [], None
        if gap >= 3.0:
            lines.append(f"[{prev_end - offset:6.1f}] [silence {gap:.0f} s]")
        if cur_t is None:
            cur_t = w.start - offset
        cur.append(w.text)
        prev_end = w.end
    if cur:
        lines.append(f"[{cur_t:6.1f}] {' '.join(cur)}")
    return "\n".join(lines) if lines else "(no speech detected)"


def ollama_available(s: Settings) -> bool:
    try:
        r = httpx.get(f"{s.ollama_url}/api/tags", timeout=3)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        if not any(n.split(":")[0] == s.ollama_model.split(":")[0] for n in names):
            log.warning("Ollama no tiene el modelo %s (instalados: %s)", s.ollama_model, names)
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def judge(cand: Candidate, words: list[Word], *, language: str, dur_min: float, dur_max: float,
          s: Settings, chat_summary: str = "", topic: str = "", topic_tag: str | None = None,
          video: bool = False) -> LLMVerdict | None:
    """`video`: video normal de YouTube (no un directo) → sin chat, el prompt lo dice explícitamente."""
    """Pide al LLM que evalúe y recorte una ventana. `words` en tiempo absoluto del VOD."""
    window_len = cand.end - cand.start
    sys_prompt = SYSTEM_PROMPT.format(
        dur_min=dur_min, dur_max=min(dur_max, window_len), peak=cand.peak - cand.start,
        dur_target=min((dur_min + dur_max) / 2 + (dur_max - dur_min) * 0.15, window_len),
        lang_name="Spanish" if language == "es" else "English",
        topic=topic or "unknown, infer it from the transcript",
        tag_hint=f": {topic_tag}" if topic_tag else ", e.g. #minecraft for Minecraft, #valorant for Valorant")
    if video:
        sys_prompt += "\n" + VIDEO_NOTE
    user = (
        f"Window length: {window_len:.0f} s\n"
        f"Flag reasons: {', '.join(cand.reasons) or 'combined signals'}\n"
        f"{'Audience evidence' if video else 'Chat reaction'}: "
        f"{chat_summary or ('none (edited video, no live chat)' if video else 'no chat data')}\n\nTranscript:\n"
        f"{_format_transcript(words, cand.start)}"
    )
    body = {
        "model": s.ollama_model,
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}],
        "format": LLMVerdict.model_json_schema(),
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    for attempt in range(2):
        try:
            r = httpx.post(f"{s.ollama_url}/api/chat", json=body, timeout=s.ollama_timeout_s)
            r.raise_for_status()
            content = r.json()["message"]["content"]
            return LLMVerdict.model_validate_json(content)
        except (httpx.HTTPError, ValidationError, KeyError) as e:
            log.warning("LLM falló en candidato %d (intento %d): %s", cand.idx, attempt + 1, e)
    return None


def unload(s: Settings) -> None:
    """Libera la VRAM (útil antes de renderizar o de volver a usar Whisper)."""
    try:
        httpx.post(f"{s.ollama_url}/api/generate",
                   json={"model": s.ollama_model, "keep_alive": 0}, timeout=10)
    except Exception:  # noqa: BLE001
        pass
