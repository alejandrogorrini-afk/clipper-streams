"""Subtítulos dinámicos estilo Shorts/TikTok en formato ASS (renderizados por libass en ffmpeg).

Estilo: palabras en MAYÚSCULAS, grupos de 2-3 palabras, la palabra que se está diciendo
resaltada en amarillo y un poco más grande, con un "pop" al aparecer cada grupo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pysubs2

from .models import Word

HIGHLIGHT = "&H0000FFFF&"  # amarillo (formato ASS: &HBBGGRR&)


@dataclass
class CaptionStyle:
    font: str = "Montserrat ExtraBold"
    size: int = 84
    outline: float = 7
    shadow: float = 3
    words_per_chunk: int = 3
    y: int = 1400  # posición vertical del centro del texto (en 1080x1920)


def chunk_words(words: list[Word], max_words: int = 3, max_gap: float = 0.5,
                max_dur: float = 1.8) -> list[list[Word]]:
    chunks: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            too_long = w.end - cur[0].start > max_dur
            punct = cur[-1].text[-1:] in ".?!,;:"
            if len(cur) >= max_words or gap > max_gap or too_long or punct:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\\", "").upper()


def build_ass(words: list[Word], out_path: Path, *, width: int = 1080, height: int = 1920,
              style: CaptionStyle | None = None, hook: str = "", hook_y: int = 360,
              clip_duration: float | None = None, extra_styles: dict | None = None,
              extra_events: list | None = None) -> Path:
    """`words` con tiempos relativos al inicio del clip."""
    st = style or CaptionStyle()
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(width)
    subs.info["PlayResY"] = str(height)
    subs.info["WrapStyle"] = "0"
    subs.info["ScaledBorderAndShadow"] = "yes"

    base = pysubs2.SSAStyle(
        fontname=st.font, fontsize=st.size, bold=True,
        primarycolor=pysubs2.Color(255, 255, 255), outlinecolor=pysubs2.Color(0, 0, 0),
        backcolor=pysubs2.Color(0, 0, 0, 120), outline=st.outline, shadow=st.shadow,
        alignment=pysubs2.Alignment.MIDDLE_CENTER, marginl=60, marginr=60,
    )
    subs.styles["Cap"] = base
    hook_style = base.copy()
    hook_style.fontsize = int(st.size * 0.85)
    hook_style.primarycolor = pysubs2.Color(0, 0, 0)
    hook_style.outlinecolor = pysubs2.Color(255, 255, 255)
    hook_style.outline = 0
    hook_style.borderstyle = 3  # caja opaca detrás del texto
    hook_style.backcolor = pysubs2.Color(255, 255, 255)
    subs.styles["Hook"] = hook_style

    for name, sty in (extra_styles or {}).items():
        subs.styles[name] = sty
    subs.events.extend(extra_events or [])  # capa 0: por debajo de subtítulos y gancho

    words = [w for w in words if w.end > 0 and (clip_duration is None or w.start < clip_duration)]
    chunks = chunk_words(words, st.words_per_chunk)
    pos = f"\\pos({width // 2},{st.y})"
    for ci, chunk in enumerate(chunks):
        next_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else None
        chunk_end = chunk[-1].end + 0.25
        if next_start is not None:
            chunk_end = min(chunk_end, next_start)
        if clip_duration is not None:
            chunk_end = min(chunk_end, clip_duration)
        for wi, w in enumerate(chunk):
            start = max(0.0, chunk[0].start if wi == 0 else w.start)
            end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
            if end - start < 0.04:
                continue
            parts = []
            for wj, other in enumerate(chunk):
                t = _clean(other.text)
                if wj == wi:
                    parts.append(f"{{\\c{HIGHLIGHT}\\fscx112\\fscy112}}{t}{{\\r}}")
                else:
                    parts.append(t)
            prefix = f"{{{pos}"
            if wi == 0:
                prefix += "\\fscx70\\fscy70\\t(0,90,\\fscx100\\fscy100)"
            prefix += "}"
            subs.events.append(pysubs2.SSAEvent(
                start=int(start * 1000), end=int(end * 1000), style="Cap", layer=2,
                text=prefix + " ".join(parts)))

    if hook:
        subs.events.append(pysubs2.SSAEvent(
            start=0, end=2800, style="Hook", layer=3,
            text=f"{{\\pos({width // 2},{hook_y})\\fad(120,250)}}{_clean(hook)}"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(out_path))
    return out_path
