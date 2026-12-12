"""Descarga del chat replay. Devuelve una lista de (segundo_del_vod, texto, autor, color).

- YouTube: subtítulo `live_chat` vía yt-dlp (solo VODs de directos).
- Twitch: GraphQL público (el mismo método que usa TwitchDownloader).
- Kick: API pública del canal (ver kick.py).

Todas las fuentes son "best effort": si fallan, el pipeline sigue sin chat.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yt_dlp

from .config import Settings
from .ingest import _base_opts
from .utils import read_json, write_json

log = logging.getLogger(__name__)

Message = tuple  # (t: float, texto: str, autor: str, color: str "#rrggbb" o ""[, emotes Twitch {nombre: id}])

TWITCH_GQL = "https://gql.twitch.tv/gql"
TWITCH_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"  # client id público de la web de Twitch
TWITCH_COMMENTS_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"


def fetch_chat(platform: str, url: str, meta: dict, job_dir: Path, s: Settings) -> list[Message]:
    path = job_dir / "chat.json"
    if path.exists():
        cached = [tuple(m) for m in read_json(path)]
        # Cachés antiguas guardaban solo (t, texto): sin autores no se puede dibujar el chat
        if not cached or len(cached[0]) >= 4:
            return cached
        log.info("Caché de chat sin autores; se vuelve a descargar")
    msgs: list[Message] = []
    try:
        if platform == "youtube":
            msgs = _youtube_chat(url, meta, job_dir, s)
        elif platform == "twitch":
            msgs = _twitch_chat(str(meta["id"]).lstrip("v"), meta.get("duration") or 0)
        elif platform == "kick":
            from . import kick

            msgs = kick.fetch_chat(meta)
        else:
            log.info("Chat replay no soportado para %s; se omite", platform)
    except Exception as e:  # noqa: BLE001 - el chat es opcional
        log.warning("No se pudo descargar el chat (%s). Se continúa sin chat.", e)
        msgs = []
    msgs.sort(key=lambda m: m[0])
    write_json(path, msgs)
    log.info("Chat: %d mensajes", len(msgs))
    return msgs


# ---------------------------------------------------------------- YouTube
def _youtube_chat(url: str, meta: dict, job_dir: Path, s: Settings) -> list[Message]:
    if not meta.get("has_live_chat"):
        log.info("El vídeo de YouTube no tiene chat replay")
        return []
    opts = _base_opts(s) | {
        "skip_download": True,
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],
        "outtmpl": str(job_dir / "yt_chat.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = list(job_dir.glob("yt_chat*.live_chat.json"))
    if not files:
        return []
    out = parse_youtube_live_chat(files[0])
    files[0].unlink(missing_ok=True)
    return out


def parse_youtube_live_chat(path: Path) -> list[Message]:
    out: list[Message] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            replay = obj.get("replayChatItemAction") or {}
            try:
                t = int(replay.get("videoOffsetTimeMsec", 0)) / 1000.0
            except (TypeError, ValueError):
                continue
            for action in replay.get("actions", []):
                item = (action.get("addChatItemAction") or {}).get("item") or {}
                r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if not r:
                    continue
                parts = []
                for run_ in (r.get("message") or {}).get("runs", []):
                    if "text" in run_:
                        parts.append(run_["text"])
                    elif "emoji" in run_:
                        sc = (run_["emoji"].get("shortcuts") or [""])[0]
                        parts.append(sc)
                author = ((r.get("authorName") or {}).get("simpleText") or "").lstrip("@")
                out.append((t, " ".join(parts), author, ""))
    return out


# ---------------------------------------------------------------- Twitch
def _twitch_page(client: httpx.Client, video_id: str, offset: float | None,
                 cursor: str | None) -> dict:
    variables: dict = {"videoID": video_id}
    if cursor:
        variables["cursor"] = cursor
    else:
        variables["contentOffsetSeconds"] = int(offset or 0)
    body = [{
        "operationName": "VideoCommentsByOffsetOrCursor",
        "variables": variables,
        "extensions": {"persistedQuery": {"version": 1, "sha256Hash": TWITCH_COMMENTS_HASH}},
    }]
    r = client.post(TWITCH_GQL, json=body)
    r.raise_for_status()
    data = r.json()[0]
    if data.get("errors"):
        raise RuntimeError(str(data["errors"])[:300])
    return ((data.get("data") or {}).get("video") or {}).get("comments") or {}


def _twitch_segment(video_id: str, start: float, end: float) -> list[Message]:
    """Recorre el chat desde `start` hasta `end`. Usa cursor; si Twitch lo bloquea, avanza por offset."""
    out: list[Message] = []
    headers = {"Client-Id": TWITCH_CLIENT_ID, "User-Agent": "Mozilla/5.0"}
    with httpx.Client(headers=headers, timeout=20) as client:
        offset, cursor, use_cursor = start, None, True
        last_seen = -1.0
        for _ in range(100000):
            try:
                page = _twitch_page(client, video_id, offset, cursor if use_cursor else None)
            except RuntimeError:
                if use_cursor and cursor:
                    use_cursor, cursor = False, None
                    continue
                raise
            edges = page.get("edges") or []
            if not edges:
                break
            for e in edges:
                n = e.get("node") or {}
                t = float(n.get("contentOffsetSeconds") or 0)
                if t <= last_seen and not use_cursor:
                    continue
                msg = n.get("message") or {}
                frags = msg.get("fragments") or []
                author = (n.get("commenter") or {}).get("displayName") or ""
                # Emotes nativos de Twitch {nombre: id} para dibujarlos como imagen
                emo = {f.get("text", "").strip(): (f.get("emote") or {}).get("emoteID")
                       for f in frags if (f.get("emote") or {}).get("emoteID")}
                out.append((t, "".join(f.get("text", "") for f in frags), author,
                            msg.get("userColor") or "", *([emo] if emo else [])))
            t_last = float((edges[-1].get("node") or {}).get("contentOffsetSeconds") or 0)
            last_seen = max(last_seen, t_last)
            if t_last >= end:
                break
            has_next = (page.get("pageInfo") or {}).get("hasNextPage")
            if not has_next:
                break
            if use_cursor:
                cursor = edges[-1].get("cursor")
                if not cursor:
                    use_cursor = False
            if not use_cursor:
                offset = max(t_last, offset + 1)
    return [m for m in out if start <= m[0] < end]


def _twitch_chat(video_id: str, duration: float) -> list[Message]:
    if duration <= 0:
        return _twitch_segment(video_id, 0, 10**7)
    workers = int(min(24, max(8, duration // 1200)))
    seg = duration / workers
    bounds = [(i * seg, (i + 1) * seg if i < workers - 1 else duration + 1) for i in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda b: _twitch_segment(video_id, *b), bounds))
    return [m for p in parts for m in p]


def fetch_twitch_clip_offsets(meta: dict, s: Settings) -> list[float]:
    """Clips creados por viewers sobre este VOD (requiere credenciales Helix gratuitas)."""
    if not (s.twitch_client_id and s.twitch_client_secret):
        return []
    try:
        with httpx.Client(timeout=20) as c:
            tok = c.post("https://id.twitch.tv/oauth2/token", params={
                "client_id": s.twitch_client_id, "client_secret": s.twitch_client_secret,
                "grant_type": "client_credentials"}).json()["access_token"]
            h = {"Client-Id": s.twitch_client_id, "Authorization": f"Bearer {tok}"}
            vid = str(meta["id"]).lstrip("v")
            v = c.get("https://api.twitch.tv/helix/videos", params={"id": vid}, headers=h).json()
            video = v["data"][0]
            offsets: list[float] = []
            cursor = None
            for _ in range(50):
                params = {"broadcaster_id": video["user_id"], "started_at": video["created_at"],
                          "first": 100}
                if cursor:
                    params["after"] = cursor
                r = c.get("https://api.twitch.tv/helix/clips", params=params, headers=h).json()
                for clip in r.get("data", []):
                    if clip.get("video_id") == vid and clip.get("vod_offset") is not None:
                        offsets.append(float(clip["vod_offset"]) + float(clip.get("duration", 30)) / 2)
                cursor = (r.get("pagination") or {}).get("cursor")
                if not cursor:
                    break
            log.info("Twitch: %d clips de viewers en este VOD", len(offsets))
            return offsets
    except Exception as e:  # noqa: BLE001
        log.warning("No se pudieron obtener clips de Twitch: %s", e)
        return []


# ---------------------------------------------------------------- comentarios con minuto (YouTube)
_TS_RE = None


def parse_timestamps(text: str, max_t: float) -> list[float]:
    """'1:02:11 jaja', 'a los 46:31 grita' → [3731.0, 2791.0] (segundos dentro del VOD)."""
    import re

    global _TS_RE
    if _TS_RE is None:
        _TS_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")
    out = []
    for h, m, sec in _TS_RE.findall(text or ""):
        if int(sec) >= 60 or (h and int(m) >= 60):
            continue
        t = int(h or 0) * 3600 + int(m) * 60 + int(sec)
        if 0 < t <= max_t:
            out.append(float(t))
    return out


def fetch_comment_points(platform: str, url: str, meta: dict, job_dir: Path, s: Settings,
                         max_comments: int = 1500) -> list[tuple[float, float, str]]:
    """Momentos que los espectadores marcan en los comentarios de YouTube ("46:31 grita 😂").
    [(segundo, peso, texto)]; peso = 1 + log(1 + likes). Es la mejor señal cuando el VOD no tiene
    chat replay (los streams grandes de YouTube a menudo no lo tienen)."""
    import math

    if platform != "youtube" or meta.get("live"):  # un directo en curso no tiene comentarios con minuto
        return []
    path = job_dir / "yt_comments.json"
    if path.exists():
        return [tuple(p) for p in read_json(path)]
    pts: list[tuple[float, float, str]] = []
    try:
        opts = _base_opts(s) | {"skip_download": True, "getcomments": True, "extractor_args": {
            "youtube": {"max_comments": [str(max_comments), "all", "0", "0"], "comment_sort": ["top"]}}}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        dur = float(meta.get("duration") or info.get("duration") or 0)
        for c in info.get("comments") or []:
            text = c.get("text") or ""
            w = 1.0 + math.log1p(max(int(c.get("like_count") or 0), 0))
            for t in parse_timestamps(text, dur):
                pts.append((t, round(w, 2), text[:120].replace("\n", " ")))
    except Exception as e:  # noqa: BLE001 - señal opcional
        log.warning("No se pudieron leer los comentarios de YouTube: %s", e)
    write_json(path, pts)
    log.info("Comentarios de YouTube con minuto: %d", len(pts))
    return pts


def comment_score(points: list[tuple], start: float, end: float) -> float:
    """Peso de los comentarios que señalan este tramo (un comentario suele citar el inicio
    del momento, así que se mira desde un poco antes)."""
    return sum(p[1] for p in points if start - 15 <= p[0] <= end)


def comments_summary(points: list[tuple], start: float, end: float, k: int = 6) -> str:
    """Para el LLM, con el segundo (relativo a la ventana) que cita cada comentario."""
    sel = sorted((p for p in points if start <= p[0] <= end), key=lambda p: -p[1])[:k]
    return "; ".join(f'[second {p[0] - start:.0f}] "{p[2][:90]}"' for p in sel)
