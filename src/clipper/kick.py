"""Soporte de Kick vía su API pública (el extractor de yt-dlp para VODs de Kick no es fiable).

- Metadatos y URL HLS directa: GET https://kick.com/api/v1/video/<uuid>
- Chat histórico: GET https://kick.com/api/v2/channels/<id>/messages?start_time=ISO
  devuelve ~25 mensajes desde ese instante y un `cursor` que pagina HACIA ATRÁS.
  Para cada segmento del VOD pedimos desde su final y retrocedemos hasta su inicio.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx

log = logging.getLogger(__name__)

API = "https://kick.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def _parse_dt(s: str) -> datetime:
    s = s.replace("Z", "+00:00")
    if "T" not in s:
        s = s.replace(" ", "T")
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def video_uuid(url: str) -> str:
    m = UUID_RE.search(url)
    if not m:
        raise ValueError("No se encontró el identificador del VOD de Kick en el link "
                         "(formato esperado: https://kick.com/<canal>/videos/<uuid>)")
    return m.group(0)


def fetch_video(url: str) -> dict:
    uuid = video_uuid(url)
    r = httpx.get(f"{API}/v1/video/{uuid}", headers=HEADERS, timeout=30)
    r.raise_for_status()
    d = r.json()
    ls = d.get("livestream") or {}
    ch = ls.get("channel") or {}
    return {
        "id": uuid,
        "title": ls.get("session_title") or uuid,
        "uploader": ch.get("slug") or (ch.get("user") or {}).get("username"),
        "duration": float(ls.get("duration") or 0) / 1000.0,
        "extractor": "kick",
        "webpage_url": url,
        "media_url": d.get("source") or ls.get("source"),
        "heatmap": [],
        "has_live_chat": True,
        "kick_channel_id": ls.get("channel_id") or ch.get("id"),
        "kick_start_time": ls.get("start_time"),
        "categories": [c.get("name") for c in (ls.get("categories") or []) if c.get("name")],
    }


def _get(client: httpx.Client, channel_id: int, params: dict) -> dict:
    for attempt in range(4):
        try:
            r = client.get(f"{API}/v2/channels/{channel_id}/messages", params=params)
            if r.status_code == 429:
                raise httpx.HTTPError("429")
            r.raise_for_status()
            return r.json().get("data") or {}
        except httpx.HTTPError:
            if attempt == 3:
                raise
            import time
            time.sleep(1.5 * (attempt + 1))
    return {}


def _segment(channel_id: int, t0: datetime, a: float, b: float) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    end_iso = (t0 + timedelta(seconds=b)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    with httpx.Client(headers=HEADERS, timeout=20) as client:
        data = _get(client, channel_id, {"start_time": end_iso})
        for _ in range(200000):
            msgs = data.get("messages") or []
            oldest = None
            for m in msgs:
                t = (_parse_dt(m["created_at"]) - t0).total_seconds()
                oldest = t if oldest is None else min(oldest, t)
                if a <= t < b:
                    sender = m.get("sender") or {}
                    out[m["id"]] = (t, m.get("content") or "", sender.get("username") or "",
                                    (sender.get("identity") or {}).get("color") or "")
            cursor = data.get("cursor")
            if not msgs or not cursor or (oldest is not None and oldest < a):
                break
            data = _get(client, channel_id, {"cursor": cursor})
    return out


def fetch_chat(meta: dict) -> list[tuple]:
    cid, st, dur = meta.get("kick_channel_id"), meta.get("kick_start_time"), meta.get("duration") or 0
    if not (cid and st and dur):
        return []
    t0 = _parse_dt(st)
    workers = int(min(24, max(8, dur // 1200)))
    seg = dur / workers
    bounds = [(i * seg, (i + 1) * seg) for i in range(workers)]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda ab: _segment(int(cid), t0, *ab), bounds))
    merged: dict[str, tuple] = {}
    for p in parts:
        merged.update(p)
    return sorted(merged.values())
