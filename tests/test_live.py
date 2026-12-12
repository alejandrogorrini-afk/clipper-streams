"""Directos en curso (live.py): playlists congeladas, rondas y selección sin repetir clips."""

import time

from clipper import live
from clipper.config import Settings
from clipper.models import JobSpec

TWITCH_EVENT = """#EXTM3U
#EXT-X-VERSION:6
#EXT-X-TARGETDURATION:10
#EXT-X-PLAYLIST-TYPE:EVENT
#EXT-X-MEDIA-SEQUENCE:0
#EXT-X-MAP:URI="init-0.mp4"
#EXT-X-PROGRAM-DATE-TIME:2026-11-18T10:36:53.450Z
#EXTINF:10.000,
0.mp4
#EXTINF:10.000,
1.mp4
#EXT-X-MAP:URI="init-1.mp4"
#EXTINF:4.500,
2-muted.mp4
"""

MASTER = """#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=9072504,CODECS="avc1.64002A,mp4a.40.2",RESOLUTION=1920x1080
1080p60/playlist.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=3485563,CODECS="avc1.4D401F,mp4a.40.2",RESOLUTION=1280x720
720p60/playlist.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=1490563,CODECS="avc1.4D401F,mp4a.40.2",RESOLUTION=852x480
480p30/playlist.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=160000,CODECS="mp4a.40.2"
audio_only/playlist.m3u8
"""


def test_parse_event_playlist_is_frozen_with_absolute_urls():
    base = "https://cdn.example/abc/1080p60/index-dvr.m3u8"
    pl = live.parse_m3u8(TWITCH_EVENT, base)
    assert not pl["ended"]  # EVENT sin ENDLIST: yt-dlp esperaría segmentos nuevos
    assert [s[0] for s in pl["segs"]] == [0.0, 10.0, 20.0]
    assert pl["segs"][2][2] == "https://cdn.example/abc/1080p60/2-muted.mp4"
    # cada segmento lleva su init vigente (Twitch puede cambiarlo a mitad)
    assert pl["segs"][0][3].endswith("/init-0.mp4") and pl["segs"][2][3].endswith("/init-1.mp4")
    assert pl["init"].endswith("/init-0.mp4")
    assert live.duration_of(pl) == 24.5
    assert [s[0] for s in live.slice_segments(pl, 12, 21)] == [10.0, 20.0]


def test_master_variants():
    vs = live.parse_master(MASTER, "https://stream.example/x/media/hls/master.m3u8")
    assert vs[0]["url"] == "https://stream.example/x/media/hls/1080p60/playlist.m3u8"
    assert vs[-1]["audio_only"] and not vs[0]["audio_only"]
    assert live.pick_variant(vs, 1080)["height"] == 1080
    assert live.pick_variant(vs, 720)["height"] == 720
    assert live.pick_variant(vs, 240)["height"] == 480  # ninguna cabe → la más chica de video


def test_twitch_channel_url():
    assert live.twitch_channel("https://www.twitch.tv/Alexby11") == "alexby11"
    assert live.twitch_channel("twitch.tv/ibai?sr=a") == "ibai"
    assert live.twitch_channel("https://www.twitch.tv/videos/123") is None
    assert live.twitch_channel("https://www.twitch.tv/ibai/clip/abc") is None


def test_round_job_ids():
    assert live.round_job_id("abc123", 2) == "abc123-r2"
    assert live.round_job_id("abc123-r2", 3) == "abc123-r3"


def test_rounds_skip_reviewed_part_and_previous_clips(tmp_path):
    s = Settings(work_dir=tmp_path, live_follow_min=30)
    meta = {"id": "v42", "live": True, "duration": 3600.0, "webpage_url": "https://www.twitch.tv/videos/42"}
    assert live.previous_coverage(s, "twitch", meta, "j1") == (0.0, [])
    live.register_round(s, "twitch", meta, "j1", [(100.0, 140.0), (2000.0, 2045.5)])
    # la misma ronda re-ejecutada no se salta a sí misma
    assert live.previous_coverage(s, "twitch", meta, "j1") == (0.0, [])
    until, clips = live.previous_coverage(s, "twitch", {**meta, "duration": 7200.0}, "j1-r2")
    assert until == 3600.0 and clips == [[100.0, 140.0], [2000.0, 2045.5]]
    # el VOD ya terminado (sin "live") sigue usando el registro: la última ronda no repite
    until, _ = live.previous_coverage(s, "twitch", {"id": "v42", "duration": 9000.0}, "j1-r3")
    assert until == 3600.0


def test_youtube_rounds_use_stream_timeline(tmp_path):
    """Directo de YouTube de más de 12 h: el análisis empieza donde empieza el DVR (time_offset);
    el VOD terminado empieza en 0 → las rondas se pasan a su línea de tiempo."""
    s = Settings(work_dir=tmp_path)
    meta = {"id": "abc", "live": True, "duration": 3600.0, "time_offset": 7200.0}
    live.register_round(s, "youtube", meta, "y1", [(10.0, 40.0)])
    until, clips = live.previous_coverage(s, "youtube", {"id": "abc", "duration": 20000.0}, "y1-r2")
    assert until == 10800.0 and clips == [[7210.0, 7240.0]]


def test_vod_without_live_rounds_is_not_registered(tmp_path):
    s = Settings(work_dir=tmp_path)
    live.register_round(s, "twitch", {"id": "v1", "duration": 100.0}, "j", [(1.0, 2.0)])
    assert not (tmp_path / "live").exists()


def test_follow_schedule(tmp_path):
    s = Settings(work_dir=tmp_path, live_follow_min=30)
    meta = {"id": "v42", "live": True, "duration": 3600.0, "webpage_url": "https://www.twitch.tv/videos/42"}
    spec = JobSpec(job_id="j1", url="https://www.twitch.tv/alexby11").model_dump()
    live.register_round(s, "twitch", meta, "j1", [])
    nxt = live.schedule_follow(s, "twitch", meta, spec)
    # la siguiente ronda usa el link del VOD (sirve también cuando el directo ya terminó)
    assert nxt == "j1-r2"
    assert live.due_follows(s) == []  # todavía no toca
    reg_path = tmp_path / "live" / "twitch_42.json"
    reg = live.read_json(reg_path)
    reg["follow"]["next_at"] = time.time() - 1
    live.write_json(reg_path, reg)
    due = live.due_follows(s)
    assert len(due) == 1 and due[0][1]["url"] == "https://www.twitch.tv/videos/42"
    assert JobSpec(**due[0][1]).job_id == "j1-r2"
    live.clear_follow(reg_path)
    assert live.due_follows(s) == []
    # VOD terminado o seguimiento apagado → no se agenda nada
    assert live.schedule_follow(s, "twitch", {**meta, "live": False}, spec) is None
    assert live.schedule_follow(Settings(work_dir=tmp_path, live_follow_min=0), "twitch", meta, spec) is None


def test_select_clips_skips_blocked_and_no_filler_in_rounds():
    from clipper.models import ClipPlan
    from clipper.pipeline import select_clips

    s = Settings()
    plans = [ClipPlan(idx=i, start=i * 100, end=i * 100 + 30, score=sc)
             for i, sc in enumerate([0.9, 0.8, 0.5])]
    q = {0: {"laugh": 9, "has_chat": True}, 1: {"laugh": 9, "has_chat": True}}
    spec = JobSpec(url="https://www.twitch.tv/videos/1")
    got = select_clips(plans, q, spec, s, vod_s=3600, blocked=[[90.0, 135.0]])
    assert [p.idx for p in got] == [0, 2]  # el 1 ya salió en una ronda anterior; el 2 es relleno
    got = select_clips(plans, q, spec, s, vod_s=3600, blocked=[[90.0, 135.0]], min_clips=0)
    assert [p.idx for p in got] == [0]  # en rondas no se agrega relleno
