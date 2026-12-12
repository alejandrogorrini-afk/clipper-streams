import numpy as np

from clipper.align import find_offset
from clipper.captions import build_ass, chunk_words
from clipper.models import JobSpec, Word, detect_platform
from clipper.pipeline import slugify, snap_bounds
from clipper.render import build_filter, choose_layout, encoder_args, game_crop, geometry
from clipper.signals import SignalSet, chat_per_second, pick_candidates, robust_z
from clipper.transcribe import parse_whisper_cpp_json
from clipper.facecam import CORNERS, Rect, parse_rect


def W(s, e, t):
    return Word(start=s, end=e, text=t)


def test_platform_and_layout():
    assert detect_platform("https://www.twitch.tv/videos/123") == "twitch"
    assert detect_platform("https://youtu.be/abc") == "youtube"
    assert detect_platform("https://kick.com/x/videos/uuid") == "kick"
    assert choose_layout("auto", True, True) == "cam-juego-chat"
    assert choose_layout("auto", True, False) == "facecam-split"
    assert choose_layout("auto", False, True) == "juego-chat"
    assert choose_layout("auto", False, False) == "blur-fit"
    assert choose_layout("facecam-split", False, True) == "blur-fit"
    assert choose_layout("cam-juego-chat", True, False) == "facecam-split"
    j = JobSpec(url="x", facecam=" Auto ", chat="Sí")
    assert j.facecam == "auto" and j.chat == "auto"
    assert JobSpec(url="x", facecam="0,15,19,14").facecam == "0,15,19,14"
    import pytest
    with pytest.raises(ValueError):
        JobSpec(url="x", facecam="arriba")
    assert JobSpec(url="x", dur_min=50, dur_max=30).dur_max >= 55


def test_pick_candidates_non_overlapping():
    n = 3600
    z = np.zeros(n, dtype=np.float32)
    for p in (500, 520, 1500, 1570, 3000):
        z[p - 3:p + 3] = 8
    ss = SignalSet(n_seconds=n)
    ss.add("x", z, 1.0)
    cands = pick_candidates(ss, n=3, dur_max=60, min_gap=20)
    assert len(cands) == 3
    for a, b in zip(cands, cands[1:]):
        assert a.end <= b.start
    peaks = sorted(int(c.peak) for c in cands)
    assert any(abs(p - 1500) < 5 for p in peaks) and any(abs(p - 3000) < 5 for p in peaks)


def test_chat_reaction_weight_and_delay():
    msgs = [(100, "JAJAJAJA"), (100, "hola"), (100, "collectiblesGoldenKEKW"), (100, "elzeeinjaaa"),
            (100, "pongan si"), (101, "WTF???"), (102, "clip it"), (5, "x")]
    react, volume = chat_per_second(msgs, 200)
    assert volume[94] == 5.0  # desplazado 6 s por el retraso del chat
    assert react[94] == 3.0  # tres risas (incluye emotes del canal); "hola"/"pongan si" no cuentan
    assert react[95] == 0.6 and react[96] == 1.5


def test_robust_z_flat():
    assert not robust_z(np.ones(100)).any()


def test_snap_bounds_extends_cut_word_and_respects_limits():
    words = [W(10.0, 10.4, "Hola."), W(11.0, 11.5, "vamos"), W(11.6, 12.4, "corriendo"),
             W(30.0, 31.2, "boom")]
    s, e = snap_bounds(11.2, 30.5, words, dur_min=15, dur_max=40, lo=0, hi=100)
    assert s <= 11.0  # retrocede al inicio de "vamos"
    assert e >= 31.2  # no corta "boom"
    s, e = snap_bounds(0, 100, words, dur_min=5, dur_max=40, lo=0, hi=100)
    assert e - s <= 40


def test_whisper_cpp_token_merge():
    data = {"transcription": [{"tokens": [
        {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
        {"text": " Ho", "offsets": {"from": 0, "to": 200}},
        {"text": "la", "offsets": {"from": 200, "to": 400}},
        {"text": " qué", "offsets": {"from": 500, "to": 700}},
        {"text": " tal", "offsets": {"from": 700, "to": 900}},
    ]}]}
    words = parse_whisper_cpp_json(data)
    assert [w.text for w in words] == ["Hola", "qué", "tal"]
    assert words[0].start == 0 and words[0].end == 0.4


def test_captions(tmp_path):
    words = [W(0, .3, "esto"), W(.3, .6, "es"), W(.6, 1, "increíble"), W(2, 2.5, "boom!")]
    assert len(chunk_words(words, 3)) == 2
    out = build_ass(words, tmp_path / "c.ass", hook="mira esto")
    text = out.read_text()
    assert "INCREÍBLE" in text and "MIRA ESTO" in text and "PlayResY: 1920" in text


def test_filters_and_encoders():
    cam = CORNERS["sup-izq"]
    for layout in ("blur-fit", "center-crop", "facecam-split", "cam-juego-chat", "juego-chat"):
        geo = geometry(layout, cam)
        g = build_filter(geo, cam if "cam" in layout or "facecam" in layout else None, None,
                         "captions.ass", "fonts")
        assert g.endswith("[v]") and "ass=captions.ass" in g, layout
    # recorte del chat en pantalla
    geo = geometry("cam-juego-chat", cam)
    g = build_filter(geo, cam, None, None, None, chat_crop=Rect(0, 0.3, 0.2, 0.4))
    assert "[chat]" in g and geo.cam_h + geo.game_h + geo.chat.h == 1920
    assert "h264_amf" in encoder_args("amf", "10M")
    assert "15M" in encoder_args("x264", "10M")


def test_find_offset():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=16000 * 40).astype(np.float32) * np.repeat(rng.random(400), 1600)
    probe = ref[16000 * 7: 16000 * 27]
    lag, q = find_offset(ref, probe)
    assert abs(lag - 7.0) < 0.02 and q > 0.8


def test_slugify():
    assert slugify("¡Persecución ÉPICA! 🚓") == "persecucion-epica"


def test_expand_to_target():
    from clipper.pipeline import expand_to_target
    s, e = expand_to_target(100, 110, 20, 50, lo=50, hi=200)
    assert abs((e - s) - 32) < 0.01 and s < 100 and e > 110
    s, e = expand_to_target(100, 110, 20, 50, lo=99, hi=200)  # sin margen atrás
    assert s == 99 and abs((e - s) - 32) < 0.01
    assert expand_to_target(100, 140, 20, 50, lo=0, hi=999) == (100, 140)


def test_game_crop_avoids_facecam():
    w, h, x, y = game_crop(1080 / 760, [Rect(0, 0.3, 0.19, 0.27)])
    assert x >= 0.19 * 1920 and x + w <= 1920 and h <= 1080
    w, h, x, y = game_crop(1080 / 760, [Rect(0.8, 0, 0.2, 0.3)])
    assert x + w <= 0.8 * 1920
    # cámara centrada: no se puede quitar la franja → recorte central
    w, h, x, y = game_crop(1080 / 1152, [Rect(0.4, 0, 0.2, 0.3)])
    assert abs((x + w / 2) - 960) < 2


def test_parse_rect():
    r = parse_rect("0,15,19,14")
    assert r and abs(r.y - 0.15) < 1e-6 and abs(r.w - 0.19) < 1e-6
    assert parse_rect("0;15,5;19;14").y == 0.155
    assert parse_rect("auto") is None and parse_rect("1,2,3") is None


def test_frame_box_synthetic():
    from clipper.facecam import AH, AW, _frame_box
    px = np.random.default_rng(1).random((AH, AW)).astype(np.float32) * 0.4
    py = px.copy()
    l, t_, r, b = 0, 160, 184, 310  # recuadro de cámara pegado al borde izquierdo
    px[t_:b, r - 1:r + 1] = 1.0
    py[t_ - 1:t_ + 1, l:r] = 1.0
    py[b - 1:b + 1, l:r] = 1.0
    px[200:280, 120] = 1.0  # borde interno corto (estantería): no debe ganar
    box = _frame_box(px, py, cx=95, cy=225, fw=38, fh=50)
    assert box is not None
    assert abs(box[0] - l) <= 2 and abs(box[1] - t_) <= 2 and abs(box[2] - r) <= 2 and abs(box[3] - b) <= 2


def test_chat_panel_events(tmp_path):
    from clipper.chatpanel import Panel, build_events, clean_text
    assert clean_text("[emote:37227:LULW] jaja {x}") == "LULW jaja (x)"
    from clipper.chatpanel import is_bot
    assert is_bot("KickBot") and is_bot("Nightbot") and not is_bot("Botero99")
    msgs = [(98.0, "antes", "a", "#FF0000"), (100.0, "hola", "b", ""), (100.0, "LUL", "c", ""),
            (105.5, "x " * 80, "d", "#0000FF")]
    st, ev = build_events(msgs, 100.0, 110.0, Panel(0, 1380, 1080, 540), tmp_path)
    assert "Chat" in st and ev
    assert all(e.end <= 10_000 for e in ev)
    assert any("antes" in e.text and e.start == 0 for e in ev)  # historial visible al empezar
    assert any("\\move" in e.text for e in ev)


def test_fix_word_times_stretched_word():
    from clipper.transcribe import fix_word_times
    ws = fix_word_times([W(5.1, 12.9, "now"), W(12.9, 13.1, "he")])  # "now" estirada sobre silencio
    assert ws[0].start == 12.4 and ws[0].end == 12.9
    ws = fix_word_times([W(5.1, 5.1, "bag"), W(12.2, 12.3, "chat")])  # fin == inicio (DTW)
    assert ws[0].start == 5.1 and ws[0].end < 6


# ---------------------------------------------------------------- barra promo
def test_promo_resolve():
    from clipper.promo import resolve

    assert resolve("auto", "twitch", {"uploader": "xQc"}).link == "TWITCH.TV/XQC"
    assert resolve("auto", "youtube", {"uploader": "Yair 17", "channel_handle": "@Yair17"}).link \
        == "YOUTUBE.COM/@YAIR17"
    p = resolve("https://kick.com/xqc", "twitch", {"uploader": "xQc"})  # VOD de Twitch, promo de Kick
    assert p.platform == "kick" and p.link == "KICK.COM/XQC"
    assert resolve("no", "kick", {"uploader": "xqc"}) is None


def test_promo_spec_validation():
    import pytest
    from clipper.models import JobSpec

    assert JobSpec(url="https://kick.com/x/videos/1", promo="").promo == "auto"
    assert JobSpec(url="https://kick.com/x/videos/1", promo="twitch.tv/xqc").promo == "twitch.tv/xqc"
    with pytest.raises(ValueError):
        JobSpec(url="https://kick.com/x/videos/1", promo="instagram.com/xqc")


def test_geometry_with_promo_bar_fits():
    from clipper.promo import BAR_H
    from clipper.render import geometry

    for layout in ["cam-juego-chat", "facecam-split", "juego-chat"]:
        g = geometry(layout, None, promo=True)
        assert g.promo_y is not None
        assert g.game_y + g.game_h <= (g.chat.y if g.chat else 1920)
        # la barra no se pisa con el juego
        assert g.promo_y + BAR_H <= g.game_y or g.promo_y >= g.game_y + g.game_h


# ---------------------------------------------------------------- aire muerto / retraso del chat
def test_dead_air_detects_silent_tail():
    from clipper.signals import dead_air

    loud = np.full(100, -20.0, dtype=np.float32)
    loud[30:40] = -40  # 10 s callado al final del clip
    words = [Word(start=10 + i, end=10.8 + i, text="x") for i in range(20)]  # habla 10-30
    frac, run, head, tail = dead_air(words, loud, 10, 40, np.full(100, -20.0))
    assert tail == 10 and run == 10 and head == 0
    assert abs(frac - 10 / 30) < 1e-6


def test_estimate_chat_delay():
    from clipper.signals import estimate_chat_delay

    rng = np.random.default_rng(0)
    n = 4000
    loud = rng.normal(-25, 1.0, n).astype(np.float32)
    events = rng.choice(np.arange(100, n - 100), 60, replace=False)
    msgs = [(float(t), "hola") for t in rng.uniform(0, n, 3000)]
    for e in events:
        loud[e:e + 3] = -8  # grito
        msgs += [(float(e + 12 + k * 0.2), "KEKW") for k in range(15)]  # el chat se ríe 12 s después
    d = estimate_chat_delay(loud, msgs, "twitch")
    assert 10 <= d <= 14


# ---------------------------------------------------------------- n_clips auto
def test_n_clips_auto_parsing():
    assert JobSpec(url="https://youtu.be/x").auto_clips
    assert JobSpec(url="https://youtu.be/x", n_clips="auto").n_clips == 0
    assert JobSpec(url="https://youtu.be/x", n_clips="5").n_clips == 5


def _plans(scores):
    from clipper.models import ClipPlan

    return [ClipPlan(idx=i, start=i * 100, end=i * 100 + 30, score=sc) for i, sc in enumerate(scores)]


def test_select_clips_auto_takes_all_standouts():
    from clipper.config import Settings
    from clipper.pipeline import select_clips

    s = Settings()
    plans = _plans([0.8, 0.75, 0.7, 0.66, 0.5, 0.4])
    q = {i: {"laugh": 8, "dead": 0.05, "has_chat": True} for i in range(6)}
    q[2]["dead"] = 0.4  # silencioso → no destacado
    spec = JobSpec(url="https://youtu.be/x")
    got = select_clips(plans, q, spec, s, vod_s=4 * 3600)
    assert [p.idx for p in got] == [0, 1, 3] and all(p.standout for p in got)
    # VOD flojo: nada pasa el umbral → igual entrega el mínimo, marcados como relleno
    weak = select_clips(_plans([0.5, 0.45, 0.4]), {}, spec, s, vod_s=3 * 3600)
    assert len(weak) == s.auto_min_clips and not any(p.standout for p in weak)
    # tope por hora de VOD
    many = select_clips(_plans([0.9] * 10), {i: {"laugh": 9, "has_chat": True} for i in range(10)},
                        spec, s, vod_s=1.5 * 3600)
    assert len(many) == 3


def test_select_clips_fixed_count():
    from clipper.config import Settings
    from clipper.pipeline import select_clips

    got = select_clips(_plans([0.5, 0.4, 0.3]), {}, JobSpec(url="https://youtu.be/x", n_clips=2),
                       Settings(), vod_s=3600)
    assert len(got) == 2


# ---------------------------------------------------------------- tema
def test_topic_and_hashtags():
    from clipper.pipeline import _norm_tags, topic_of

    auto = JobSpec(url="https://youtu.be/x")
    hint, tag = topic_of(auto, {"title": "Charlando con el chat", "categories": ["Just Chatting"]})
    assert tag is None and "Charlando con el chat" in hint and "Just Chatting" in hint
    mc = JobSpec(url="https://youtu.be/x", tema="Minecraft")
    assert topic_of(mc, {"title": "Valorant"}) == ("Minecraft", "#minecraft")
    assert _norm_tags(["shorts", "#fyp"], "#minecraft") == ["#minecraft", "#shorts", "#fyp"]
    assert _norm_tags(["#shorts"], None) == ["#shorts"]
    assert JobSpec(url="https://youtu.be/x", tema="  ").tema == "auto"


def test_comment_timestamps():
    from clipper.chat import comment_score, parse_timestamps

    assert parse_timestamps("1:02:11 so wholesome, también 46:31 😂", 4 * 3600) == [3731.0, 2791.0]
    assert parse_timestamps("9:99 nope, 5:00:00 fuera del VOD", 3 * 3600) == []
    pts = [(100.0, 2.0, "a"), (500.0, 1.0, "b")]
    assert comment_score(pts, 110, 140) == 2.0 and comment_score(pts, 200, 300) == 0


def test_include_anchor_moves_clip_to_commented_moment():
    from clipper.pipeline import include_anchor

    comments = [(2791.0, 4.3, "The clip always scream 46:31")]
    s, e = include_anchor(2827, 2838.6, comments, 2765, 2849, 20, 60)
    assert s <= 2791 - 3 and e >= 2791 + 8
    assert include_anchor(2780, 2820, comments, 2765, 2849, 20, 60) == (2780, 2820)  # ya lo incluye
    assert include_anchor(2827, 2838, [(2791.0, 1.0, "x")], 2765, 2849, 20, 60) == (2827, 2838)


def test_drop_static_faces_green_screen():
    """Caras impresas en el fondo (quietas) no deben ganarle al streamer (cambia)."""
    import numpy as np

    from clipper.facecam import AH, AW, _drop_static_faces

    rng = np.random.default_rng(0)
    bg = rng.integers(0, 255, (AH, AW, 3), dtype=np.uint8)
    imgs = []
    for _ in range(8):
        im = bg.copy()
        im[200:240, 300:330] = rng.integers(0, 255, (40, 30, 3), dtype=np.uint8)  # streamer: cambia
        imgs.append(im)
    members = [(k, 0, 0, 0, 0, None) for k in range(8)]
    static = (100.0, 220.0, 30.0, 40.0, members)  # personaje del green screen: idéntico
    live = (315.0, 220.0, 30.0, 40.0, members)
    assert _drop_static_faces(imgs, [static, live]) == [live]
    assert _drop_static_faces(imgs, [static]) == [static]  # si todas son fijas, no se quita nada


def test_chat_emotes_layout():
    from clipper.chatpanel import layout_tokens
    from clipper.emotes import message_emotes

    lines = layout_tokens("ana", "hola KEKW que tal", 200, lambda s, b: 10 * len(s),
                          lambda w: 40 if w == "KEKW" else None)
    assert lines[0][0] == ("name", "ana: ", 50)
    assert [t[0] for t in lines[0]] == ["name", "text", "text", "emote", "text", "text"]
    assert sum(t[2] for t in lines[0]) <= 200 and lines[1][0] == ("text", "tal", 30)
    # emotes nativos: Kick dentro del texto, Twitch en el 5.º campo del mensaje
    assert message_emotes("kick", (1.0, "[emote:37227:LULW] jaja", "a", "")) == {
        "LULW": "https://files.kick.com/emotes/37227/fullsize"}
    assert "emoticons/v2/25/" in message_emotes("twitch", (1.0, "Kappa", "a", "", {"Kappa": "25"}))["Kappa"]
    assert message_emotes("twitch", (1.0, "Kappa", "a", "")) == {}


def test_chat_video_filter():
    from clipper import render
    from clipper.facecam import Rect

    geo = render.geometry("cam-juego-chat", Rect(0, 0.15, 0.19, 0.27))
    f = render.build_filter(geo, Rect(0, 0.15, 0.19, 0.27), None, "c.ass", None, chat_video=True)
    assert "[1:v]setsar=1[chatv]" in f and f"[chatv]overlay=0:{geo.chat.y}:shortest=1:eof_action=repeat" in f
