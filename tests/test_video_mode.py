"""Modo video: videos normales de YouTube, no VODs de directos."""

from clipper import llm
from clipper.facecam import Detection, Rect
from clipper.models import Candidate, JobSpec
from clipper.pipeline import is_edited_video, video_layout


def _spec(url="https://youtu.be/abc"):
    return JobSpec(url=url)


def test_is_edited_video():
    assert is_edited_video(_spec(), {"was_live": False, "has_live_chat": False})
    assert not is_edited_video(_spec(), {"was_live": True, "has_live_chat": False})
    assert not is_edited_video(_spec(), {"was_live": False, "has_live_chat": True})
    # meta.json viejo sin `was_live`: se trata como stream (comportamiento de siempre)
    assert not is_edited_video(_spec(), {"has_live_chat": False})
    assert not is_edited_video(_spec("https://www.twitch.tv/videos/1"), {"was_live": False})


def test_video_layout():
    cam = Rect(0, 0.4, 0.2, 0.13)
    exact = Detection(cam, Rect(0.05, 0.42, 0.04, 0.05), True)
    assert video_layout(exact) == ("", exact)  # facecam real: se usa como siempre
    assert video_layout(None) == ("titulo-video", None)  # sin cámara: título arriba + video 4:3
    vlog = Detection(Rect(0.25, 0.08, 0.46, 0.72), Rect(0.43, 0.2, 0.11, 0.2), False)
    assert video_layout(vlog) == ("center-crop", vlog)  # persona en plano → recorte a la cara
    poster = Detection(Rect(0.54, 0.09, 0.15, 0.26), Rect(0.6, 0.12, 0.036, 0.06), False)
    assert video_layout(poster) == ("titulo-video", None)  # cara pequeña (arte del juego)


def test_video_prompt(monkeypatch):
    sent = {}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "{}"}}

    def fake_post(url, json, timeout):
        sent.update(json)
        return R()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    c = Candidate(idx=0, start=0, end=60, peak=30, score=1.0)
    from clipper.config import Settings
    llm.judge(c, [], language="es", dur_min=20, dur_max=45, s=Settings(), video=True)
    sys_msg, user_msg = sent["messages"][0]["content"], sent["messages"][1]["content"]
    assert "NOT a live stream" in sys_msg
    assert "no live chat" in user_msg


def test_header():
    from clipper import header, render

    assert header.clean_title("Convertí mi Setup en 24 horas 🔥") == "CONVERTÍ MI SETUP EN 24 HORAS"
    assert header.fmt_followers(14_900_000) == "14,9 M de suscriptores"
    assert header.fmt_followers(15_000_000) == "15 M de suscriptores"
    assert header.fmt_followers(None) == ""
    styles, ev = header.ass_events(header.Channel("Rubius Z", 14_900_000), "Setup de airsoft",
                                   1080, 30.0)
    assert {"HdrName", "HdrTitle"} <= set(styles) and len(ev) == 3
    geo = render.geometry("titulo-video", None, promo=True)
    assert geo.game_y == render.TV_Y and geo.game_h == 900 and geo.promo_y == render.TV_Y + 900
    f = render.build_filter(geo, None, None, "c.ass", None, avatar=True)
    assert "[1:v]overlay" in f and "crop=1296:1080:312:0" in f


def test_plan_track_por_plano():
    from clipper.facecam import plan_track

    shots = [(0.0, 4.0), (4.0, 6.0), (6.0, 16.0)]
    samples = {
        1.0: [(0.3, 900), (0.8, 100)], 3.0: [(0.31, 900)],  # plano 1: la cara grande; se mueve poco
        5.0: [],  # plano 2: sin cara → centro
        7.0: [], 9.0: [(0.7, 500)], 11.0: [(0.55, 500), (0.1, 2000)],  # sigue la cercana, no la grande
        13.0: [(0.05, 800)],  # solo una cara lejos: corte no detectado → salta en el corte
        15.0: [(0.95, 800)],  # otra cara lejos sin corte → se queda donde está
    }
    cuts = {(11.0, 13.0): 12.4}
    got = plan_track(shots, samples, lambda a, b: cuts.get((a, b)))
    assert got == [(0.0, 0.3, True), (4.0, 0.5, True), (6.0, 0.7, True), (11.0, 0.55, False),
                   (12.4, 0.05, True)]


def test_track_expr():
    from clipper.render import SRC_W, track_expr

    cw = 608
    e = track_expr([(0.0, 0.3, True), (4.0, 0.9, True), (6.0, 0.5, False)], cw)
    x0, x1, x2 = int(0.3 * SRC_W - cw / 2), SRC_W - cw, int(0.5 * SRC_W - cw / 2)
    assert e.startswith(f"if(lt(t\\,4.00)\\,{x0}\\,")  # salto en el corte
    assert f"{x1}+({x2 - x1})*(t-5.20)/0.80" in e  # desliz suave dentro del plano
    assert "," not in e.replace("\\,", "")  # todas las comas escapadas para el filtergraph
    # Un solo punto: x fijo
    assert track_expr([(0.0, 0.5, True)], cw) == str(int(0.5 * SRC_W - cw / 2))
