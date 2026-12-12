"""Señal de gritos del streamer desde el audio, para VODs sin chat."""

import wave

import numpy as np

from clipper import signals

SR = 16000


def _voiced(sec: float, f0: float, n_harm: int) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, n_harm))


def test_shout_louder_and_brighter_than_normal_voice(tmp_path):
    x = np.concatenate([0.1 * _voiced(20, 150, 6), 0.5 * _voiced(5, 300, 14), 0.1 * _voiced(20, 150, 6)])
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x / np.abs(x).max() * 0.8, -1, 1) * 32767).astype(np.int16).tobytes())
    sh = signals.shout_per_second(p)
    assert len(sh) == 45
    assert sh[21:24].mean() > sh[3:17].mean() + 6


def test_shout_only_used_when_given():
    n = 600
    loud = np.full(n, -30.0, dtype=np.float32)
    sh = np.zeros(n, dtype=np.float32)
    sh[300:310] = 10.0
    ss = signals.build_signals(loud_db=loud, chat=None, heatmap=None, clip_points=None, shout=sh, language="es")
    assert "grito" in ss.components
    assert int(np.argmax(ss.combined())) in range(295, 315)
    ss2 = signals.build_signals(loud_db=loud, chat=None, heatmap=None, clip_points=None, language="es")
    assert "grito" not in ss2.components
