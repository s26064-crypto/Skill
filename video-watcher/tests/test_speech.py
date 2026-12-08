import pytest

from vwlib.audio import load_audio
from vwlib.paths import cache_root
from vwlib.probe import probe
from vwlib.speech import choose_model, estimate_seconds, free_memory_gb, transcribe


def test_choose_model():
    assert choose_model(60, 8.0) == "small" and choose_model(60, 2.0) == "base"
    assert choose_model(60, 1.0) == "tiny" and choose_model(3600, 8.0) == "base"
    assert choose_model(60, None) == "small"


def test_estimate():
    assert estimate_seconds(600, "small") == 150 and estimate_seconds(600, "base") == 60


def test_free_memory():
    v = free_memory_gb()
    assert v is None or v > 0


@pytest.mark.models
def test_transcribe_korean(tmp_path, synth, tts):
    wav = tts("안녕하세요 반갑습니다", tmp_path / "s.wav")
    if wav is None:
        pytest.skip("한국어 음성 합성 없음")
    a = load_audio(probe(synth(tmp_path / "v.mp4", duration=5, speech=[(1.0, wav)])))
    lines = transcribe(a, "base", cache_root())
    assert "안녕" in "".join(l.text for l in lines)
    assert 0.5 <= lines[0].start <= 1.8 and lines[0].words and all(w.start <= w.end for w in lines[0].words)
