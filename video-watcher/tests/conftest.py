import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

import synth as _synth  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "models: 모델 다운로드가 필요한 테스트")


@pytest.fixture(scope="session")
def _out_root(tmp_path_factory):
    return tmp_path_factory.mktemp("out") / "video-watcher"


@pytest.fixture(autouse=True)
def _isolated_out_root(_out_root, monkeypatch):
    """결과 폴더를 사용자의 %TEMP%\\video-watcher 대신 pytest 임시 폴더에 쓴다 (하위 프로세스도 물려받는다)."""
    monkeypatch.setenv("VW_OUT_ROOT", str(_out_root))


@pytest.fixture
def synth():
    return _synth.make_video


@pytest.fixture
def tts():
    return _synth.tts_wav
