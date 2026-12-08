"""faster-whisper로 대사를 받아 적고, 여유 메모리에 맞춰 모델을 고른다."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_FREE_GB = 4.0
TINY_BELOW_GB = 1.5
BASE_BELOW_GB = 3.0
LONG_VIDEO_SEC = 1800
SECONDS_PER_SEC = {"tiny": 0.05, "base": 0.1, "small": 0.25}


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Line:
    start: float
    end: float
    text: str
    words: list[Word]


def free_memory_gb() -> float | None:
    """지금 쓸 수 있는 물리 메모리(GB). 알 수 없으면 None."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.ullAvailPhys / 1024 ** 3
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except (OSError, ValueError, AttributeError):
        return None


def choose_model(duration: float, free_gb: float | None) -> str:
    free = DEFAULT_FREE_GB if free_gb is None else free_gb
    if free < TINY_BELOW_GB:
        return "tiny"
    if free < BASE_BELOW_GB or duration > LONG_VIDEO_SEC:
        return "base"
    return "small"


def estimate_seconds(duration: float, model: str) -> float:
    return duration * SECONDS_PER_SEC[model]


def transcribe(audio: np.ndarray, model: str, cache: Path) -> list[Line]:
    # Windows에서 huggingface_hub가 심볼릭 링크 경고를 찍는 것을 막는다.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel

    whisper = WhisperModel(model, device="cpu", compute_type="int8",
                           download_root=str(Path(cache) / "whisper"))
    segments, _info = whisper.transcribe(audio, vad_filter=True, word_timestamps=True)
    lines: list[Line] = []
    for seg in segments:
        words = [Word(float(w.start), float(w.end), w.word.strip()) for w in (seg.words or [])]
        lines.append(Line(float(seg.start), float(seg.end), seg.text.strip(), words))
    return lines
