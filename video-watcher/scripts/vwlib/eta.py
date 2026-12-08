"""overview가 얼마나 걸릴지 어림한다. 이 PC에서 단계별로 잰 값에 맞춘 대략값이다 (부하에 따라 ±50%)."""
from __future__ import annotations

from . import speech as speech_mod
from .motion import AnalysisPlan
from .picker import image_budget
from .probe import VideoInfo

STARTUP_SEC = 1.5            # 파이썬·라이브러리를 띄우고 YAMNet을 여는 시간
FRAME_MS = (0.3, 1.5)        # 프레임 하나를 풀고 비교: 0.3ms + 1.5ms × 백만 화소
PHOTO_TARGET_FACTOR = 1.4    # 사진 예산보다 실제로 뽑는 프레임 수 (모음판 칸 포함)
PHOTO_SEEK_SEC = 2.5         # 사진마다 앞 키프레임부터 푸는 평균 길이 (키프레임 간격의 반쯤)
KEYFRAME_SEC = 2.0           # 키프레임만 보는 긴 영상의 키프레임 간격 (짧게 잡아 넉넉히)
KEYFRAME_MS = (10.0, 12.0)   # 키프레임 하나: 10ms + 12ms × 백만 화소 (사이 패킷 읽기 포함)
AUDIO_MS_PER_SEC = 30.0      # 소리 1초: 읽기 + 크기 + YAMNet
WHISPER_LOAD_SEC = 3.0       # whisper 모델 열기


def overview_seconds(info: VideoInfo, plan: AnalysisPlan, whisper_model: str | None) -> float:
    """whisper_model: overview 안에서 대사를 받아 적을 모델 (안 받으면 None)."""
    mp = info.width * info.height / 1e6
    fps = info.fps if info.fps > 0 else 30.0
    frames = info.duration * fps
    frame_sec = (FRAME_MS[0] + FRAME_MS[1] * mp) / 1000
    if plan.keyframes_only:
        motion = info.duration / KEYFRAME_SEC * (KEYFRAME_MS[0] + KEYFRAME_MS[1] * mp) / 1000
    else:
        motion = frames * frame_sec
    photos = PHOTO_TARGET_FACTOR * image_budget(info.duration) * min(PHOTO_SEEK_SEC * fps, frames) * frame_sec
    sound = info.duration * AUDIO_MS_PER_SEC / 1000 if info.has_audio else 0.0
    speech = speech_mod.estimate_seconds(info.duration, whisper_model) + WHISPER_LOAD_SEC if whisper_model else 0.0
    return STARTUP_SEC + motion + photos + sound + speech
