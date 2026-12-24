import numpy as np
from test_posture import LYING, SQUATTING, STANDING, person

from scarecrow.config import Config
from tools.evaluate import judge

CFG = Config().fast()


def track(*parts, fps=5):
    """(초, 시각 -> 사람)을 이어 붙인다."""
    out, t = [], 0.0
    for seconds, make in parts:
        for _ in range(int(seconds * fps)):
            out.append((t, make(t)))
            t += 1 / fps
    return out


def walk(t):
    return person(STANDING, shift=(40 * t, 0))


def lie(t):
    return person(LYING)


def wave(t):
    return person(LYING, wrist=(40 * np.sin(2 * np.pi * t), -60))


def test_fall_alarms_within_target():
    r = judge(track((5, walk), (35, lie)), CFG, down_at=5.0)
    assert r.outcome == "경보" and not r.too_early
    assert r.alarm_at - 5 <= 30


def test_wave_after_question_is_an_answer():
    r = judge(track((5, walk), (15, lie), (5, wave)), CFG, down_at=5.0)
    assert r.outcome == "반응"


def test_wave_before_question_does_not_count():
    # 질문 직전까지 흔든 팔이 기록에 남아 대답으로 처리되면 안 된다.
    r = judge(track((5, walk), (10, wave), (30, lie)), CFG, down_at=5.0)
    assert r.outcome == "경보"


def test_working_is_quiet():
    r = judge(track((60, lambda t: person(SQUATTING, wrist=(30 * np.sin(2 * t), 60)))), CFG, down_at=None)
    assert r.outcome == "없음" and r.found == 1.0


def test_question_before_lying_down_is_flagged():
    r = judge(track((25, lie), (10, walk)), CFG, down_at=30.0)
    assert r.too_early


def test_empty_view_is_quiet():
    r = judge(track((40, lambda t: None)), CFG, down_at=None)
    assert r.outcome == "없음" and r.found == 0.0
