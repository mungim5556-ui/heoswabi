import numpy as np
import pytest
from test_posture import FEET_FIRST, HEAD_FIRST, LYING, SQUATTING, STANDING, person, seen_by_camera

from scarecrow.config import Config
from tools.evaluate import judge, read_clips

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
    assert r.outcome == "쓰러짐" and not r.too_early
    assert r.problem("쓰러짐", 5.0) is None


def test_wave_after_question_is_an_answer():
    r = judge(track((5, walk), (15, lie), (5, wave)), CFG, down_at=5.0)
    assert r.outcome == "반응"


def test_wave_before_question_does_not_count():
    # 질문 직전까지 흔든 팔이 기록에 남아 대답으로 처리되면 안 된다.
    r = judge(track((5, walk), (10, wave), (30, lie)), CFG, down_at=5.0)
    assert r.outcome == "쓰러짐"


def test_working_is_quiet():
    r = judge(track((60, lambda t: person(SQUATTING, wrist=(30 * np.sin(2 * t), 60)))), CFG, down_at=None)
    assert r.outcome == "없음" and r.found == 1.0


def test_question_before_lying_down_is_flagged():
    r = judge(track((25, lie), (10, walk)), CFG, down_at=30.0)
    assert r.too_early


def test_empty_view_is_quiet():
    r = judge(track((40, lambda t: None)), CFG, down_at=None)
    assert r.outcome == "없음" and r.found == 0.0


@pytest.mark.parametrize("pose", [FEET_FIRST, HEAD_FIRST])
def test_fall_along_the_camera_axis_alarms_within_target(pose):
    rng = np.random.default_rng(0)

    def lie_along(t):
        p = seen_by_camera(pose)
        p.xy += rng.normal(0, 0.4, p.xy.shape)
        return p

    r = judge(track((5, walk), (35, lie_along)), Config(), down_at=5.0)
    assert r.problem("쓰러짐", 5.0) is None


def test_sitting_up_after_question_is_an_answer():
    def sit_up(t):
        a = min(max(t - 18, 0) / 1.5, 1)
        same_ground = [(x, y - SQUATTING[3][1] + LYING[3][1]) for x, y in SQUATTING]
        return person([(1 - a) * np.array(p) + a * np.array(q) for p, q in zip(LYING, same_ground)])

    r = judge(track((5, walk), (13, lie), (12, sit_up)), CFG, down_at=5.0)
    assert r.outcome == "반응"


def test_late_or_wrong_alarm_is_a_problem():
    late = judge(track((5, walk), (35, lie)), CFG, down_at=5.0)
    late.alarm_at = 36.0
    assert late.problem("쓰러짐", 5.0) == "30초 넘음"
    idle = judge(track((60, lambda t: person(SQUATTING))), CFG, down_at=0.0)
    assert idle.outcome == "무동작" and idle.asked == 1
    assert idle.problem("쓰러짐", 0.0) == "다른 결과" and idle.problem("무동작", 0.0) is None


def test_clip_list_is_checked(tmp_path):
    path = tmp_path / "clips.csv"
    path.write_text("파일,기대,누운시각\n1.mp4,없음,\n3.mp4,쓰러짐,4.5\n", encoding="utf-8")
    assert [c["누운시각"] for c in read_clips(path)] == [None, 4.5]
    for bad in ("3.mp4,경보,4.5", "3.mp4,쓰러짐,"):
        path.write_text(f"파일,기대,누운시각\n{bad}\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            read_clips(path)


def test_standing_still_must_walk_or_wave_to_answer():
    def stand(t):
        return person(STANDING)

    assert judge(track((60, stand)), CFG, down_at=0.0).outcome == "무동작"
    assert judge(track((24, stand), (6, walk)), CFG, down_at=0.0).outcome == "반응"


def test_posture_flicker_after_question_is_not_an_answer():
    # 실제 모델에서는 누운 사람의 판정이 누움과 앉음을 오간다. 어깨는 그대로다.
    def flicker(t):
        return person([LYING[0], LYING[1], (180, 0), (260, 70)] if t % 6 > 3 else LYING)

    r = judge(track((5, walk), (13, lie), (17, flicker)), CFG, down_at=5.0)
    assert r.outcome == "쓰러짐"
