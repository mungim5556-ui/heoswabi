import numpy as np
import pytest

from scarecrow.config import Config
from scarecrow.pose import Person
from scarecrow.posture import Observer, Posture, classify

CFG = Config()
# 어깨, 엉덩이, 무릎, 발목 (x, y). 몸통 길이 100px 기준
STANDING = [(0, 0), (0, 100), (0, 180), (0, 260)]
BENDING = [(95, 85), (0, 100), (5, 180), (0, 260)]  # 허리 굽혀 일하기
ALL_FOURS = [(100, 90), (0, 100), (0, 180), (-75, 185)]  # 무릎 꿇고 엎드려 김매기
SQUATTING = [(30, 5), (0, 100), (60, 70), (20, 140)]
LYING = [(0, 0), (100, 5), (180, 0), (260, 8)]


def person(pose, wrist=(0, 0), hide=(), shift=(0, 0)):
    s, h, k, a = (np.array(p, float) for p in pose)
    xy = np.zeros((17, 2))
    conf = np.zeros(17)
    parts = {5: s, 6: s, 7: s, 8: s, 9: s + wrist, 10: s + wrist, 11: h, 12: h, 13: k, 14: k, 15: a, 16: a}
    for i, p in parts.items():
        xy[i] = p + np.array(shift) + 300
        conf[i] = 0.0 if i in hide else 0.9
    seen = xy[conf > 0]
    x1, y1 = seen.min(axis=0) - 15
    x2, y2 = seen.max(axis=0) + 15
    return Person(xy, conf, (x1, y1, x2, y2))


@pytest.mark.parametrize(
    "pose, expected",
    [
        (STANDING, Posture.STANDING),
        (BENDING, Posture.STANDING),
        (SQUATTING, Posture.SITTING),
        (LYING, Posture.LYING),
    ],
)
def test_classify(pose, expected):
    assert classify(person(pose), CFG) is expected


def test_working_on_all_fours_is_not_lying():
    assert classify(person(ALL_FOURS), CFG) is not Posture.LYING


def test_lying_with_hidden_legs_uses_box():
    assert classify(person(LYING, hide=(13, 14, 15, 16)), CFG) is Posture.LYING


def test_hidden_torso_is_unknown():
    assert classify(person(STANDING, hide=(5, 6)), CFG) is Posture.UNKNOWN


def run(make, seconds=5.0, fps=10):
    ob = Observer(CFG)
    out = None
    for i in range(int(seconds * fps)):
        out = ob.update(i / fps, make(i / fps))
    return out


def test_jitter_counts_as_still():
    rng = np.random.default_rng(0)

    def make(_t):
        p = person(LYING)
        p.xy += rng.normal(0, 2, p.xy.shape)
        return p

    assert run(make).still


def test_not_still_before_window_fills():
    assert not run(lambda t: person(LYING), seconds=1.0).still


def test_hand_work_while_squatting_is_motion():
    obs = run(lambda t: person(SQUATTING, wrist=(30 * np.sin(2 * t), 60)))
    assert obs.posture is Posture.SITTING and not obs.still


def test_waving_is_detected():
    assert run(lambda t: person(LYING, wrist=(40 * np.sin(2 * np.pi * t), -60))).waved


def test_single_reach_and_walking_are_not_waving():
    assert not run(lambda t: person(LYING, wrist=(min(t, 1) * 80, 0))).waved
    assert not run(lambda t: person(STANDING, wrist=(0, 60), shift=(50 * t, 0))).waved


def test_one_noisy_joint_counts_as_still():
    def make(t):
        p = person(LYING)
        p.xy[9] += (60 * np.sin(2 * t), 0)
        return p

    assert run(make).still


def test_lying_with_jumping_occluded_arm_counts_as_still():
    # 실제 모델 출력에서 본 현상: 가려진 손목과 팔꿈치만 크게 튄다.
    def make(t):
        p = person(LYING)
        p.xy[[8, 10]] += (50 * np.sin(5 * t), 0)
        return p

    assert run(make).still


def test_uncertain_wrist_jumping_is_not_waving():
    # 잘못된 "팔 흔들기"는 경보를 취소시키므로 확실히 보일 때만 인정한다.
    def make(t):
        p = person(LYING, wrist=(40 * np.sin(2 * np.pi * t), -60))
        p.conf[[9, 10]] = 0.6
        return p

    assert not run(make).waved
