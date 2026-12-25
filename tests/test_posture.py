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


# 카메라와 나란한 자세. (카메라 쪽으로 나온 거리, 높이, 좌우 폭의 절반), 단위 m
# 순서: 머리, 어깨, 팔꿈치, 손목, 엉덩이, 무릎, 발목
FEET_FIRST = [
    (-0.65, 0.15, 0.05), (-0.5, 0.14, 0.19), (-0.25, 0.08, 0.32), (0, 0.07, 0.34),
    (0, 0.12, 0.1), (0.42, 0.12, 0.12), (0.84, 0.1, 0.12),
]  # fmt: skip
HEAD_FIRST = [(-f, u, w) for f, u, w in FEET_FIRST]
STANDING_3D = [
    (0, 1.55, 0.05), (0, 1.38, 0.19), (0, 1.1, 0.24), (0, 0.85, 0.22),
    (0, 0.88, 0.1), (0, 0.47, 0.12), (0, 0.07, 0.12),
]  # fmt: skip
BENDING_TOWARD = [
    (0.55, 0.85, 0.05), (0.45, 0.92, 0.19), (0.45, 0.62, 0.24), (0.5, 0.35, 0.22),
    (0, 0.86, 0.1), (0.03, 0.46, 0.12), (0, 0.07, 0.12),
]  # fmt: skip
KNEELING_TOWARD = [
    (0.6, 0.55, 0.05), (0.45, 0.52, 0.19), (0.47, 0.27, 0.24), (0.5, 0.05, 0.22),
    (0, 0.48, 0.1), (0, 0.06, 0.12), (-0.4, 0.06, 0.12),
]  # fmt: skip
SQUATTING_TOWARD = [
    (0.42, 0.62, 0.05), (0.32, 0.55, 0.19), (0.42, 0.35, 0.24), (0.55, 0.12, 0.22),
    (-0.08, 0.26, 0.1), (0.28, 0.45, 0.12), (0.05, 0.07, 0.12),
]  # fmt: skip


def seen_by_camera(pose, distance=5.0, height=1.2, wrist_u=0.0):
    """화각 70도, 640px 카메라에 찍힌 모습."""
    focal = 457.0
    xy, conf = np.zeros((17, 2)), np.full(17, 0.9)
    joints = {(0, 0): 0, (1, 2): 0, (3, 4): 0, (5, 6): 1, (7, 8): 2, (9, 10): 3, (11, 12): 4, (13, 14): 5, (15, 16): 6}
    for (left, right), part in joints.items():
        f, u, w = pose[part]
        u += wrist_u if part == 3 else 0.0
        z = distance - f
        for i, side in ((left, -1), (right, 1)):
            xy[i] = (320 + focal * side * w / z, 180 + focal * (height - u) / z)
    (x1, y1), (x2, y2) = xy.min(axis=0) - 3, xy.max(axis=0) + 3
    return Person(xy, conf, (x1, y1, x2, y2))


@pytest.mark.parametrize("pose", [FEET_FIRST, HEAD_FIRST])
@pytest.mark.parametrize("distance", [5.0, 7.0, 10.0])
def test_lying_along_the_camera_axis(pose, distance):
    assert classify(seen_by_camera(pose, distance), CFG) is Posture.LYING


@pytest.mark.parametrize("pose", [STANDING_3D, BENDING_TOWARD, KNEELING_TOWARD])
def test_working_toward_the_camera_is_not_lying(pose):
    assert classify(seen_by_camera(pose), CFG) is not Posture.LYING


def test_kneeling_with_raised_heels_is_not_lying():
    # 실제 사진에서 본 오류: 발목이 엉덩이 높이에 찍혀 누움으로 판정됐다.
    kneeling = [(100, -20), (0, 0), (90, 110), (0, 45)]
    assert classify(person(kneeling), CFG) is not Posture.LYING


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


def test_hand_work_leaning_toward_the_camera_is_motion():
    # 누운 자세와 거의 같게 찍히므로 손의 움직임으로 구분한다.
    obs = run(lambda t: seen_by_camera(SQUATTING_TOWARD, wrist_u=0.1 * np.sin(3 * t)))
    assert not obs.still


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


def test_lowered_wrist_jumping_is_not_waving():
    # 실제 모델 출력에서 본 현상: 신뢰도가 높은데도 바닥에 놓인 손목이 위아래로 튄다.
    assert not run(lambda t: person(LYING, wrist=(40, 25 * np.sign(np.sin(7 * t))))).waved


def test_uncertain_wrist_jumping_is_not_waving():
    # 잘못된 "팔 흔들기"는 경보를 취소시키므로 확실히 보일 때만 인정한다.
    def make(t):
        p = person(LYING, wrist=(40 * np.sin(2 * np.pi * t), -60))
        p.conf[[9, 10]] = 0.6
        return p

    assert not run(make).waved


@pytest.mark.parametrize("pose", [STANDING_3D, KNEELING_TOWARD, SQUATTING_TOWARD])
@pytest.mark.parametrize("distance, clear", [(2.5, False), (4.0, True), (5.0, True), (7.0, False), (10.0, False)])
def test_clear_only_where_a_fall_would_be_found(pose, distance, clear):
    assert run(lambda t: seen_by_camera(pose, distance), seconds=1).clear is clear


def test_hidden_torso_is_not_clear():
    p = seen_by_camera(STANDING_3D)
    p.conf[[5, 6]] = 0.1
    assert not run(lambda t: p, seconds=1).clear
