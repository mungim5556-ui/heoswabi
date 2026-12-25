"""관절 좌표 -> 자세, 움직임, 팔 흔들기."""

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .config import Config
from .pose import (
    L_ANKLE, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ANKLE, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
    Person,
)  # fmt: skip

TRUNK_AND_LEGS = [*range(R_SHOULDER + 1), *range(L_HIP, R_ANKLE + 1)]  # 팔을 뺀 관절


class Posture(Enum):
    LYING = "누움"
    SITTING = "앉음"
    STANDING = "서 있음"
    UNKNOWN = "판단 불가"


@dataclass(frozen=True)
class Observation:
    posture: Posture
    still: bool = False
    waved: bool = False
    got_up: bool = False  # 마지막 질문 뒤에 일어났는지
    clear: bool = False  # 몸통이 보이고, 누워도 찾을 수 있는 거리에 있는지


def _mid(p: Person, a: int, b: int, min_conf: float) -> np.ndarray | None:
    """좌우 관절 중 보이는 것의 평균."""
    seen = [p.xy[i] for i in (a, b) if p.conf[i] >= min_conf]
    return np.mean(seen, axis=0) if seen else None


def _shoulder_width(p: Person, cfg: Config) -> float:
    if min(p.conf[L_SHOULDER], p.conf[R_SHOULDER]) < cfg.min_kpt_conf:
        return 0.0
    return float(np.linalg.norm(p.xy[L_SHOULDER] - p.xy[R_SHOULDER]))


def body_scale(p: Person, cfg: Config) -> float:
    """거리에 상관없이 비교하기 위한 기준 길이(대략 몸통 길이)."""
    x1, y1, x2, y2 = p.box
    by_box = 0.3 * float(np.hypot(x2 - x1, y2 - y1))
    s = _mid(p, L_SHOULDER, R_SHOULDER, cfg.min_kpt_conf)
    h = _mid(p, L_HIP, R_HIP, cfg.min_kpt_conf)
    torso = float(np.linalg.norm(s - h)) if s is not None and h is not None else 0.0
    # 몸통이 카메라를 향해 짧게 찍혀도 어깨너비는 그대로다.
    return max(torso, by_box, _shoulder_width(p, cfg) / 0.8, 1.0)


def points_at_camera(p: Person, cfg: Config) -> bool:
    """몸통이 카메라 쪽을 향해 짧게 찍혔는지."""
    s = _mid(p, L_SHOULDER, R_SHOULDER, cfg.min_kpt_conf)
    h = _mid(p, L_HIP, R_HIP, cfg.min_kpt_conf)
    width = _shoulder_width(p, cfg)
    if s is None or h is None or width == 0.0:
        return False
    return width >= cfg.toward_width * float(np.linalg.norm(s - h))


def classify(p: Person, cfg: Config) -> Posture:
    shoulder = _mid(p, L_SHOULDER, R_SHOULDER, cfg.min_kpt_conf)
    hip = _mid(p, L_HIP, R_HIP, cfg.min_kpt_conf)
    if shoulder is None or hip is None:
        return Posture.UNKNOWN

    scale = body_scale(p, cfg)
    dx, dy = np.abs(shoulder - hip)
    horizontal = np.degrees(np.arctan2(dx, dy)) >= cfg.lying_tilt_deg
    toward = points_at_camera(p, cfg)

    # 허리를 굽혀 일할 때도 몸통은 수평이다. 다리가 몸을 받치고 있는지
    # (엉덩이가 발보다 충분히 높은지)로 쓰러짐과 구분한다.
    ankle = _mid(p, L_ANKLE, R_ANKLE, cfg.min_kpt_conf)
    knee = _mid(p, L_KNEE, R_KNEE, cfg.min_kpt_conf)
    leg = knee if knee is not None else ankle
    if toward and leg is not None:
        width = _shoulder_width(p, cfg)
        height = np.ptp([p.xy[i][1] for i in TRUNK_AND_LEGS if p.conf[i] >= cfg.min_kpt_conf])
        if height <= cfg.toward_height * width and leg[1] - hip[1] <= cfg.toward_leg_drop * width:
            return Posture.LYING

    if ankle is not None:
        drop, lying_max, sitting_max = ankle[1] - hip[1], cfg.lying_ankle_drop, cfg.sitting_ankle_drop
    elif knee is not None:
        drop, lying_max, sitting_max = knee[1] - hip[1], cfg.lying_knee_drop, cfg.sitting_knee_drop
    else:
        x1, y1, x2, y2 = p.box
        wide = (x2 - x1) >= cfg.lying_box_ratio * (y2 - y1)
        return Posture.LYING if (horizontal or toward) and wide else Posture.UNKNOWN

    drop /= scale
    # 무릎을 꿇으면 발목이 엉덩이 높이까지 올라오므로 무릎이 받치고 있는지도 본다.
    kneeling = knee is not None and (knee[1] - hip[1]) / scale >= cfg.lying_ankle_drop
    if horizontal and drop < lying_max and not kneeling:
        return Posture.LYING
    return Posture.SITTING if drop < sitting_max else Posture.STANDING


def count_turns(values: np.ndarray, swing: float) -> int:
    """폭이 swing 이상인 왕복에서 방향이 바뀐 횟수."""
    turns, direction = 0, 0
    lo = hi = values[0]
    for v in values[1:]:
        lo, hi = min(lo, v), max(hi, v)
        if direction >= 0 and hi - v >= swing:
            turns += direction == 1
            direction, lo = -1, v
        elif direction <= 0 and v - lo >= swing:
            turns += direction == -1
            direction, hi = 1, v
    return turns


class Observer:
    """프레임마다 사람을 받아 자세와 최근 몇 초의 움직임을 함께 판정한다."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history: deque[tuple[float, Person, float]] = deque()
        self.posture = Posture.UNKNOWN
        self._asked_posture = Posture.UNKNOWN
        self._asked_shoulder: np.ndarray | None = None  # 질문했을 때의 어깨 위치

    def update(self, t: float, person: Person | None) -> Observation | None:
        if person is None:
            return None
        scale = body_scale(person, self.cfg)
        self.history.append((t, person, scale))
        keep = max(self.cfg.motion_window_s, self.cfg.wave_window_s)
        while self.history[0][0] < t - keep:
            self.history.popleft()
        self.posture = classify(person, self.cfg)
        in_range = self.cfg.view_min <= scale / person.frame <= self.cfg.view_max
        return Observation(
            self.posture,
            still=self._still(t, self.posture),
            waved=self._waved(t),
            got_up=self._got_up(person),
            clear=in_range and self.posture is not Posture.UNKNOWN,
        )

    def _recent(self, t: float, window: float) -> list[tuple[float, Person, float]]:
        return [h for h in self.history if h[0] >= t - window]

    def _still(self, t: float, posture: Posture) -> bool:
        cfg = self.cfg
        recent = self._recent(t, cfg.motion_window_s)
        # 창이 거의 찰 때까지는 "움직임 없음"이라고 단정하지 않는다.
        if len(recent) < 3 or t - recent[0][0] < 0.6 * cfg.motion_window_s:
            return False
        xy = np.stack([p.xy for _, p, _ in recent])
        seen = np.stack([p.conf for _, p, _ in recent]) >= cfg.min_kpt_conf
        scale = float(np.median([s for *_, s in recent]))
        spreads = []
        for k in range(xy.shape[1]):
            pts = xy[seen[:, k], k]
            if len(pts) < max(3, len(recent) // 2):
                continue
            lo, hi = np.percentile(pts, [10, 90], axis=0)  # 한두 프레임 튀는 값은 무시
            spreads.append(float(np.hypot(*(hi - lo))))
        if len(spreads) < 2:
            return False
        if posture is Posture.LYING and not points_at_camera(recent[-1][1], cfg):
            # 옆으로 길게 누우면 가려진 팔의 추정 위치가 크게 튄다. 놓치는 쪽이 더 위험하므로
            # 몸 전체(중앙값)만 본다. 누워서 팔만 움직이는 사람에게도 말을 걸게 된다.
            motion = float(np.median(spreads))
        else:
            # 쪼그려 앉아 손만 움직이는 작업은 움직임으로 잡아야 한다. 카메라 쪽으로 깊이
            # 숙인 작업 자세는 누운 자세와 거의 같게 찍히므로 여기서 함께 거른다.
            # 두 번째로 큰 값을 써서 관절 하나만 튀는 경우는 무시한다.
            motion = sorted(spreads)[-2]
        return motion / scale < cfg.still_motion

    def _waved(self, t: float) -> bool:
        cfg = self.cfg
        recent = self._recent(t, cfg.wave_window_s)
        for wrist, shoulder in ((L_WRIST, L_SHOULDER), (R_WRIST, R_SHOULDER)):
            rel = [
                (p.xy[wrist] - p.xy[shoulder]) / s
                for _, p, s in recent
                if p.conf[wrist] >= cfg.wave_conf and p.conf[shoulder] >= cfg.min_kpt_conf
            ]
            if len(rel) < max(4, cfg.wave_seen * len(recent)):
                continue
            arr = np.array(rel)
            if np.percentile(-arr[:, 1], 20) < cfg.wave_raise:  # 내려놓은 손이 가끔 튀는 경우
                continue
            if any(count_turns(arr[:, axis], cfg.wave_swing) >= cfg.wave_turns for axis in (0, 1)):
                return True
        return False

    def _got_up(self, p: Person) -> bool:
        """자세 판정은 관절이 떨리면 바뀔 수 있으므로, 어깨가 실제로 옮겨졌는지로 본다."""
        cfg = self.cfg
        shoulder = _mid(p, L_SHOULDER, R_SHOULDER, cfg.min_kpt_conf)
        if shoulder is None or self._asked_shoulder is None:
            return False
        moved = (shoulder - self._asked_shoulder) / body_scale(p, cfg)
        if self._asked_posture is Posture.STANDING:  # 서서 멈춰 있던 사람은 걸어가면 된다
            return self.posture is Posture.STANDING and float(np.hypot(*moved)) >= cfg.rise
        return self.posture is not Posture.LYING and -moved[1] >= cfg.rise

    def asked(self) -> None:
        """질문한 순간. 그 전의 움직임을 대답으로 착각하지 않도록 비운다."""
        shoulders = [_mid(p, L_SHOULDER, R_SHOULDER, self.cfg.min_kpt_conf) for _, p, _ in self.history]
        shoulders = [s for s in shoulders if s is not None]
        self._asked_shoulder = np.median(shoulders, axis=0) if shoulders else None
        self._asked_posture = self.posture
        self.history.clear()
