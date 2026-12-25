"""상태 전이. 카메라, 소리, 시계에 의존하지 않는다."""

from dataclasses import dataclass
from enum import Enum

from .config import Config
from .posture import Observation, Posture


class State(Enum):
    NORMAL = "정상"
    CHECK = "확인"
    ALARM = "경보"


class Event(Enum):
    IN_VIEW = "위치 좋음"
    OUT_OF_VIEW = "위치 안 맞음"
    REST_ADVICE = "휴식 권고"
    ASK = "확인 질문"
    ANSWERED = "반응 확인"
    ALARM_FALL = "쓰러짐 감지"
    ALARM_IDLE = "움직임 없음"
    ALARM_BUTTON = "버튼 호출"
    CANCEL = "취소"


@dataclass
class _Timer:
    """조건이 이어진 시간. 짧은 끊김은 무시한다."""

    gap: float
    start: float | None = None
    last_true: float = 0.0

    def update(self, t: float, on: bool) -> float:
        if on:
            if self.start is None:
                self.start = t
            self.last_true = t
        elif self.start is not None and t - self.last_true > self.gap:
            self.start = None
        return t - self.start if self.start is not None else 0.0

    def reset(self) -> None:
        self.start = None


class Machine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.state = State.NORMAL
        self.work_s = 0.0
        self.placed = False  # 꽂은 자리에서 사람이 잘 보이는지 확인했는지
        self._clear = _Timer(cfg.flicker_s)
        self._clear_at: float | None = None
        self._told_to_move = False
        self._t: float | None = None
        self._last_seen: float | None = None
        self._last_obs: Observation | None = None
        self._lying = _Timer(cfg.flicker_s)
        self._lying_any = _Timer(cfg.flicker_s)
        self._idle = _Timer(cfg.flicker_s)
        self._rose = _Timer(0.0)
        self._changed = _Timer(0.0)
        self._asked_at = 0.0
        self._asked_posture = Posture.UNKNOWN
        self._alarm_cause: Event | None = None
        self._quiet_until: float | None = None
        self._quiet_posture = Posture.UNKNOWN

    def update(self, t: float, obs: Observation | None) -> list[Event]:
        cfg = self.cfg
        # 카메라가 잠깐 멈춰도 작업 시간이 한꺼번에 뛰지 않게 한다.
        dt = min(t - self._t, 5.0) if self._t is not None else 0.0
        self._t = t

        moved = self._view(t, obs)
        seen = obs is not None
        if seen:
            self._last_seen, self._last_obs = t, obs
        else:
            obs = self._held(t)

        lying = obs is not None and obs.posture is Posture.LYING
        lying_for = self._lying.update(t, lying and obs.still)
        # 관절이 떨리거나 팔다리만 조금 움직이면 "움직임 없음"이 되지 않는다. 그래도 놓치지 않게 한다.
        lying_any_for = self._lying_any.update(t, lying)
        idle_for = self._idle.update(t, obs is not None and obs.still)

        events: list[Event] = []
        if self.state is State.NORMAL:
            events += moved
            events += self._work(t, dt, obs)
            if obs is not None and not self._quiet(t, obs.posture):
                if lying_for >= cfg.lying_still_s or lying_any_for >= cfg.lying_any_s:
                    events += self._ask(t, Posture.LYING)
                elif idle_for >= cfg.idle_still_s:
                    events += self._ask(t, obs.posture)
        elif self.state is State.CHECK:
            if seen and (obs.waved or self._rose.update(t, obs.got_up) >= cfg.settle_s):
                self._to_normal(t, obs.posture)
                events.append(Event.ANSWERED)
            elif t - self._asked_at >= cfg.answer_wait_s:
                # 질문 뒤 화면에서 사라진 경우도 반응이 없는 것으로 본다.
                fell = self._asked_posture is Posture.LYING
                events += self._alarm(Event.ALARM_FALL if fell else Event.ALARM_IDLE)
        return events

    def press_help(self) -> list[Event]:
        if self._alarm_cause is Event.ALARM_BUTTON:
            return []
        return self._alarm(Event.ALARM_BUTTON)

    def press_ok(self) -> list[Event]:
        if self.state is State.NORMAL:
            return []
        was_alarm = self.state is State.ALARM
        posture = self._last_obs.posture if self._last_obs else Posture.UNKNOWN
        self._to_normal(self._t or 0.0, posture)
        return [Event.CANCEL if was_alarm else Event.ANSWERED]

    def _held(self, t: float) -> Observation | None:
        """사람을 놓쳤을 때 직전 상태를 잠시 유지한다."""
        if self._last_obs is None:
            return None
        lost_for = t - self._last_seen
        if self._last_obs.posture is Posture.LYING and lost_for <= self.cfg.lost_lying_hold_s:
            return Observation(Posture.LYING, still=True)
        if lost_for <= self.cfg.lost_hold_s:
            return Observation(self._last_obs.posture, still=self._last_obs.still)
        return None

    def _view(self, t: float, obs: Observation | None) -> list[Event]:
        """꽂은 자리가 알맞은지. 확인 질문이나 경보 중에는 말하지 않는다."""
        cfg = self.cfg
        if self._last_seen is not None and t - self._last_seen >= cfg.view_lost_s:
            self.placed = False
        clear_for = self._clear.update(t, obs is not None and obs.clear)
        if self._clear_at is None or self.state is not State.NORMAL:
            self._clear_at = t
            return []
        if clear_for >= cfg.view_settle_s:
            self._clear_at, self._told_to_move = t, False
            # 누워 있는 사람에게 "잘 보여요"라고 하지 않는다.
            if not self.placed and obs is not None and obs.posture is not Posture.LYING:
                self.placed = True
                return [Event.IN_VIEW]
        elif not self._told_to_move and t - self._clear_at >= cfg.view_alert_s:
            self.placed, self._told_to_move = False, True
            return [Event.OUT_OF_VIEW]
        return []

    def _work(self, t: float, dt: float, obs: Observation | None) -> list[Event]:
        if obs is not None:
            self.work_s += dt
        elif self._last_seen is None or t - self._last_seen >= self.cfg.away_reset_s:
            self.work_s = 0.0
        if self.work_s < self.cfg.work_limit_s:
            return []
        self.work_s = 0.0
        return [Event.REST_ADVICE]

    def _quiet(self, t: float, posture: Posture) -> bool:
        """취소한 뒤 같은 자세로 있는 동안은 다시 묻지 않는다."""
        if self._quiet_until is None:
            return False
        changed_for = self._changed.update(t, posture is not self._quiet_posture)
        if t >= self._quiet_until or changed_for >= self.cfg.settle_s:
            self._quiet_until = None
            return False
        return True

    def _ask(self, t: float, posture: Posture) -> list[Event]:
        self.state = State.CHECK
        self._asked_at = t
        self._asked_posture = posture
        self._rose.reset()
        return [Event.ASK]

    def _alarm(self, cause: Event) -> list[Event]:
        self.state = State.ALARM
        self._alarm_cause = cause
        return [cause]

    def _to_normal(self, t: float, posture: Posture) -> None:
        self.state = State.NORMAL
        self._alarm_cause = None
        self._lying.reset()
        self._lying_any.reset()
        self._idle.reset()
        self._changed.reset()
        self._quiet_until = t + self.cfg.cooldown_s
        self._quiet_posture = posture
