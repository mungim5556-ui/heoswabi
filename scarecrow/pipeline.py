"""관절 -> 판정 -> 상태 전이. 앱과 평가 도구가 같은 흐름을 쓰도록 한곳에 둔다."""

from .config import Config
from .pose import Person
from .posture import Observation, Observer
from .state import Event, Machine


class Pipeline:
    def __init__(self, cfg: Config):
        self.observer = Observer(cfg)
        self.machine = Machine(cfg)

    def step(self, t: float, person: Person | None) -> tuple[Observation | None, list[Event]]:
        obs = self.observer.update(t, person)
        events = self.machine.update(t, obs)
        if Event.ASK in events:
            self.observer.forget_motion()
        return obs, events
