from scarecrow.config import Config
from scarecrow.posture import Observation, Posture
from scarecrow.state import Event, Machine, State

CFG = Config()
LYING = Observation(Posture.LYING, still=True)
SITTING = Observation(Posture.SITTING, still=True)
WORKING = Observation(Posture.SITTING)
VIEW = (Event.IN_VIEW, Event.OUT_OF_VIEW)
WALKING = Observation(Posture.STANDING, got_up=True)


class Run:
    def __init__(self):
        self.m, self.t, self.log = Machine(CFG), 0.0, []

    def play(self, obs, seconds, step=0.2):
        for _ in range(round(seconds / step)):
            self.t += step
            self.log += [(round(self.t, 1), e) for e in self.m.update(self.t, obs)]
        return self

    @property
    def events(self):
        return [e for _, e in self.log if e not in VIEW]

    @property
    def view(self):
        return [e for _, e in self.log if e in VIEW]

    def when(self, event):
        return next(t for t, e in self.log if e is event)


def test_fall_asks_then_alarms():
    r = Run().play(WALKING, 5).play(LYING, 25)
    assert r.events == [Event.ASK, Event.ALARM_FALL]
    assert 15 <= r.when(Event.ASK) <= 15.6
    assert r.when(Event.ALARM_FALL) - 5 <= 30
    assert r.m.state is State.ALARM


def test_working_never_asks():
    assert Run().play(WORKING, 1800).events == []


def test_sitting_still_waits_longer():
    r = Run().play(SITTING, 170)
    assert r.events == []
    assert r.play(SITTING, 25).events == [Event.ASK, Event.ALARM_IDLE]


def test_wave_answers():
    r = Run().play(LYING, 12).play(Observation(Posture.LYING, waved=True), 0.2)
    assert r.events == [Event.ASK, Event.ANSWERED] and r.m.state is State.NORMAL


def test_getting_up_answers_but_one_bad_frame_does_not():
    r = Run().play(LYING, 12).play(WALKING, 0.2).play(LYING, 12)
    assert r.events == [Event.ASK, Event.ALARM_FALL]
    assert Run().play(LYING, 12).play(WALKING, 3).events == [Event.ASK, Event.ANSWERED]


def test_question_is_not_answered_by_posture_alone():
    # 발을 카메라 쪽으로 두고 쓰러지면 "서 있음"으로 보일 수 있다.
    # 질문 직후 움직임을 아직 모르는 동안 그 자세를 대답으로 치면 경보가 취소된다.
    r = Run().play(Observation(Posture.STANDING, still=True), 181).play(Observation(Posture.STANDING), 12)
    assert r.events == [Event.ASK, Event.ALARM_IDLE]
    assert Run().play(LYING, 12).play(WORKING, 12).events == [Event.ASK, Event.ALARM_FALL]


def test_lying_with_some_motion_is_asked_within_a_minute():
    r = Run().play(WALKING, 5).play(Observation(Posture.LYING), 75)
    assert r.events == [Event.ASK, Event.ALARM_FALL]
    assert 65 <= r.when(Event.ASK) <= 66
    assert Run().play(Observation(Posture.LYING), 50).play(WALKING, 5).play(Observation(Posture.LYING), 50).events == []


def test_disappearing_after_question_is_no_answer():
    assert Run().play(LYING, 12).play(None, 12).events == [Event.ASK, Event.ALARM_FALL]


def test_losing_a_lying_person_still_asks():
    assert Run().play(LYING, 3).play(None, 12).events == [Event.ASK]


def test_leaving_the_view_does_not_ask():
    assert Run().play(WALKING, 5).play(None, 600).events == []


def test_ok_button_silences_until_posture_changes():
    r = Run().play(LYING, 12)
    assert r.m.press_ok() == [Event.ANSWERED]
    r.log.clear()
    assert r.play(LYING, 60).events == []
    assert r.play(WALKING, 5).play(LYING, 12).events == [Event.ASK]


def test_asks_again_after_cooldown():
    r = Run().play(LYING, 12)
    r.m.press_ok()
    r.log.clear()
    assert r.play(LYING, 290).events == []
    assert r.play(LYING, 15).events == [Event.ASK]


def test_help_button_alarms_at_once_and_only_ok_stops_it():
    r = Run().play(WALKING, 1)
    assert r.m.press_help() == [Event.ALARM_BUTTON]
    assert r.m.press_help() == []
    assert r.play(WALKING, 30).events == [] and r.m.state is State.ALARM
    assert r.m.press_ok() == [Event.CANCEL] and r.m.state is State.NORMAL
    assert r.m.press_ok() == []


def test_rest_advice_every_work_hour():
    assert Run().play(WORKING, 3590).events == []
    r = Run().play(WORKING, 7300, step=0.5)
    assert r.events == [Event.REST_ADVICE] * 2


def test_leaving_resets_work_time():
    r = Run().play(WORKING, 3000, step=0.5).play(None, 310, step=0.5).play(WORKING, 3000, step=0.5)
    assert r.events == []


def test_short_break_keeps_work_time():
    r = Run().play(WORKING, 3000, step=0.5).play(None, 60, step=0.5).play(WORKING, 700, step=0.5)
    assert r.events == [Event.REST_ADVICE]


CLEAR = Observation(Posture.STANDING, clear=True)
FAR = Observation(Posture.STANDING)  # 보이지만 누우면 못 찾는 거리


def test_says_once_when_placed_well():
    r = Run().play(CLEAR, 600)
    assert r.view == [Event.IN_VIEW] and r.when(Event.IN_VIEW) <= 4 and r.m.placed
    assert Run().play(CLEAR, 2).view == []  # 지나가는 사람


def test_short_absence_is_not_a_move_but_a_long_one_is():
    assert Run().play(CLEAR, 10).play(None, 20).play(CLEAR, 10).view == [Event.IN_VIEW]
    assert Run().play(CLEAR, 10).play(None, 40).play(CLEAR, 10).view == [Event.IN_VIEW] * 2


def test_asks_to_be_moved_once_after_five_minutes():
    for obs in (None, FAR):
        assert Run().play(CLEAR, 10).play(obs, 290).view == [Event.IN_VIEW]
        r = Run().play(CLEAR, 10).play(obs, 1200)
        assert r.view == [Event.IN_VIEW, Event.OUT_OF_VIEW] and not r.m.placed
        assert r.play(CLEAR, 5).view[-1] is Event.IN_VIEW
    assert Run().play(None, 1200).view == [Event.OUT_OF_VIEW]


def test_does_not_say_seen_well_to_a_lying_person():
    r = Run().play(Observation(Posture.LYING, still=True, clear=True), 30)
    assert r.view == [] and r.events == [Event.ASK, Event.ALARM_FALL]


def test_no_placement_voice_during_an_alarm():
    r = Run().play(CLEAR, 10)
    r.m.press_help()
    assert r.play(None, 1200).view == [Event.IN_VIEW]
    r.m.press_ok()
    assert r.play(None, 290).view == [Event.IN_VIEW]
    assert r.play(None, 20).view == [Event.IN_VIEW, Event.OUT_OF_VIEW]
