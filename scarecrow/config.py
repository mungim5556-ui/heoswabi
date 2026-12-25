"""기준 시간과 임계값. 모두 가정값이며 docs/mvp.md와 맞춘다."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # 상태 전이 (초)
    lying_still_s: float = 10.0  # 누운 채 움직임 없음 -> 확인 질문
    lying_any_s: float = 60.0  # 움직임이 보여도 이만큼 누워 있으면 -> 확인 질문
    idle_still_s: float = 180.0  # 그 밖의 자세로 움직임 없음 -> 확인 질문
    answer_wait_s: float = 10.0  # 확인 질문 뒤 기다리는 시간
    cooldown_s: float = 300.0  # 취소 뒤 같은 자세면 다시 묻지 않는 시간
    work_limit_s: float = 3600.0  # 연속 작업 -> 휴식 권고
    away_reset_s: float = 300.0  # 이만큼 자리를 비우면 작업 시간을 0으로

    # 꽂은 자리 안내
    view_settle_s: float = 3.0  # 알맞은 거리에서 이만큼 이어서 보이면 "잘 보여요"
    view_lost_s: float = 30.0  # 이만큼 안 보였다가 다시 보이면 옮겨 꽂은 것으로 보고 다시 알린다
    view_alert_s: float = 300.0  # 이만큼 제대로 못 보면 "옮겨 주세요"
    # 몸 크기(몸통 길이쯤)를 화면의 긴 변으로 나눈 값. 화각 70도에서 대략 4~6m에 해당한다.
    # 멀리 서 있는 사람은 보여도, 누우면 못 찾는다. 모델 입력(640px)을 키우면 view_min을 낮춘다.
    view_min: float = 0.055
    view_max: float = 0.10  # 이보다 크면 너무 가까워 누운 자세를 앉은 것으로 잘못 보기 쉽다

    # 사람을 놓쳤을 때 직전 상태를 유지하는 시간 (초)
    lost_hold_s: float = 5.0
    lost_lying_hold_s: float = 30.0  # 누운 사람은 모델이 자주 놓치므로 더 길게

    # 판정 흔들림 흡수 (초)
    flicker_s: float = 1.0  # 이보다 짧은 끊김은 무시
    settle_s: float = 1.5  # 이만큼 이어져야 자세가 바뀐 것으로 인정

    # 자세 판정. 길이는 모두 몸통 길이로 나눈 비율
    min_kpt_conf: float = 0.5
    lying_tilt_deg: float = 55.0  # 몸통이 수직에서 기운 각도
    lying_ankle_drop: float = 0.6  # 엉덩이-발목 높이 차가 이보다 작아야 누움
    lying_knee_drop: float = 0.35  # 발목이 안 보일 때 무릎으로 판단
    sitting_ankle_drop: float = 1.0
    sitting_knee_drop: float = 0.4
    lying_box_ratio: float = 1.2  # 다리가 안 보일 때 쓰는 상자 가로/세로 비

    # 머리나 발이 카메라를 향하게 누우면 몸통이 짧게 찍힌다. 길이는 어깨너비로 나눈 비율
    toward_width: float = 1.2  # 어깨너비가 몸통 길이의 이 배수 이상이면 몸통이 카메라 쪽을 향함
    toward_height: float = 1.8  # 머리부터 발까지의 세로 길이가 이보다 짧아야 누움
    toward_leg_drop: float = 0.5  # 엉덩이-무릎 높이 차가 이보다 크면 다리로 버티고 있음

    # 움직임
    motion_window_s: float = 3.0
    still_motion: float = 0.15  # 관절 이동량이 이보다 작으면 "움직임 없음"
    wave_window_s: float = 3.0
    wave_swing: float = 0.35  # 팔 흔들기로 볼 손목의 최소 왕복 폭
    wave_turns: int = 2  # 방향이 바뀐 횟수
    wave_conf: float = 0.8  # 가려진 손목의 떨림을 대답으로 착각하지 않도록 더 엄격하게
    wave_seen: float = 0.8  # 창 안에서 손목이 위 신뢰도로 보여야 하는 비율
    wave_raise: float = 0.2  # 손목이 어깨보다 이만큼 위에 있어야 팔을 들어 흔든 것으로 봄
    rise: float = 0.5  # 질문 때보다 어깨가 이만큼 올라가야 일어난 것으로 봄

    def fast(self) -> "Config":
        """시연용. 오래 기다려야 하는 기준만 줄인다."""
        return replace(
            self,
            idle_still_s=20.0,
            cooldown_s=30.0,
            work_limit_s=60.0,
            away_reset_s=20.0,
            view_lost_s=10.0,
            view_alert_s=20.0,
        )
