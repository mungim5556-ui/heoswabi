"""노트북 시제품. 실행: python -m scarecrow.app"""

import argparse
import csv
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import outputs
from .config import Config
from .pose import SKELETON, Person, YoloPose
from .posture import Observation, Observer
from .state import Event, Machine, State

ALARMS = (Event.ALARM_FALL, Event.ALARM_IDLE, Event.ALARM_BUTTON)
COLORS = {State.NORMAL: (60, 160, 60), State.CHECK: (0, 150, 230), State.ALARM: (40, 40, 220)}  # BGR
FONTS = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/unifont/unifont_jp.otf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def read_frames(source: str) -> Iterator[tuple[float, np.ndarray]]:
    """(시각, 프레임). 카메라는 실제 시각, 영상 파일은 영상 속 시각을 쓴다."""
    live = source.isdigit()
    cap = cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened():
        sys.exit(f"영상을 열 수 없어요: {source} (카메라 권한이나 파일 경로를 확인하세요)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield (time.monotonic() if live else n / fps), frame
            n += 1
    finally:
        cap.release()


class Screen:
    def __init__(self) -> None:
        self.big, self.small = load_font(34), load_font(20)

    def draw(
        self,
        frame: np.ndarray,
        person: Person | None,
        obs: Observation | None,
        machine: Machine,
        fps: float,
        sent: str,
    ) -> np.ndarray:
        out = frame.copy()
        color = COLORS[machine.state]
        if person is not None:
            pts = person.xy.astype(int)
            for a, b in SKELETON:
                if min(person.conf[a], person.conf[b]) >= machine.cfg.min_kpt_conf:
                    cv2.line(out, tuple(map(int, pts[a])), tuple(map(int, pts[b])), color, 3)
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w, 84), color, -1)
        if machine.state is State.ALARM:
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 14)

        title = {State.NORMAL: "정상", State.CHECK: "괜찮으세요?", State.ALARM: "경보! 도움이 필요해요"}
        if obs is None:
            detail = "사람 없음"
        else:
            detail = f"{obs.posture.value} · {'움직임 없음' if obs.still else '움직임 있음'}"
        detail += f" · 작업 {int(machine.work_s // 60)}분 {int(machine.work_s % 60)}초 · {fps:.0f} FPS"

        img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        d.text((14, 6), title[machine.state], font=self.big, fill="white")
        d.text((14, 52), detail, font=self.small, fill="white")
        footer = "r 도와주세요   g 괜찮아요   q 종료"
        if sent:
            footer += f"   |   마을회관 수신: {sent}"
        d.rectangle((0, h - 34, w, h), fill=(30, 30, 30))
        d.text((14, h - 30), footer, font=self.small, fill="white")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def react(events: list[Event], speaker: outputs.Speaker, lora: outputs.FakeLoRa) -> None:
    for e in events:
        if e is Event.REST_ADVICE:
            speaker.say(outputs.REST_TEXT)
        elif e is Event.ASK:
            speaker.say(outputs.ASK_TEXT)
        elif e in ALARMS:
            speaker.say(outputs.HELP_TEXT)
            speaker.siren(True)
            lora.send(e.value)
        elif e is Event.CANCEL:
            speaker.siren(False)
            speaker.say(outputs.CANCEL_TEXT)
            lora.send(e.value)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AI 허수아비 노트북 시제품")
    ap.add_argument("--source", default="0", help="카메라 번호 또는 영상 파일 경로 (기본: 0)")
    ap.add_argument("--fast", action="store_true", help="오래 기다리는 기준을 시연용으로 줄임")
    ap.add_argument("--log", metavar="CSV", help="상태가 바뀐 시각을 CSV로 저장")
    ap.add_argument("--save", metavar="MP4", help="화면을 영상으로 저장")
    ap.add_argument("--headless", action="store_true", help="창을 띄우지 않음 (영상 파일 확인용)")
    ap.add_argument("--mute", action="store_true", help="소리 끄기")
    ap.add_argument("--field", default="1번 밭", help="알림에 넣을 밭 이름")
    ap.add_argument("--model", default="yolo26n-pose.pt", help="자세 추정 모델")
    args = ap.parse_args(argv)

    cfg = Config().fast() if args.fast else Config()
    pose, observer, machine = YoloPose(args.model), Observer(cfg), Machine(cfg)
    speaker, lora, screen = outputs.Speaker(args.mute), outputs.FakeLoRa(args.field), Screen()
    log_file = open(args.log, "w", newline="", encoding="utf-8-sig") if args.log else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["시각(초)", "사건", "상태", "자세"])

    writer, start, fps, before = None, None, 0.0, time.perf_counter()
    try:
        for t, frame in read_frames(args.source):
            start = t if start is None else start
            person = pose(frame)
            obs = observer.update(t, person)
            events = machine.update(t, obs)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - before, 1e-6) if fps else 1 / max(now - before, 1e-6)
            before = now
            view = screen.draw(frame, person, obs, machine, fps, lora.last)
            quit_now = False
            if not args.headless:
                cv2.imshow("AI Scarecrow", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("r"):
                    events += machine.press_help()
                elif key == ord("g"):
                    events += machine.press_ok()
                quit_now = key == ord("q")

            if Event.ASK in events:
                observer.forget_motion()
            react(events, speaker, lora)
            for e in events:
                posture = obs.posture.value if obs else "사람 없음"
                print(f"{t - start:7.1f}초  {e.value}", flush=True)
                if log:
                    log.writerow([f"{t - start:.2f}", e.value, machine.state.value, posture])
                    log_file.flush()
            if args.save:
                if writer is None:
                    size = (view.shape[1], view.shape[0])
                    rate = 10.0 if args.source.isdigit() else 1 / max(_step(args.source), 1e-3)
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
                writer.write(view)
            if quit_now:
                break
    except KeyboardInterrupt:
        pass
    finally:
        speaker.close()
        if writer is not None:
            writer.release()
        if log_file:
            log_file.close()
        if not args.headless:
            cv2.destroyAllWindows()


def _step(path: str) -> float:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return 1 / fps


if __name__ == "__main__":
    main()
