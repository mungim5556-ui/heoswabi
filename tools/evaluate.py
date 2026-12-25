"""시험 영상으로 판정 결과를 확인한다.

실행: python -m tools.evaluate data/clips.csv

목록 CSV의 열: 파일, 기대, 누운시각
- 파일: CSV가 있는 폴더 기준 경로
- 기대
  - 없음: 질문하지 않아야 함
  - 쓰러짐: 누운 뒤 30초 안에 "쓰러짐 감지" 경보. 늦거나 다른 경보가 울리면 틀림
  - 무동작: "움직임 없음" 경보
  - 반응: 질문에 팔을 흔들거나 일어나서 대답
- 누운시각: 눕거나 가만히 있기 시작한 시각(초). 쓰러짐은 꼭 적고, 필요 없으면 비워 둔다

관절 좌표는 data/cache에 저장해 두므로, 기준값을 바꾼 뒤에는 영상을 다시 분석하지 않는다.
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scarecrow.app import read_frames
from scarecrow.config import Config
from scarecrow.pipeline import Pipeline
from scarecrow.pose import Person, YoloPose
from scarecrow.state import Event

Track = list[tuple[float, Person | None]]
FALL_LIMIT_S = 30.0  # 쓰러진 뒤 사이렌까지의 목표 (docs/mvp.md 4절)
ALARM_NAMES = {Event.ALARM_FALL: "쓰러짐", Event.ALARM_IDLE: "무동작"}
EXPECTED = ("없음", "쓰러짐", "무동작", "반응")


@dataclass
class Result:
    outcome: str  # 없음 / 질문만 / 쓰러짐 / 무동작 / 반응
    asked: int  # 질문한 횟수
    asked_at: float | None
    alarm_at: float | None
    found: float  # 사람을 찾은 프레임 비율
    postures: Counter
    too_early: bool  # 눕기 전에 질문했는지

    def problem(self, expected: str, down_at: float | None) -> str | None:
        """기대와 다른 점. 맞으면 None."""
        if self.too_early:
            return "눕기 전 질문"
        if self.outcome != expected:
            return "다른 결과"
        if expected == "쓰러짐" and self.alarm_at - down_at > FALL_LIMIT_S:
            return f"{FALL_LIMIT_S:.0f}초 넘음"
        return None


def read_clips(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        clips = list(csv.DictReader(f))
    for clip in clips:
        clip["누운시각"] = float(clip["누운시각"]) if clip.get("누운시각") else None
        if clip["기대"] not in EXPECTED:
            raise SystemExit(f"{clip['파일']}: 기대는 {', '.join(EXPECTED)} 중 하나여야 해요 (지금: {clip['기대']})")
        if clip["기대"] == "쓰러짐" and clip["누운시각"] is None:
            raise SystemExit(f"{clip['파일']}: 쓰러짐은 누운시각을 적어야 해요")
    return clips


def extract(video: Path, model: str, fps: float, cache_dir: Path) -> Track:
    """영상에서 fps 속도로 관절을 뽑는다. 이미 뽑아 둔 것이 있으면 그대로 쓴다."""
    size = video.stat().st_size
    cache = cache_dir / f"{video.stem}-{size}-{Path(model).stem}-{fps:g}fps.npz"
    if not cache.exists():
        pose, track, due = YoloPose(model), [], 0.0
        for t, frame in read_frames(str(video)):
            if t + 1e-6 < due:
                continue
            due += 1 / fps
            track.append((t, pose(frame)))
        nan = Person(np.full((17, 2), np.nan), np.zeros(17), (np.nan,) * 4)
        people = [p or nan for _, p in track]
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            t=[t for t, _ in track],
            found=[p is not None for _, p in track],
            xy=[p.xy for p in people],
            conf=[p.conf for p in people],
            box=[p.box for p in people],
        )
    d = np.load(cache)
    rows = zip(d["t"], d["found"], d["xy"], d["conf"], d["box"])
    return [(float(t), Person(xy, conf, tuple(box)) if found else None) for t, found, xy, conf, box in rows]


def judge(track: Track, cfg: Config, down_at: float | None) -> Result:
    pipeline = Pipeline(cfg)
    asked, asked_at, alarm, alarm_at = 0, None, None, None
    answered, postures, found, counted = False, Counter(), 0, 0
    for t, person in track:
        obs, events = pipeline.step(t, person)
        if down_at is None or t >= down_at:  # 비율은 누운 뒤만 센다
            counted += 1
            found += obs is not None
            postures[obs.posture.value if obs else "못 찾음"] += 1
        if Event.ASK in events:
            asked += 1
            asked_at = t if asked_at is None else asked_at
        answered |= Event.ANSWERED in events
        for e in events:
            if e in ALARM_NAMES and alarm is None:
                alarm, alarm_at = ALARM_NAMES[e], t
    if alarm is not None:
        outcome = alarm
    elif answered:
        outcome = "반응"
    else:
        outcome = "없음" if asked_at is None else "질문만"
    too_early = asked_at is not None and down_at is not None and asked_at < down_at
    return Result(outcome, asked, asked_at, alarm_at, found / max(counted, 1), postures, too_early)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="시험 영상 평가")
    ap.add_argument("clips", type=Path, help="영상 목록 CSV")
    ap.add_argument("--models", nargs="+", default=["yolo26n-pose.pt"], help="비교할 자세 추정 모델")
    ap.add_argument("--fps", type=float, default=5.0, help="초당 분석할 프레임 수 (기본: 목표 최저 속도 5)")
    ap.add_argument("--normal", action="store_true", help="시연용으로 줄인 시간 대신 실제 기준 시간을 사용")
    args = ap.parse_args(argv)

    cfg = Config() if args.normal else Config().fast()
    clips = read_clips(args.clips)

    for model in args.models:
        print(f"\n## {Path(model).stem} ({args.fps:g} FPS)\n")
        print("| 영상 | 기대 | 결과 | 판정 | 질문까지 | 경보까지 | 사람 찾음 | 자세 |")
        print("|---|---|---|---|---|---|---|---|")
        right, quiet_s, quiet_asked = 0, 0.0, 0
        for clip in clips:
            down_at = clip["누운시각"]
            track = extract(args.clips.parent / clip["파일"], model, args.fps, args.clips.parent / "cache")
            r = judge(track, cfg, down_at)
            problem = r.problem(clip["기대"], down_at)
            right += problem is None
            if clip["기대"] == "없음" and track:
                quiet_s += track[-1][0] - track[0][0]
                quiet_asked += r.asked
            since = [
                "-" if at is None else f"{at - (down_at or 0):.1f}초" for at in (r.asked_at, r.alarm_at)
            ]
            total = sum(r.postures.values()) or 1
            mix = ", ".join(f"{name} {n / total:.0%}" for name, n in r.postures.most_common(3))
            verdict = "맞음" if problem is None else f"**틀림** ({problem})"
            print(
                f"| {clip['파일']} | {clip['기대']} | {r.outcome} | {verdict} "
                f"| {since[0]} | {since[1]} | {r.found:.0%} | {mix} |",
                flush=True,
            )
        print(f"\n{len(clips)}개 중 {right}개 맞음")
        if quiet_s:
            print(f"질문하지 않아야 하는 영상 {quiet_s / 60:.1f}분 동안 질문 {quiet_asked}번")


if __name__ == "__main__":
    main()
