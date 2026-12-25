"""소리와 알림. 재생 프로그램이 없으면 조용히 넘어가고 화면 글자로 대신한다."""

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

ASK_TEXT = "괜찮으세요? 괜찮으시면 일어나거나 팔을 들어 흔들어 주세요."
IN_VIEW_TEXT = "잘 보여요."
OUT_OF_VIEW_TEXT = "잘 안 보여요. 저를 옮겨 주세요."
REST_TEXT = "오래 일하셨어요. 그늘에서 쉬고 물을 드세요."
HELP_TEXT = "도움을 요청하고 있어요."
CANCEL_TEXT = "알겠습니다. 경보를 멈출게요."


def make_siren(path: Path, seconds: float = 2.0, rate: int = 22050) -> None:
    """두 음을 오가는 사이렌."""
    phase, frames = 0.0, bytearray()
    for i in range(int(seconds * rate)):
        freq = 960 if (i / rate) % 1.0 < 0.5 else 770
        phase += 2 * math.pi * freq / rate
        frames += struct.pack("<h", int(24000 * math.sin(phase)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


def _play_command(path: Path) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", str(path)]
    if sys.platform == "win32":
        script = "(New-Object Media.SoundPlayer $env:SCARECROW_WAV).PlaySync()"
        return ["powershell", "-NoProfile", "-Command", script]
    for name in ("paplay", "aplay"):
        if shutil.which(name):
            return [name, str(path)]
    return None


def _say_command(text: str) -> list[str] | None:
    if sys.platform == "darwin":
        return ["say", "-v", "Yuna", text]
    if sys.platform == "win32":
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:SCARECROW_TEXT)"
        )
        return ["powershell", "-NoProfile", "-Command", script]
    if shutil.which("espeak-ng"):
        return ["espeak-ng", "-v", "ko", text]
    return None


class Speaker:
    def __init__(self, mute: bool = False):
        self.mute = mute
        self._siren_on = threading.Event()
        self._playing: subprocess.Popen | None = None
        self._dir = tempfile.TemporaryDirectory()
        self._wav = Path(self._dir.name) / "siren.wav"
        if not mute:
            make_siren(self._wav)

    def _start(self, cmd: list[str] | None, **env: str) -> subprocess.Popen | None:
        if self.mute or cmd is None:
            return None
        try:
            return subprocess.Popen(
                cmd,
                env={**os.environ, **env},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None

    def say(self, text: str) -> None:
        self._start(_say_command(text), SCARECROW_TEXT=text)

    def siren(self, on: bool) -> None:
        if on and not self._siren_on.is_set():
            self._siren_on.set()
            threading.Thread(target=self._loop, daemon=True).start()
        elif not on:
            self._siren_on.clear()
            if self._playing is not None:
                self._playing.terminate()

    def _loop(self) -> None:
        while self._siren_on.is_set():
            self._playing = self._start(_play_command(self._wav), SCARECROW_WAV=str(self._wav))
            if self._playing is None:
                return
            if self._playing.wait() != 0:
                return  # 소리 장치가 없으면 반복하지 않는다

    def close(self) -> None:
        self.siren(False)
        self._dir.cleanup()


class FakeLoRa:
    """모의 LoRa. 키트에서는 send만 실제 모듈로 바꾼다."""

    def __init__(self, field: str):
        self.field = field
        self.last = ""

    def send(self, what: str) -> None:
        self.last = f"{self.field}, {what}"
        print(f"[LoRa 모의 송신] {self.last}", flush=True)
