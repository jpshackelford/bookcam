"""Audible cues: short synthesized tones plus optional speech, via the OS's own players."""

import math
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050


def _tone(notes: list[tuple[float, float]], volume: float = 0.7) -> np.ndarray:
    parts = []
    for freq, seconds in notes:
        t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
        envelope = np.minimum(1.0, t / 0.005) * np.exp(-3.0 * t / seconds)
        parts.append(np.sin(2 * math.pi * freq * t) * envelope)
    return (np.concatenate(parts) * volume * 32767).astype(np.int16)


SOUNDS = {
    # Page captured: turn now. Short, bright, rising.
    "turn": [(988, 0.07), (1319, 0.12)],
    # Page needs attention: low, double buzz.
    "flag": [(220, 0.14), (180, 0.14), (220, 0.14)],
    "start": [(660, 0.08), (880, 0.08), (1175, 0.12)],
    "done": [(1175, 0.08), (880, 0.08), (660, 0.14)],
}


def _write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())


class Cues:
    def __init__(self, enabled: bool = True, speak: bool = True):
        self.enabled = enabled
        self._speak_enabled = speak
        self._lock = threading.Lock()
        self._procs: list[subprocess.Popen] = []
        self._timers: list[threading.Timer] = []
        self._dir = Path(tempfile.mkdtemp(prefix="pageturn-sounds-"))
        self._paths = {}
        for name, notes in SOUNDS.items():
            self._paths[name] = self._dir / f"{name}.wav"
            _write_wav(self._paths[name], _tone(notes))
        self._player = self._find_player()
        self._speaker = self._find_speaker()
        if enabled and self._player is None:
            print("WARNING: no audio player found; falling back to the terminal bell.", file=sys.stderr)

    @staticmethod
    def _find_player() -> list[str] | None:
        if sys.platform == "win32":
            return ["winsound"]
        candidates = ["afplay"] if sys.platform == "darwin" else ["paplay", "aplay", "ffplay"]
        for name in candidates:
            if shutil.which(name):
                return [name, "-nodisp", "-autoexit", "-loglevel", "quiet"] if name == "ffplay" else [name]
        return None

    @staticmethod
    def _find_speaker() -> list[str] | None:
        for name in ("say", "espeak-ng", "espeak", "spd-say"):
            if shutil.which(name):
                return [name]
        return ["powershell"] if sys.platform == "win32" else None

    def _reap(self) -> None:
        self._procs = [p for p in self._procs if p.poll() is None]

    def play(self, name: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._reap()
            if self._player == ["winsound"]:
                import winsound

                winsound.PlaySound(str(self._paths[name]), winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif self._player:
                self._procs.append(subprocess.Popen([*self._player, str(self._paths[name])],
                                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            else:
                print("\a", end="", flush=True)

    def _spawn_say(self, text: str) -> None:
        with self._lock:
            self._reap()
            if self._speaker == ["powershell"]:
                script = ("Add-Type -AssemblyName System.Speech; "
                          f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')")
                cmd = ["powershell", "-NoProfile", "-Command", script]
            else:
                assert self._speaker is not None
                cmd = [*self._speaker, text]
            self._procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

    def say(self, text: str, delay_s: float = 0.0) -> None:
        if not (self.enabled and self._speak_enabled and self._speaker):
            return
        if delay_s > 0:
            timer = threading.Timer(delay_s, self._spawn_say, args=(text,))
            timer.daemon = True
            with self._lock:
                self._timers.append(timer)
            timer.start()
        else:
            self._spawn_say(text)

    def close(self) -> None:
        with self._lock:
            timers = list(self._timers)
            self._timers.clear()
        for t in timers:
            t.cancel()
        with self._lock:
            procs = list(self._procs)
            self._procs.clear()
        for p in procs:
            p.wait(timeout=10)
        shutil.rmtree(self._dir, ignore_errors=True)
