"""Clap to turn mouse control off / on. Seen by the camera, heard by the microphone, or both.

Camera: two hands in view rush together. MediaPipe often loses a hand once they
overlap, so "closing fast, then one hand vanishes" also counts.
Microphone: a clap is a loud, very sudden sound that dies away within ~0.1 s.
Speech and music build up and last longer, so they don't count.

ClapSwitch merges both sources so one clap only toggles once.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

from handtracker import skeleton as sk
from handtracker.hand import Hand


# -- camera -------------------------------------------------------------------

@dataclass
class CameraClapSettings:
    apart: float = 2.5           # hands at least this far apart (palm sizes) shortly before...
    contact: float = 1.3         # ...and this close now = clap
    merge: float = 2.0           # or this close right before one hand vanished
    window_ms: int = 450         # the whole closing movement fits in this time
    merge_ms: int = 150


def _palm(hand: Hand, aspect: float) -> Tuple[np.ndarray, float]:
    pts = hand.image_pts[:, :2] * np.array([aspect, 1.0])     # undo the image's stretch
    centre = pts[[sk.WRIST, sk.INDEX_MCP, sk.PINKY_MCP]].mean(axis=0)
    size = float(np.linalg.norm(pts[sk.MIDDLE_MCP] - pts[sk.WRIST])) or 1e-6
    return centre, size


class CameraClap:
    def __init__(self, aspect: float = 16 / 9, settings: Optional[CameraClapSettings] = None) -> None:
        self.aspect = aspect
        self.s = settings or CameraClapSettings()
        self._gaps: Deque[Tuple[int, float]] = deque()   # (t_ms, gap in palm sizes)

    def update(self, hands: List[Hand], t_ms: int) -> bool:
        while self._gaps and t_ms - self._gaps[0][0] > self.s.window_ms:
            self._gaps.popleft()
        if len(hands) < 2:
            if (self._gaps and t_ms - self._gaps[-1][0] <= self.s.merge_ms
                    and self._gaps[-1][1] <= self.s.merge and self._was_apart()):
                self._gaps.clear()
                return True
            return False
        (c0, s0), (c1, s1) = _palm(hands[0], self.aspect), _palm(hands[1], self.aspect)
        gap = float(np.linalg.norm(c0 - c1)) / ((s0 + s1) / 2.0)
        self._gaps.append((t_ms, gap))
        if gap <= self.s.contact and self._was_apart():
            self._gaps.clear()
            return True
        return False

    def _was_apart(self) -> bool:
        return any(g >= self.s.apart for _, g in self._gaps)


# -- microphone ---------------------------------------------------------------

@dataclass
class MicClapSettings:
    sample_rate: int = 16000
    block: int = 256                 # 16 ms per block
    min_peak: float = 0.25           # loudest sample (full scale = 1.0)
    over_background: float = 10.0    # block loudness vs. the room's usual loudness
    sudden: float = 4.0              # vs. the block just before it
    decay_ms: int = 120              # must have died down by then...
    decay_to: float = 0.3            # ...to this fraction of its loudness


class ClapDetector:
    """Feed audio blocks; returns True on the block that confirms a clap."""

    def __init__(self, settings: Optional[MicClapSettings] = None) -> None:
        self.s = settings or MicClapSettings()
        self._background = 0.01
        self._prev_rms = 0.0
        self._pending: Optional[Tuple[float, float]] = None   # (t, rms) of a possible clap

    def feed(self, block: np.ndarray, t: float) -> bool:
        x = np.asarray(block, dtype=np.float32).ravel()
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        prev, self._prev_rms = self._prev_rms, rms
        hit = False

        if self._pending is not None:
            t0, r0 = self._pending
            if rms <= self.s.decay_to * r0:
                self._pending, hit = None, True          # short and sharp: a clap
            elif t - t0 > self.s.decay_ms / 1000.0:
                self._pending = None                     # still loud: speech, music, a bang that rings
        elif (peak >= self.s.min_peak and rms >= self.s.over_background * self._background
              and rms >= self.s.sudden * max(prev, 1e-4)):
            self._pending = (t, rms)

        if self._pending is None and not hit:            # learn the room's usual loudness
            self._background = 0.98 * self._background + 0.02 * max(rms, 1e-4)
        return hit


class MicClap:
    """Listens on the default microphone in the background. Needs Microphone permission."""

    def __init__(self, settings: Optional[MicClapSettings] = None) -> None:
        import sounddevice as sd

        self.s = settings or MicClapSettings()
        self._detector = ClapDetector(self.s)
        self._lock = threading.Lock()
        self._claps = 0
        self._stream = sd.InputStream(samplerate=self.s.sample_rate, blocksize=self.s.block,
                                      channels=1, dtype="float32", callback=self._callback)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        if self._detector.feed(indata[:, 0], time.monotonic()):
            with self._lock:
                self._claps += 1

    def poll(self) -> bool:
        """True if a clap was heard since the last poll."""
        with self._lock:
            n, self._claps = self._claps, 0
        return n > 0

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


# -- both ---------------------------------------------------------------------

class ClapSwitch:
    """One clap, heard and seen, toggles once."""

    def __init__(self, cooldown_s: float = 1.0) -> None:
        self.cooldown_s = cooldown_s
        self._last = -1e9

    def clap(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        if now - self._last < self.cooldown_s:
            return False
        self._last = now
        return True
