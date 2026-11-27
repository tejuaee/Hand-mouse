"""Hand position -> screen position.

The pointer is the index knuckle (INDEX_MCP), not the fingertip: the knuckle
barely moves when you pinch, so clicking doesn't drag the cursor off target.
Only an inner region of the camera image maps to the whole screen, so you can
reach the screen corners without your hand leaving the frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from handtracker import skeleton as sk
from handtracker.filters import OneEuroFilter
from handtracker.hand import Hand

POINTER_LANDMARK = sk.INDEX_MCP


@dataclass
class CursorSettings:
    # Inner part of the camera image (0..1) that maps to the full screen.
    region: Tuple[float, float, float, float] = (0.2, 0.15, 0.8, 0.75)   # x0, y0, x1, y1
    # Extra smoothing on top of the core's landmark filter. Lower min_cutoff = steadier
    # when still; higher beta = less lag on fast moves.
    min_cutoff: float = 0.5
    beta: float = 4.0
    deadzone_px: float = 1.5          # ignore sub-pixel jitter when the hand is still
    click_freeze_ms: int = 120        # hold the cursor still right after a pinch press


class CursorMapper:
    def __init__(self, screen_size: Tuple[int, int], settings: Optional[CursorSettings] = None) -> None:
        self.screen_w, self.screen_h = screen_size
        self.s = settings or CursorSettings()
        x0, y0, x1, y1 = self.s.region
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"bad cursor region {self.s.region}")
        self._filter = OneEuroFilter(self.s.min_cutoff, self.s.beta, 1.0)
        self._last: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._filter.reset()
        self._last = None

    def to_screen(self, point: Tuple[float, float], t_ms: int) -> Tuple[float, float]:
        """Image point (0..1) -> screen pixels, clamped, smoothed and deadzoned."""
        x0, y0, x1, y1 = self.s.region
        u = np.clip((point[0] - x0) / (x1 - x0), 0.0, 1.0)
        v = np.clip((point[1] - y0) / (y1 - y0), 0.0, 1.0)
        u, v = self._filter(np.array([u, v]), t_ms / 1000.0)
        x = float(np.clip(u, 0, 1)) * (self.screen_w - 1)
        y = float(np.clip(v, 0, 1)) * (self.screen_h - 1)
        if self._last is not None and np.hypot(x - self._last[0], y - self._last[1]) < self.s.deadzone_px:
            return self._last
        self._last = (x, y)
        return self._last


def pointer_point(hand: Hand) -> Tuple[float, float]:
    p = hand.image_pts[POINTER_LANDMARK]
    return (float(p[0]), float(p[1]))
