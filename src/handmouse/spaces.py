"""Four fingers swipe left / right = switch Spaces (full-screen apps), like the trackpad.

All four fingers straight (thumb doesn't matter) and a quick, mostly horizontal
swipe. Same direction as a trackpad: swipe left -> the Space to the right slides in
(Ctrl+Right), swipe right -> back (Ctrl+Left). Slower movement with an open hand
just moves the cursor. The return movement right after a swipe is ignored, so it
doesn't bounce you straight back.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from handtracker import skeleton as sk
from handtracker.features import EXTENDED, HandFeatures
from handtracker.hand import Hand

FOUR_FINGERS = ("index", "middle", "ring", "pinky")


@dataclass
class SpaceSwipeSettings:
    distance: float = 0.22        # image widths the hand must travel...
    window_ms: int = 220          # ...within this time (so ~1 image width per second)
    straightness: float = 2.0     # horizontal travel >= this x vertical travel
    cooldown_ms: int = 600        # no second swipe this soon
    return_ms: int = 700          # opposite direction ignored this long (the hand coming back)
    invert: bool = False          # True: swipe left = go left


def is_four_fingers(feats: Optional[HandFeatures]) -> bool:
    if feats is None:
        return False
    return all(feats.finger_states[f] == EXTENDED for f in FOUR_FINGERS)


def palm_point(hand: Hand) -> Tuple[float, float]:
    p = hand.image_pts[[sk.WRIST, sk.INDEX_MCP, sk.PINKY_MCP], :2].mean(axis=0)
    return float(p[0]), float(p[1])


class SpaceSwipe:
    def __init__(self, settings: Optional[SpaceSwipeSettings] = None) -> None:
        self.s = settings or SpaceSwipeSettings()
        self._path: Deque[Tuple[int, float, float]] = deque()
        self._last_fire_ms: Optional[int] = None
        self._last_dir = 0

    def reset(self) -> None:
        self._path.clear()

    def update(self, hand: Optional[Hand], feats: Optional[HandFeatures], t_ms: int) -> int:
        """+1 = go to the Space on the right, -1 = on the left, 0 = nothing."""
        if hand is None or not is_four_fingers(feats):
            self._path.clear()
            return 0
        x, y = palm_point(hand)
        self._path.append((t_ms, x, y))
        while len(self._path) > 1 and t_ms - self._path[0][0] > self.s.window_ms:
            self._path.popleft()

        t0, x0, y0 = self._path[0]
        dx, dy = x - x0, y - y0
        if abs(dx) < self.s.distance or abs(dx) < self.s.straightness * abs(dy):
            return 0

        hand_dir = 1 if dx > 0 else -1                 # +1 = hand moved to your right
        if self._last_fire_ms is not None:
            since = t_ms - self._last_fire_ms
            if since < self.s.cooldown_ms:
                return 0
            if hand_dir == -self._last_dir and since < self.s.return_ms:
                self._path.clear()                     # the hand coming back: ignore
                return 0
        self._last_fire_ms, self._last_dir = t_ms, hand_dir
        self._path.clear()
        space = -hand_dir                              # trackpad: swipe left -> Space to the right
        return -space if self.s.invert else space


class QuartzSpaceKeys:
    """Presses Ctrl+Left / Ctrl+Right (Mission Control's "Move left/right a space"). macOS only."""

    CONTROL, LEFT, RIGHT = 59, 123, 124

    def __init__(self) -> None:
        import Quartz

        self._q = Quartz

    def switch(self, direction: int) -> None:
        q = self._q
        ctrl = q.kCGEventFlagMaskControl
        # Real arrow keys also carry the Fn and number-pad flags; Mission Control expects them.
        arrow_flags = ctrl | q.kCGEventFlagMaskSecondaryFn | q.kCGEventFlagMaskNumericPad
        key = self.RIGHT if direction > 0 else self.LEFT
        for code, down, flags in ((self.CONTROL, True, ctrl), (key, True, arrow_flags),
                                  (key, False, arrow_flags), (self.CONTROL, False, 0)):
            ev = q.CGEventCreateKeyboardEvent(None, code, down)
            q.CGEventSetFlags(ev, flags)
            q.CGEventPost(q.kCGHIDEventTap, ev)
