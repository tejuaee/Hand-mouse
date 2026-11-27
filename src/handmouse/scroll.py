"""Two-finger scroll: index + middle up, swipe them up or down, the page follows.

Works like repeated swipes on a phone:
- The fingertips are tracked, so swinging just the fingers counts as well as moving the hand.
- Only vertical motion counts; swaying side to side is ignored.
- The first swipe picks the direction. The return movement is ignored, so swiping
  up-down-up-down keeps scrolling the same way (with a glide between swipes) instead
  of bouncing the page back and forth.
- To change direction, hold still for a moment (reverse_pause_ms) or drop the pose,
  then swipe the other way.

Natural direction by default: fingers up -> content up (you move further down the page).
Output is in content pixels: positive = content moves down the screen.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

from handtracker import skeleton as sk
from handtracker.features import CURLED, EXTENDED, HandFeatures
from handtracker.filters import OneEuroFilter
from handtracker.hand import Hand


@dataclass
class ScrollSettings:
    # Content pixels per unit of fingertip travel in the camera image (1.0 = full image
    # height), as a multiple of the screen height.
    gain: float = 3.0
    invert: bool = False            # True = classic wheel direction instead of natural
    enter_ms: int = 80              # pose must be held this long before scrolling starts
    exit_ms: int = 150              # scroll mode (cursor frozen) lasts this long after the pose drops
    # Speeds below are in image heights per second (fingertip, smoothed).
    follow_speed: float = 0.12      # slower than this doesn't scroll (stops jitter creeping the page)
    still_speed: float = 0.06       # below this the hand counts as still
    reverse_pause_ms: int = 300     # still this long -> the next swipe may go the other way
    vertical_ratio: float = 1.0     # |vy| must be >= ratio * |vx| (ignores side-to-side sway)
    velocity_window_ms: int = 60
    # Momentum after each swipe.
    flick_min_px_s: float = 400.0   # slower than this at the end of a swipe -> no glide
    momentum_tau_s: float = 0.35    # glide decays like exp(-t / tau)
    momentum_stop_px_s: float = 30.0
    max_speed_px_s: float = 12000.0
    # Smoothing on the fingertip position (on top of the core's landmark filter).
    min_cutoff: float = 1.5
    beta: float = 15.0


def is_scroll_pose(feats: Optional[HandFeatures]) -> bool:
    """Index and middle extended, ring and pinky not. Thumb doesn't matter."""
    if feats is None:
        return False
    s = feats.finger_states
    return (s["index"] == EXTENDED and s["middle"] == EXTENDED
            and s["ring"] != EXTENDED and s["pinky"] != EXTENDED)


def holds_scroll_pose(feats: Optional[HandFeatures]) -> bool:
    """Looser check once scrolling: swinging the fingers bends them, so half-bent still counts."""
    if feats is None:
        return False
    s = feats.finger_states
    return (s["index"] != CURLED and s["middle"] != CURLED
            and s["ring"] != EXTENDED and s["pinky"] != EXTENDED)


def scroll_point(hand: Hand) -> Tuple[float, float]:
    """Mean of the index and middle fingertips (image units)."""
    p = (hand.image_pts[sk.INDEX_TIP, :2] + hand.image_pts[sk.MIDDLE_TIP, :2]) / 2.0
    return float(p[0]), float(p[1])


class ScrollGesture:
    def __init__(self, screen_h: int, settings: Optional[ScrollSettings] = None) -> None:
        self.s = settings or ScrollSettings()
        self.px_per_unit = self.s.gain * screen_h
        self._filter = OneEuroFilter(self.s.min_cutoff, self.s.beta, 1.0)
        self._pose_since: Optional[int] = None      # pose seen continuously since
        self._last_pose_ms: Optional[int] = None    # last frame the pose was tracked
        self._tracking = False
        self._prev: Optional[np.ndarray] = None     # smoothed point last frame
        self._path: Deque[Tuple[int, float, float]] = deque()   # (t_ms, x, y) smoothed
        self._direction = 0                         # +1 / -1 once a swipe picked one
        self._still_since: Optional[int] = None
        self._following = False                     # page tracked the hand last frame
        self._stroke: Deque[Tuple[int, float]] = deque()   # (t_ms, total px) this swipe
        self._stroke_total = 0.0
        self._velocity = 0.0                        # glide, content px/s
        self._last_t: Optional[int] = None

    @property
    def active(self) -> bool:
        """In scroll mode: the cursor should stay still and pinches be ignored."""
        return self._tracking or (self._last_pose_ms is not None and self._last_t is not None
                                  and self._last_t - self._last_pose_ms <= self.s.exit_ms)

    @property
    def gliding(self) -> bool:
        return self._velocity != 0.0

    @property
    def direction(self) -> int:
        """+1 / -1 in content terms once a swipe locked it, 0 = either way."""
        return self._direction

    def reset(self) -> None:
        self._end_tracking()
        self._direction = 0
        self._pose_since = None
        self._last_pose_ms = None
        self._velocity = 0.0

    def update(self, hand: Optional[Hand], feats: Optional[HandFeatures], t_ms: int,
               allow_start: bool = True) -> float:
        """Returns content pixels to scroll this frame (positive = content moves down)."""
        dt = 0.0 if self._last_t is None else max(0.0, (t_ms - self._last_t) / 1000.0)
        self._last_t = t_ms

        pose = is_scroll_pose(feats) or (self._tracking and holds_scroll_pose(feats))
        if hand is None or not pose:
            self._pose_since = None
            if self._tracking:
                self._end_swipe()
                self._end_tracking()
            return self._glide(dt)

        if self._pose_since is None:
            self._pose_since = t_ms
        if not self._tracking:
            held = t_ms - self._pose_since >= self.s.enter_ms
            if not (allow_start and (held or self.active)):
                return self._glide(dt)
            self._begin_tracking(hand, t_ms)
            return self._glide(dt)

        self._last_pose_ms = t_ms
        p = self._smooth(hand, t_ms)
        dy_img = float(p[1] - self._prev[1])
        self._prev = p
        vx, vy = self._speed(t_ms, p)
        sign = -1.0 if self.s.invert else 1.0

        # Hand still for a while: the next swipe may pick a new direction.
        if math.hypot(vx, vy) < self.s.still_speed:
            if self._still_since is None:
                self._still_since = t_ms
            elif t_ms - self._still_since >= self.s.reverse_pause_ms:
                self._direction = 0
        else:
            self._still_since = None

        moving = abs(vy) >= self.s.follow_speed and abs(vy) >= self.s.vertical_ratio * abs(vx)
        d = int(np.sign(vy * sign)) if moving else 0
        if d and self._direction == 0:
            self._direction = d
        if d and d == self._direction and np.sign(dy_img * sign) == d:
            if not self._following:
                self._following = True
                self._velocity = 0.0          # the hand takes over from any glide
                self._stroke.clear()
                self._stroke_total = 0.0
                self._stroke.append((t_ms, 0.0))
            px = dy_img * self.px_per_unit * sign
            self._stroke_total += px
            self._stroke.append((t_ms, self._stroke_total))
            while len(self._stroke) > 2 and t_ms - self._stroke[0][0] > self.s.velocity_window_ms * 2:
                self._stroke.popleft()
            return px

        # Still, sideways, or the return movement: the page doesn't follow.
        if self._following:
            self._end_swipe()
        return self._glide(dt)

    # -- internals -------------------------------------------------------------

    def _smooth(self, hand: Hand, t_ms: int) -> np.ndarray:
        return self._filter(np.array(scroll_point(hand)), t_ms / 1000.0)

    def _speed(self, t_ms: int, p: np.ndarray) -> Tuple[float, float]:
        self._path.append((t_ms, float(p[0]), float(p[1])))
        while len(self._path) > 2 and t_ms - self._path[0][0] > self.s.velocity_window_ms:
            self._path.popleft()
        t0, x0, y0 = self._path[0]
        if t_ms <= t0:
            return 0.0, 0.0
        span = (t_ms - t0) / 1000.0
        return (float(p[0]) - x0) / span, (float(p[1]) - y0) / span

    def _begin_tracking(self, hand: Hand, t_ms: int) -> None:
        if not self.active:
            self._direction = 0       # pose was dropped properly: the next swipe picks again
        self._tracking = True
        self._last_pose_ms = t_ms
        self._filter.reset()
        self._prev = self._smooth(hand, t_ms)
        self._path.clear()
        self._path.append((t_ms, float(self._prev[0]), float(self._prev[1])))
        self._still_since = None
        self._following = False

    def _end_tracking(self) -> None:
        self._tracking = False
        self._prev = None
        self._path.clear()
        self._following = False

    def _end_swipe(self) -> None:
        """A swipe just ended: glide on with its speed if it was a flick."""
        self._following = False
        v = 0.0
        if len(self._stroke) >= 2:
            (t0, p0), (t1, p1) = self._stroke[0], self._stroke[-1]
            if t1 > t0:
                v = (p1 - p0) / ((t1 - t0) / 1000.0)
        v = max(-self.s.max_speed_px_s, min(self.s.max_speed_px_s, v))
        if abs(v) >= self.s.flick_min_px_s:
            self._velocity = v
        self._stroke.clear()

    def _glide(self, dt: float) -> float:
        if self._velocity == 0.0 or dt <= 0.0:
            return 0.0
        decay = math.exp(-dt / self.s.momentum_tau_s)
        # Distance covered over dt with exponential decay: v * tau * (1 - e^(-dt/tau)).
        px = self._velocity * self.s.momentum_tau_s * (1.0 - decay)
        self._velocity *= decay
        if abs(self._velocity) < self.s.momentum_stop_px_s:
            self._velocity = 0.0
        return px
