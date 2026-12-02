"""Each finger has its own job: touch the thumb to a fingertip to run that finger's action.

    thumb + index   left button (hold to drag)
    thumb + middle  right click
    thumb + ring    (free)
    thumb + pinky   (free)

Change FINGER_ACTIONS to reassign fingers. A fist does nothing: in a fist the thumb
rests near the fingertips, so pinches are ignored while the hand is closed.

Telling fingers apart: the thumb sits between the index and middle fingertips, so
both are often close to it. The distances are smoothed over a few frames, and a
finger only wins when it's clearly closer than the next one (ratio *and* gap). While
it's unclear, nothing fires: a late click is better than the wrong button.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from handtracker.features import CURLED, HandFeatures

PINCH_FINGERS: Tuple[str, ...] = ("index", "middle", "ring", "pinky")

# Actions: "left" = hold left button while pinched (click or drag),
# "right" = one right click when the pinch closes, None = nothing.
FINGER_ACTIONS: Dict[str, Optional[str]] = {
    "index": "left",
    "middle": "right",
    "ring": None,
    "pinky": None,
}


@dataclass
class PinchSettings:
    # Tuned on recordings: quick, light taps bottom out around 0.33-0.45, a relaxed
    # hand rests at 0.6+ and an open hand at 0.8-1.2.
    press: float = 0.45          # thumb-fingertip distance (palm sizes) to close a pinch
    release: float = 0.55        # ...and to open it again (gap = no flicker)
    # The winner must beat the runner-up by both of these, or nothing fires yet.
    ratio: float = 0.65          # winner <= ratio x runner-up
    gap: float = 0.07            # runner-up - winner >= gap (palm sizes)
    # How long a finger must win, frame after frame, before its action fires. A hand
    # closing into a fist passes through "pinch" for a frame or two, and the index tip
    # often brushes the thumb on the way to a middle pinch; the ratio/gap test above
    # already rejects that, and a longer wait for middle missed most quick right clicks.
    press_ms: int = 40
    press_ms_by_finger: Dict[str, int] = field(default_factory=dict)
    release_ms: int = 60         # must stay open this long before it counts
    gap_ms: int = 70             # a pinch still forming survives a tracking flicker this long
    smooth_ms: float = 30.0      # time constant for averaging the distances
    touch: float = 0.18          # fingertip this close to the thumb = a deliberate pinch, even
                                 # with the other fingers folded (a fist's thumb sits further off)


def is_fist(feats: Optional[HandFeatures], touch: float = 0.18,
            dists: Optional[Dict[str, float]] = None) -> bool:
    """Index, middle and ring curled, and no fingertip pressed right against the thumb.

    A tight pinch with the other fingers folded can look curled too, but there the
    fingertip touches the thumb tip; in a fist the thumb rests on the side of the fingers.
    """
    if feats is None:
        return False
    s = feats.finger_states
    if not (s["index"] == CURLED and s["middle"] == CURLED and s["ring"] == CURLED):
        return False
    d = dists or feats.pinch
    return min(d.get(f, float("inf")) for f in PINCH_FINGERS) >= touch


@dataclass
class FingerPinch:
    """Which finger (if any) is touching the thumb, with smoothing, debounce and hysteresis."""

    s: PinchSettings = field(default_factory=PinchSettings)
    finger: Optional[str] = None            # currently pinched finger
    unclear: bool = False                   # two fingers about equally close right now
    dists: Dict[str, float] = field(default_factory=dict)   # smoothed distances
    _candidate: Optional[str] = None
    _candidate_since: int = 0
    _candidate_seen: int = 0
    _open_since: Optional[int] = None
    _t: Optional[int] = None

    def reset(self) -> Optional[str]:
        """Forget everything. Returns the finger that was pinched, if any."""
        was = self.finger
        self.finger, self._candidate, self._open_since = None, None, None
        self.dists, self._t, self.unclear = {}, None, False
        return was

    def update(self, feats: Optional[HandFeatures], t_ms: int) -> Tuple[Optional[str], Optional[str]]:
        """Returns (finger that just closed, finger that just opened); either may be None."""
        self._smooth(feats, t_ms)
        if self.finger is not None:
            # Locked onto one finger until it opens: no switching mid-pinch.
            d = self.dists.get(self.finger, float("inf"))
            if d <= self.s.release:
                self._open_since = None
                return None, None
            if self._open_since is None:
                self._open_since = t_ms
            if t_ms - self._open_since >= self.s.release_ms:
                return None, self.reset()
            return None, None

        cand = self._winner(feats)
        if cand is None:
            if self._candidate is not None and t_ms - self._candidate_seen > self.s.gap_ms:
                self._candidate = None
            return None, None
        if cand != self._candidate:
            self._candidate, self._candidate_since = cand, t_ms
        self._candidate_seen = t_ms
        need = self.s.press_ms_by_finger.get(cand, self.s.press_ms)
        if t_ms - self._candidate_since >= need:
            self.finger, self._candidate, self._open_since = cand, None, None
            return cand, None
        return None, None

    def _smooth(self, feats: Optional[HandFeatures], t_ms: int) -> None:
        if feats is None:
            return
        raw = {f: feats.pinch.get(f, float("inf")) for f in PINCH_FINGERS}
        if not self.dists or self._t is None:
            self.dists = dict(raw)
        else:
            a = 1.0 - math.exp(-max(0, t_ms - self._t) / self.s.smooth_ms)
            self.dists = {f: self.dists[f] + a * (raw[f] - self.dists[f]) for f in PINCH_FINGERS}
        self._t = t_ms

    def _winner(self, feats: Optional[HandFeatures]) -> Optional[str]:
        self.unclear = False
        if feats is None or not self.dists or is_fist(feats, self.s.touch, self.dists):
            return None
        ranked = sorted((d, f) for f, d in self.dists.items())
        (d0, f0), (d1, _) = ranked[0], ranked[1]
        if d0 >= self.s.press:
            return None
        if d0 <= self.s.ratio * d1 and d1 - d0 >= self.s.gap:
            return f0
        self.unclear = True                 # close, but can't tell which finger yet
        return None
