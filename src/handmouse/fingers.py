"""Each finger has its own job: touch the thumb to a fingertip to run that finger's action.

    thumb + index   left button (hold to drag)
    thumb + middle  right click
    thumb + ring    (free)
    thumb + pinky   (free)

Change FINGER_ACTIONS to reassign fingers. A fist does nothing: in a fist the thumb
rests near the fingertips, so pinches are ignored while the hand is closed.
"""

from __future__ import annotations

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
    press: float = 0.30          # thumb-fingertip distance (palm sizes) to close a pinch
    release: float = 0.42        # ...and to open it again (gap = no flicker)
    press_ms: int = 50           # must stay closed this long: a hand closing into a fist
                                 # passes through "pinch" for a frame or two
    release_ms: int = 60         # must stay open this long before it counts
    margin: float = 0.85         # the chosen finger must be this much closer than the next one
    touch: float = 0.18          # fingertip this close to the thumb = a deliberate pinch, even
                                 # with the other fingers folded (a fist's thumb sits further off)
    gap_ms: int = 70             # a pinch still forming survives a flicker this long


def is_fist(feats: Optional[HandFeatures], touch: float = PinchSettings.touch) -> bool:
    """Index, middle and ring curled, and no fingertip pressed right against the thumb.

    A tight pinch with the other fingers folded can look curled too, but there the
    fingertip touches the thumb tip; in a fist the thumb rests on the side of the fingers.
    """
    if feats is None:
        return False
    s = feats.finger_states
    if not (s["index"] == CURLED and s["middle"] == CURLED and s["ring"] == CURLED):
        return False
    return min(feats.pinch.get(f, float("inf")) for f in PINCH_FINGERS) >= touch


@dataclass
class FingerPinch:
    """Which finger (if any) is touching the thumb, with debounce and hysteresis."""

    s: PinchSettings = field(default_factory=PinchSettings)
    finger: Optional[str] = None            # currently pinched finger
    _candidate: Optional[str] = None
    _candidate_since: int = 0
    _candidate_seen: int = 0
    _open_since: Optional[int] = None

    def reset(self) -> Optional[str]:
        """Forget everything. Returns the finger that was pinched, if any."""
        was = self.finger
        self.finger, self._candidate, self._open_since = None, None, None
        return was

    def update(self, feats: Optional[HandFeatures], t_ms: int) -> Tuple[Optional[str], Optional[str]]:
        """Returns (finger that just closed, finger that just opened); either may be None."""
        if self.finger is not None:
            d = feats.pinch.get(self.finger, float("inf")) if feats is not None else float("inf")
            if d <= self.s.release:
                self._open_since = None
                return None, None
            if self._open_since is None:
                self._open_since = t_ms
            if t_ms - self._open_since >= self.s.release_ms:
                return None, self.reset()
            return None, None

        cand = self._closest(feats)
        if cand is None:
            if self._candidate is not None and t_ms - self._candidate_seen > self.s.gap_ms:
                self._candidate = None
            return None, None
        if cand != self._candidate:
            self._candidate, self._candidate_since = cand, t_ms
        self._candidate_seen = t_ms
        if t_ms - self._candidate_since >= self.s.press_ms:
            self.finger, self._candidate, self._open_since = cand, None, None
            return cand, None
        return None, None

    def _closest(self, feats: Optional[HandFeatures]) -> Optional[str]:
        if feats is None or is_fist(feats, self.s.touch):
            return None
        dists = sorted((feats.pinch.get(f, float("inf")), f) for f in PINCH_FINGERS)
        (d0, f0), (d1, _) = dists[0], dists[1]
        if d0 < self.s.press and d0 < self.s.margin * d1:
            return f0
        return None
