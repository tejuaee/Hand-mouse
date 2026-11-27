"""Turns tracked hands into mouse moves, clicks and scrolls.

Open or relaxed hand = the cursor follows. Fist = nothing (cursor stays, no clicks).
Thumb + a fingertip = that finger's action (fingers.py): index = left button
(hold to drag), middle = right click.
Four fingers swipe left / right = switch Spaces (spaces.py).
Two-finger pose (index + middle up) = scroll: the cursor holds still and the page
follows the hand up/down (see scroll.py).
Only the chosen hand (default: the person's right hand) is followed.
Disarmed by default: the cursor preview runs but the real mouse isn't touched.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Tuple

from handtracker.features import HandFeatures
from handtracker.hand import Hand

from .cursor import CursorMapper, pointer_point
from .fingers import FINGER_ACTIONS, FingerPinch, PinchSettings, is_fist
from .scroll import ScrollGesture
from .spaces import SpaceSwipe

HANDS = ("right", "left", "any")


class Mouse(Protocol):
    def move(self, x: float, y: float) -> None: ...
    def press(self) -> None: ...          # left button
    def release(self) -> None: ...
    def right_click(self) -> None: ...


class SpaceKeys(Protocol):
    def switch(self, direction: int) -> None: ...      # +1 = Space to the right


class Scroller(Protocol):
    def scroll(self, content_px: float) -> None: ...   # positive = content moves down


class MouseDriver:
    def __init__(self, mapper: CursorMapper, mouse: Mouse, armed: bool = False,
                 log=print, scroll: Optional[ScrollGesture] = None,
                 scroller: Optional[Scroller] = None, hand: str = "right",
                 swap_handedness: bool = True, pinch: Optional[PinchSettings] = None,
                 actions: Optional[Dict[str, Optional[str]]] = None,
                 spaces: Optional[SpaceSwipe] = None, space_keys: Optional[SpaceKeys] = None,
                 debug_pinch: bool = False) -> None:
        if hand not in HANDS:
            raise ValueError(f"hand must be one of {HANDS}, got {hand!r}")
        self.mapper = mapper
        self.mouse = mouse
        self.scroll = scroll
        self.scroller = scroller
        self.spaces = spaces
        self.space_keys = space_keys
        self.hand = hand
        # The core's Left/Right labels come out reversed with the mirrored camera feed,
        # so by default they're swapped back here.
        self.swap_handedness = swap_handedness
        self.scrolled_px = 0.0           # running total, for the preview
        self._armed = armed
        self._log = log
        self.hand_id: Optional[int] = None
        self.cursor: Optional[Tuple[float, float]] = None
        self.pressed = False             # left button held
        self.pinch = FingerPinch(pinch or PinchSettings())
        self.actions = dict(FINGER_ACTIONS if actions is None else actions)
        self.fist = False
        self.debug_pinch = debug_pinch
        self._was_unclear = False
        self.last_action: Optional[str] = None   # for the preview
        self._freeze_until = -1

    @property
    def armed(self) -> bool:
        return self._armed

    @armed.setter
    def armed(self, value: bool) -> None:
        if not value:
            if self.pressed:
                self._release()
            if self.scroll is not None:
                self.scroll.reset()       # stop any glide
        self._armed = value

    @property
    def scrolling(self) -> bool:
        return self.scroll is not None and self.scroll.active

    def update(self, hands: List[Hand], t_ms: int,
               feats: Optional[Dict[int, HandFeatures]] = None) -> None:
        hand = self._pick(hands)
        if hand is not None and hand.id != self.hand_id:
            if self.hand_id is not None and self.scroll is not None:
                self.scroll.reset()       # a different hand took over
            self._drop_hand()
            self.hand_id = hand.id
        hf = feats.get(hand.id) if (feats and hand is not None) else None

        # Scroll first: it also runs with no hand, so a flick out of frame keeps gliding.
        if self.scroll is not None:
            px = self.scroll.update(hand, hf, t_ms, allow_start=not self.pressed)
            if px:
                self.scrolled_px += px
                if self._armed and self.scroller is not None:
                    self.scroller.scroll(px)

        if hand is None:
            self._drop_hand()
            self.hand_id = None
            return

        if self.scrolling:
            self.pinch.reset()
            return                        # cursor holds still; scroll events go where it points

        if self.spaces is not None and not self.pressed:
            way = self.spaces.update(hand, hf, t_ms)
            if way:
                self.last_action = f"four fingers: Space {'right ->' if way > 0 else '<- left'}"
                if self._armed and self.space_keys is not None:
                    self.space_keys.switch(way)

        closed, opened = self.pinch.update(hf, t_ms)
        self.fist = is_fist(hf, self.pinch.s.touch, self.pinch.dists or None)
        if self.debug_pinch:
            self._debug(closed, opened)
        if opened is not None:
            self._finger_up(opened)

        if not self.fist and (t_ms >= self._freeze_until or self.cursor is None):
            self.cursor = self.mapper.to_screen(pointer_point(hand), t_ms)
            if self._armed:
                self.mouse.move(*self.cursor)

        if closed is not None:
            self._finger_down(closed, t_ms)

    def _debug(self, closed: Optional[str], opened: Optional[str]) -> None:
        d = "  ".join(f"{f}={v:.2f}" for f, v in self.pinch.dists.items())
        if closed:
            self._log(f"[pinch] {closed} CLOSED -> {self.actions.get(closed)}   {d}")
        if opened:
            self._log(f"[pinch] {opened} opened")
        if self.pinch.unclear and not self._was_unclear:
            self._log(f"[pinch] unclear, waiting   {d}")
        self._was_unclear = self.pinch.unclear

    def _finger_down(self, finger: str, t_ms: int) -> None:
        action = self.actions.get(finger)
        if action is None:
            return
        self._freeze_until = t_ms + self.mapper.s.click_freeze_ms   # click lands where you aimed
        self.last_action = f"{finger}: {action}"
        if not self._armed:
            return
        if action == "left" and not self.pressed:
            self.mouse.press()
            self.pressed = True
        elif action == "right":
            self.mouse.right_click()

    def _finger_up(self, finger: str) -> None:
        if self.actions.get(finger) == "left" and self.pressed:
            self._release()

    def _drop_hand(self) -> None:
        """Hand lost or switched: never leave a button held, start fresh."""
        if self.pressed:
            self._release()
        self.pinch.reset()
        self.mapper.reset()
        self.fist = False
        if self.spaces is not None:
            self.spaces.reset()

    def close(self) -> None:
        if self.pressed:
            self._release()

    def _release(self) -> None:
        self.mouse.release()
        self.pressed = False

    def _pick(self, hands: List[Hand]) -> Optional[Hand]:
        for h in hands:          # stick with the hand we're already following
            if h.id == self.hand_id:   # (even if its Left/Right label flickers for a frame)
                return h
        for h in hands:
            if self.hand == "any" or self.side(h) == self.hand:
                return h
        return None

    def side(self, h: Hand) -> str:
        """The person's real hand: "left" or "right"."""
        label = h.handedness.lower()
        if self.swap_handedness:
            label = {"left": "right", "right": "left"}.get(label, label)
        return label


class PynputMouse:
    """Real mouse via pynput. Needs Accessibility permission on macOS."""

    def __init__(self) -> None:
        from pynput import mouse

        self._m = mouse.Controller()
        self._left = mouse.Button.left
        self._right = mouse.Button.right

    def move(self, x: float, y: float) -> None:
        self._m.position = (int(round(x)), int(round(y)))

    def press(self) -> None:
        self._m.press(self._left)

    def release(self) -> None:
        self._m.release(self._left)

    def right_click(self) -> None:
        self._m.click(self._right)


class QuartzScroller:
    """Pixel-precise scroll events (what a trackpad sends) via Quartz. macOS only."""

    def __init__(self) -> None:
        import Quartz

        self._q = Quartz
        self._rest = 0.0

    def scroll(self, content_px: float) -> None:
        # Wheel delta > 0 moves content down (the view toward the top of the page).
        total = content_px + self._rest
        step = int(round(total))
        self._rest = total - step
        if step == 0:
            return
        q = self._q
        ev = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 1, step)
        q.CGEventPost(q.kCGHIDEventTap, ev)


class PynputScroller:
    """Fallback for other platforms: line-based wheel steps, so it's coarser."""

    PX_PER_LINE = 40.0

    def __init__(self) -> None:
        from pynput import mouse

        self._m = mouse.Controller()
        self._rest = 0.0

    def scroll(self, content_px: float) -> None:
        total = content_px / self.PX_PER_LINE + self._rest
        lines = int(total)
        self._rest = total - lines
        if lines:
            self._m.scroll(0, lines)


def make_scroller() -> Scroller:
    try:
        return QuartzScroller()
    except ImportError:
        return PynputScroller()


def screen_size() -> Tuple[int, int]:
    try:
        import Quartz  # installed with pynput on macOS

        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        return int(b.size.width), int(b.size.height)
    except Exception:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
