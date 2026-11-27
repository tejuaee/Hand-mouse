"""Turns tracked hands + pinch events into mouse moves, presses and releases.

Pinch (thumb + index) = left button down, open = up, so a pinch-and-move drags.
Disarmed by default: the cursor preview runs but the real mouse isn't touched.
"""

from __future__ import annotations

from typing import List, Optional, Protocol, Tuple

from handtracker.gestures import GestureEvent
from handtracker.hand import Hand

from .cursor import CursorMapper, pointer_point


class Mouse(Protocol):
    def move(self, x: float, y: float) -> None: ...
    def press(self) -> None: ...
    def release(self) -> None: ...


class MouseDriver:
    def __init__(self, mapper: CursorMapper, mouse: Mouse, armed: bool = False,
                 log=print) -> None:
        self.mapper = mapper
        self.mouse = mouse
        self._armed = armed
        self._log = log
        self.hand_id: Optional[int] = None
        self.cursor: Optional[Tuple[float, float]] = None
        self.pressed = False
        self._freeze_until = -1

    @property
    def armed(self) -> bool:
        return self._armed

    @armed.setter
    def armed(self, value: bool) -> None:
        if not value and self.pressed:
            self._release()
        self._armed = value

    def update(self, hands: List[Hand], events: List[GestureEvent], t_ms: int) -> None:
        # A pinch_up for the current hand counts even if the hand is gone (lost-hand release).
        for ev in events:
            if ev.name == "pinch_up" and ev.hand_id == self.hand_id and self.pressed:
                self._release()

        hand = self._pick(hands)
        if hand is None:
            self.hand_id = None
            self.mapper.reset()
            return
        if hand.id != self.hand_id:
            if self.pressed:
                self._release()
            self.hand_id = hand.id
            self.mapper.reset()

        if t_ms >= self._freeze_until or self.cursor is None:
            self.cursor = self.mapper.to_screen(pointer_point(hand), t_ms)
            if self._armed:
                self.mouse.move(*self.cursor)

        for ev in events:
            if ev.hand_id != hand.id:
                continue
            if ev.name == "pinch_down" and not self.pressed:
                self._freeze_until = t_ms + self.mapper.s.click_freeze_ms
                if self._armed:
                    self.mouse.press()
                    self.pressed = True
            elif ev.name == "pinch_up" and self.pressed:
                self._release()

    def close(self) -> None:
        if self.pressed:
            self._release()

    def _release(self) -> None:
        self.mouse.release()
        self.pressed = False

    def _pick(self, hands: List[Hand]) -> Optional[Hand]:
        if not hands:
            return None
        for h in hands:          # stick with the hand we're already following
            if h.id == self.hand_id:
                return h
        return hands[0]


class PynputMouse:
    """Real mouse via pynput. Needs Accessibility permission on macOS."""

    def __init__(self) -> None:
        from pynput import mouse

        self._m = mouse.Controller()
        self._left = mouse.Button.left

    def move(self, x: float, y: float) -> None:
        self._m.position = (int(round(x)), int(round(y)))

    def press(self) -> None:
        self._m.press(self._left)

    def release(self) -> None:
        self._m.release(self._left)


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
