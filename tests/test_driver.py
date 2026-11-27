from collections import deque

import numpy as np
import pytest

from handtracker.gestures.events import PINCH, GestureEvent
from handtracker.hand import Hand

from handmouse.cursor import CursorMapper, CursorSettings, POINTER_LANDMARK
from handmouse.driver import MouseDriver


class FakeMouse:
    def __init__(self):
        self.calls = []

    def move(self, x, y):
        self.calls.append(("move", round(x), round(y)))

    def press(self):
        self.calls.append(("press",))

    def release(self):
        self.calls.append(("release",))

    def kinds(self):
        return [c[0] for c in self.calls if c[0] != "move"]


def hand(x, y, ts, hid=1):
    pts = np.zeros((21, 3))
    pts[POINTER_LANDMARK, :2] = (x, y)
    return Hand(id=hid, handedness="Right", score=1.0, image_pts=pts, world_pts=np.zeros((21, 3)),
                timestamp_ms=ts, mirrored=True, history=deque())


def ev(name, ts, hid=1):
    return GestureEvent(name=name, kind=PINCH, hand_id=hid, handedness="Right", timestamp_ms=ts)


def unsmoothed():
    return CursorSettings(min_cutoff=1e6, beta=0.0, deadzone_px=0.0, click_freeze_ms=0)


def test_region_maps_to_full_screen_and_clamps():
    m = CursorMapper((1000, 500), unsmoothed())
    assert m.to_screen((0.2, 0.15), 0) == pytest.approx((0, 0))
    m.reset()
    assert m.to_screen((0.8, 0.75), 0) == pytest.approx((999, 499))
    m.reset()
    assert m.to_screen((0.0, 1.0), 0) == pytest.approx((0, 499))   # outside region clamps


def test_bad_region_rejected():
    with pytest.raises(ValueError):
        CursorMapper((100, 100), CursorSettings(region=(0.8, 0.1, 0.2, 0.9)))


def test_smoothing_reduces_jitter():
    m = CursorMapper((1000, 1000))
    rng = np.random.default_rng(0)
    xs = [m.to_screen((0.5 + rng.normal(0, 0.003), 0.45), i * 33)[0] for i in range(90)]
    raw_std = 0.003 / 0.6 * 999
    assert np.std(xs[15:]) < raw_std / 3


def test_disarmed_never_touches_mouse():
    mouse = FakeMouse()
    d = MouseDriver(CursorMapper((1000, 1000), unsmoothed()), mouse, armed=False)
    d.update([hand(0.5, 0.5, 0)], [ev("pinch_down", 0)], 0)
    d.update([hand(0.6, 0.5, 33)], [ev("pinch_up", 33)], 33)
    assert mouse.calls == [] and d.cursor is not None


def test_pinch_drag_press_move_release():
    mouse = FakeMouse()
    d = MouseDriver(CursorMapper((1000, 1000), unsmoothed()), mouse, armed=True)
    d.update([hand(0.5, 0.5, 0)], [], 0)
    d.update([hand(0.5, 0.5, 33)], [ev("pinch_down", 33)], 33)
    d.update([hand(0.6, 0.5, 66)], [], 66)
    d.update([hand(0.6, 0.5, 99)], [ev("pinch_up", 99)], 99)
    assert mouse.kinds() == ["press", "release"]
    moves = [c for c in mouse.calls if c[0] == "move"]
    assert moves[-1][1] > moves[0][1]       # cursor moved right while held


def test_click_freeze_holds_cursor_after_press():
    s = unsmoothed(); s.click_freeze_ms = 120
    mouse = FakeMouse()
    d = MouseDriver(CursorMapper((1000, 1000), s), mouse, armed=True)
    d.update([hand(0.5, 0.5, 0)], [ev("pinch_down", 0)], 0)
    before = d.cursor
    d.update([hand(0.52, 0.5, 33)], [], 33)       # wobble during the click
    assert d.cursor == before
    d.update([hand(0.52, 0.5, 200)], [], 200)
    assert d.cursor != before


def test_lost_hand_and_disarm_release_button():
    mouse = FakeMouse()
    d = MouseDriver(CursorMapper((1000, 1000), unsmoothed()), mouse, armed=True)
    d.update([hand(0.5, 0.5, 0)], [ev("pinch_down", 0)], 0)
    d.update([], [ev("pinch_up", 400)], 400)        # engine's lost-hand release
    assert mouse.kinds() == ["press", "release"]

    d.update([hand(0.5, 0.5, 500)], [ev("pinch_down", 500)], 500)
    d.armed = False
    assert mouse.kinds() == ["press", "release", "press", "release"]
    assert not d.pressed
