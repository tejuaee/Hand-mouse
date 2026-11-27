from collections import deque

import numpy as np

from handtracker import skeleton as sk
from handtracker.features import CURLED, EXTENDED, HALF, HandFeatures
from handtracker.hand import Hand

from handmouse.cursor import CursorMapper, CursorSettings
from handmouse.driver import MouseDriver
from handmouse.scroll import ScrollGesture, ScrollSettings, is_scroll_pose

SCREEN_H = 1000


class FakeMouse:
    def __init__(self):
        self.moves = 0

    def move(self, x, y):
        self.moves += 1

    def press(self):
        pass

    def release(self):
        pass


class FakeScroller:
    def __init__(self):
        self.px = []

    def scroll(self, px):
        self.px.append(px)


def hand(y, ts, hid=1, side="Right", x=0.5):
    pts = np.zeros((21, 3))
    pts[:, 0] = x
    pts[:, 1] = y
    return Hand(id=hid, handedness=side, score=1.0, image_pts=pts, world_pts=np.zeros((21, 3)),
                timestamp_ms=ts, mirrored=True, history=deque())


def feats(scroll_pose=True, index=EXTENDED):
    states = {"thumb": CURLED, "index": index, "middle": EXTENDED if scroll_pose else CURLED,
              "ring": CURLED, "pinky": CURLED}
    return HandFeatures(angles=np.zeros(15), finger_states=states, pinch={"index": 1.0},
                        palm_normal=np.zeros(3), palm_facing="camera", velocity=(0.0, 0.0))


def raw():
    """No smoothing, so numbers are exact."""
    return ScrollSettings(min_cutoff=1e6, beta=0.0, enter_ms=60)


class Run:
    def __init__(self, settings=None):
        self.g = ScrollGesture(SCREEN_H, settings or raw())
        self.t = 0

    def go(self, ys, xs=None, pose=True, f=None):
        out = []
        for i, y in enumerate(ys):
            x = xs[i] if xs else 0.5
            out.append(self.g.update(hand(y, self.t, x=x), f or feats(pose), self.t))
            self.t += 33
        return out

    def hold(self, y, n, pose=True):
        return self.go([y] * n, pose=pose)

    def start(self, y=0.5):
        return self.hold(y, 3)          # enter_ms, then tracking begins


def ramp(a, b, n):
    return list(np.linspace(a, b, n + 1)[1:])


def test_pose_detection():
    assert is_scroll_pose(feats(True))
    assert not is_scroll_pose(feats(False))
    open_palm = feats(True); open_palm.finger_states["ring"] = EXTENDED
    assert not is_scroll_pose(open_palm)


def test_fingers_up_scrolls_content_up_one_to_one():
    r = Run(); r.start(0.5)
    out = r.go(ramp(0.5, 0.4, 4))                     # fingertips move up
    assert all(px < 0 for px in out)                  # content moves up (further down the page)
    assert abs(sum(out) - (-0.10 * 3.0 * SCREEN_H)) < 1.0


def test_invert_flips_direction():
    s = raw(); s.invert = True
    r = Run(s); r.start(0.5)
    assert sum(r.go(ramp(0.5, 0.4, 4))) > 0


def test_return_swipe_is_ignored_so_repeated_swipes_keep_going():
    s = raw(); s.flick_min_px_s = 1e9                 # no glide, to look at the hand alone
    r = Run(s); r.start(0.5)
    up1 = r.go(ramp(0.5, 0.4, 4))
    back = r.go(ramp(0.4, 0.5, 4))                    # return movement
    up2 = r.go(ramp(0.5, 0.4, 4))
    assert sum(back) == 0
    assert sum(up1) < 0 and sum(up2) < 0
    assert abs(sum(up1) + sum(up2) - (-0.2 * 3.0 * SCREEN_H)) < 1.0


def test_sideways_sway_does_not_scroll():
    r = Run(); r.start(0.5)
    xs = [0.5 + 0.08 * np.sin(i / 2) for i in range(30)]
    ys = [0.5 + 0.01 * np.sin(i / 2) for i in range(30)]
    assert sum(abs(px) for px in r.go(ys, xs)) == 0


def test_hold_still_then_swipe_the_other_way():
    s = raw(); s.flick_min_px_s = 1e9
    r = Run(s); r.start(0.5)
    r.go(ramp(0.5, 0.4, 4))
    r.hold(0.4, 12)                                   # ~400 ms still
    down = r.go(ramp(0.4, 0.5, 4))
    assert sum(down) > 0


def test_dropping_pose_frees_direction():
    s = raw(); s.flick_min_px_s = 1e9
    r = Run(s); r.start(0.5)
    r.go(ramp(0.5, 0.4, 4))
    r.hold(0.4, 8, pose=False)                        # relax fingers > exit_ms
    r.start(0.4)
    assert sum(r.go(ramp(0.4, 0.5, 4))) > 0


def test_half_bent_fingers_keep_scrolling():
    r = Run(); r.start(0.5)
    out = r.go(ramp(0.5, 0.4, 4), f=feats(True, index=HALF))   # fingers bend while swinging
    assert sum(out) < 0


def test_flick_glides_then_stops():
    r = Run(); r.start(0.6)
    r.go(ramp(0.6, 0.3, 3))                           # fast swipe up
    glide = r.hold(0.3, 120)                          # stop: page keeps going, then stops
    assert glide[0] < 0 and sum(glide) < 0
    assert abs(glide[-1]) < abs(glide[0]) and not r.g.gliding


def test_driver_freezes_cursor_and_scrolls_only_when_armed():
    for armed in (False, True):
        mouse, scroller = FakeMouse(), FakeScroller()
        d = MouseDriver(CursorMapper((1000, SCREEN_H), CursorSettings(click_freeze_ms=0)), mouse,
                        armed=armed, scroll=ScrollGesture(SCREEN_H, raw()), scroller=scroller)
        t = 0
        for y in [0.5, 0.5, 0.5] + ramp(0.5, 0.4, 4):
            h = hand(y, t, side="Left")               # tracker label "Left" = real right hand
            d.update([h], t, {h.id: feats(True)})
            t += 33
        assert d.scrolling
        assert mouse.moves <= (2 if armed else 0)     # only before the pose kicked in
        assert (sum(scroller.px) < 0) if armed else scroller.px == []


def test_driver_follows_real_right_hand_with_label_fix():
    mouse = FakeMouse()
    d = MouseDriver(CursorMapper((1000, 1000)), mouse, armed=True)
    d.update([hand(0.5, 0, hid=1, side="Right")], 0)        # reversed label: really the left
    assert d.hand_id is None and mouse.moves == 0
    d.update([hand(0.5, 33, hid=1, side="Right"), hand(0.5, 33, hid=2, side="Left")], 33)
    assert d.hand_id == 2
    d.update([hand(0.5, 66, hid=2, side="Right")], 66)      # label flicker: keep following
    assert d.hand_id == 2

    d = MouseDriver(CursorMapper((1000, 1000)), FakeMouse(), swap_handedness=False)
    d.update([hand(0.5, 0, hid=1, side="Right")], 0)
    assert d.hand_id == 1
