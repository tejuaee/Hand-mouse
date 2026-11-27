from collections import deque

import numpy as np
import pytest

from handtracker.features import CURLED, EXTENDED, HALF, HandFeatures
from handtracker.hand import Hand

from handmouse.cursor import CursorMapper, CursorSettings, POINTER_LANDMARK
from handmouse.driver import MouseDriver
from handmouse.fingers import FingerPinch, PinchSettings, is_fist


class FakeMouse:
    def __init__(self):
        self.calls = []

    def move(self, x, y):
        self.calls.append(("move", round(x), round(y)))

    def press(self):
        self.calls.append(("press",))

    def release(self):
        self.calls.append(("release",))

    def right_click(self):
        self.calls.append(("right_click",))

    def kinds(self):
        return [c[0] for c in self.calls if c[0] != "move"]


def hand(x, y, ts, hid=1):
    pts = np.zeros((21, 3))
    pts[POINTER_LANDMARK, :2] = (x, y)
    # Tracker label "Left" = the person's right hand (the driver swaps labels back).
    return Hand(id=hid, handedness="Left", score=1.0, image_pts=pts, world_pts=np.zeros((21, 3)),
                timestamp_ms=ts, mirrored=True, history=deque())


def feats(pinch=None, fist=False):
    """Open hand by default; pinch="index"/"middle"/... brings that fingertip to the thumb."""
    d = {f: 1.0 for f in ("index", "middle", "ring", "pinky")}
    if pinch:
        d[pinch] = 0.1
    states = {f: EXTENDED for f in ("thumb", "index", "middle", "ring", "pinky")}
    if pinch:
        states[pinch] = HALF
    if fist:
        states = {f: CURLED for f in states}
        d = {f: 0.2 for f in d}                    # thumb rests near the fingertips
    return HandFeatures(angles=np.zeros(15), finger_states=states, pinch=d,
                        palm_normal=np.zeros(3), palm_facing="camera", velocity=(0.0, 0.0))


def unsmoothed():
    return CursorSettings(min_cutoff=1e6, beta=0.0, deadzone_px=0.0, click_freeze_ms=0)


def driver(armed=True, cursor=None):
    mouse = FakeMouse()
    return MouseDriver(CursorMapper((1000, 1000), cursor or unsmoothed()), mouse, armed=armed), mouse


def step(d, x, y, t, f):
    h = hand(x, y, t)
    d.update([h], t, {h.id: f})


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


def test_finger_pinch_debounce_and_release():
    p = FingerPinch(PinchSettings())
    assert p.update(feats("index"), 0) == (None, None)        # not held long enough yet
    assert p.update(feats("index"), 60) == ("index", None)
    assert p.update(feats(), 100) == (None, None)             # opened, waiting release_ms
    assert p.update(feats(), 170) == (None, "index")


def test_fist_is_not_a_pinch():
    assert is_fist(feats(fist=True)) and not is_fist(feats("index"))
    p = FingerPinch(PinchSettings())
    for t in range(0, 300, 33):
        assert p.update(feats(fist=True), t) == (None, None)


def test_disarmed_never_touches_mouse():
    d, mouse = driver(armed=False)
    for t in range(0, 200, 33):
        step(d, 0.5, 0.5, t, feats("index"))
    assert mouse.calls == [] and d.cursor is not None


def test_index_pinch_drags():
    d, mouse = driver()
    t = 0
    for x, f in [(0.5, feats()), (0.5, feats("index")), (0.5, feats("index")), (0.5, feats("index")),
                 (0.6, feats("index")), (0.6, feats()), (0.6, feats()), (0.6, feats()), (0.6, feats())]:
        step(d, x, 0.5, t, f)
        t += 33
    assert mouse.kinds() == ["press", "release"]
    moves = [c for c in mouse.calls if c[0] == "move"]
    assert moves[-1][1] > moves[0][1]       # cursor moved right while held


def test_middle_pinch_right_clicks_once():
    d, mouse = driver()
    for t in range(0, 300, 33):
        step(d, 0.5, 0.5, t, feats("middle"))
    assert mouse.kinds() == ["right_click"] and not d.pressed


def test_unassigned_finger_does_nothing():
    d, mouse = driver()
    for t in range(0, 300, 33):
        step(d, 0.5, 0.5, t, feats("ring"))
    assert mouse.kinds() == []


def test_fist_freezes_cursor_and_never_clicks():
    d, mouse = driver()
    step(d, 0.5, 0.5, 0, feats())
    before = d.cursor
    for i, t in enumerate(range(33, 400, 33)):
        step(d, 0.5 + 0.01 * i, 0.5, t, feats(fist=True))
    assert d.cursor == before and mouse.kinds() == []
    step(d, 0.7, 0.5, 450, feats())          # open again: follows
    assert d.cursor != before


def test_click_freeze_holds_cursor_after_press():
    s = unsmoothed(); s.click_freeze_ms = 120
    d, mouse = driver(cursor=s)
    step(d, 0.5, 0.5, 0, feats("index"))
    step(d, 0.5, 0.5, 60, feats("index"))     # pinch confirmed here
    before = d.cursor
    step(d, 0.52, 0.5, 93, feats("index"))    # wobble during the click
    assert d.cursor == before
    step(d, 0.52, 0.5, 250, feats("index"))
    assert d.cursor != before


def test_lost_hand_and_disarm_release_button():
    d, mouse = driver()
    step(d, 0.5, 0.5, 0, feats("index")); step(d, 0.5, 0.5, 60, feats("index"))
    d.update([], 100, {})                      # hand lost
    assert mouse.kinds() == ["press", "release"]

    step(d, 0.5, 0.5, 200, feats("index")); step(d, 0.5, 0.5, 260, feats("index"))
    d.armed = False
    assert mouse.kinds() == ["press", "release", "press", "release"]
    assert not d.pressed


# -- four-finger swipes ---------------------------------------------------------

from handmouse.spaces import SpaceSwipe, SpaceSwipeSettings, is_four_fingers


def palm_hand(x, ts, y=0.5):
    pts = np.zeros((21, 3))
    pts[:, 0], pts[:, 1] = x, y
    return Hand(id=1, handedness="Left", score=1.0, image_pts=pts, world_pts=np.zeros((21, 3)),
                timestamp_ms=ts, mirrored=True, history=deque())


def swipe(sw, xs, t0=0, f=None, ys=None):
    out, t = [], t0
    for i, x in enumerate(xs):
        out.append(sw.update(palm_hand(x, t, ys[i] if ys else 0.5), f or feats(), t))
        t += 33
    return out, t


def test_four_finger_pose():
    assert is_four_fingers(feats()) and not is_four_fingers(feats(fist=True))


def test_swipe_left_goes_to_space_on_the_right_like_trackpad():
    out, _ = swipe(SpaceSwipe(), [0.7, 0.6, 0.5, 0.4, 0.3])
    assert [o for o in out if o] == [1]
    s = SpaceSwipeSettings(invert=True)
    out, _ = swipe(SpaceSwipe(s), [0.3, 0.4, 0.5, 0.6, 0.7])
    assert [o for o in out if o] == [1]


def test_return_movement_and_slow_moves_are_ignored():
    sw = SpaceSwipe()
    out, t = swipe(sw, [0.7, 0.6, 0.5, 0.4, 0.3])
    back, t = swipe(sw, [0.3, 0.4, 0.5, 0.6, 0.7], t0=t)
    assert sum(1 for o in out if o) == 1 and not any(back)
    slow, _ = swipe(SpaceSwipe(), list(np.linspace(0.7, 0.3, 40)))   # 1.3 s: cursor movement
    assert not any(slow)


def test_diagonal_or_not_four_fingers_does_not_switch():
    out, _ = swipe(SpaceSwipe(), [0.7, 0.6, 0.5, 0.4, 0.3], ys=[0.2, 0.3, 0.4, 0.5, 0.6])
    assert not any(out)
    out, _ = swipe(SpaceSwipe(), [0.7, 0.6, 0.5, 0.4, 0.3], f=feats("index"))
    assert not any(out)


def test_driver_switches_space_only_when_armed():
    class Keys:
        def __init__(self):
            self.calls = []

        def switch(self, d):
            self.calls.append(d)

    for armed in (False, True):
        keys = Keys()
        d = MouseDriver(CursorMapper((1000, 1000), unsmoothed()), FakeMouse(), armed=armed,
                        spaces=SpaceSwipe(), space_keys=keys)
        for i, x in enumerate([0.7, 0.6, 0.5, 0.4, 0.3]):
            h = palm_hand(x, i * 33)
            d.update([h], i * 33, {h.id: feats()})
        assert keys.calls == ([1] if armed else [])
        assert d.last_action and "Space" in d.last_action


def tight_pinch():
    """Index bent all the way to the thumb, other fingers folded: looks curled, but tips touch."""
    f = feats(fist=True)
    f.pinch["index"] = 0.08
    return f


def test_tight_pinch_with_folded_fingers_still_clicks():
    assert not is_fist(tight_pinch())
    d, mouse = driver()
    for t in range(0, 200, 33):
        step(d, 0.5, 0.5, t, tight_pinch())
    assert mouse.kinds() == ["press"]


def test_index_pinch_with_middle_nearby_still_left_clicks():
    f = feats("index"); f.pinch["middle"] = 0.22      # middle fingertip near, but clearly further
    d, mouse = driver()
    for t in range(0, 200, 33):
        step(d, 0.5, 0.5, t, f)
    assert mouse.kinds() == ["press"]


def test_too_close_to_call_fires_neither_button():
    f = feats("index"); f.pinch["middle"] = 0.13      # index 0.10 vs middle 0.13
    d, mouse = driver()
    for t in range(0, 400, 33):
        step(d, 0.5, 0.5, t, f)
    assert mouse.kinds() == [] and d.pinch.unclear


def test_index_brushing_thumb_on_way_to_middle_pinch_gives_right_click_only():
    d, mouse = driver()
    t = 0
    for f in [feats("index")] + [feats("middle")] * 8:  # one frame of index, then middle
        step(d, 0.5, 0.5, t, f); t += 33
    for f in [feats()] * 5:
        step(d, 0.5, 0.5, t, f); t += 33
    assert mouse.kinds() == ["right_click"]


def test_wobbly_distances_do_not_flip_fingers():
    rng = np.random.default_rng(0)
    d, mouse = driver()
    for i, t in enumerate(range(0, 600, 33)):
        f = feats("middle")
        f.pinch["middle"] = 0.10 + rng.normal(0, 0.03)
        f.pinch["index"] = 0.24 + rng.normal(0, 0.03)   # noisy, sometimes close
        step(d, 0.5, 0.5, t, f)
    assert mouse.kinds() == ["right_click"]


def test_pinch_survives_a_one_frame_flicker():
    p = FingerPinch(PinchSettings())
    for t, f in [(0, feats("index")), (33, feats("index")), (66, feats())]:   # blip at 66
        p.update(f, t)
    fired = [p.update(feats("index"), t)[0] for t in (99, 132, 165)]
    assert "index" in fired
