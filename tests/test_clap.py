from collections import deque

import numpy as np

from handtracker import skeleton as sk
from handtracker.hand import Hand

from handmouse.clap import CameraClap, ClapDetector, ClapSwitch, MicClapSettings


def palm(cx, ts, hid):
    pts = np.zeros((21, 3))
    pts[:, 0], pts[:, 1] = cx, 0.5
    pts[sk.MIDDLE_MCP, 1] = 0.4                # palm size 0.1 in image height
    return Hand(id=hid, handedness="Left", score=1.0, image_pts=pts, world_pts=np.zeros((21, 3)),
                timestamp_ms=ts, mirrored=True, history=deque())


def run(cam, gaps_x, drop_last=False):
    hits, t = [], 0
    for i, g in enumerate(gaps_x):
        hands = [palm(0.5 - g / 2, t, 1), palm(0.5 + g / 2, t, 2)]
        if drop_last and i == len(gaps_x) - 1:
            hands = hands[:1]
        hits.append(cam.update(hands, t))
        t += 33
    return hits


def test_camera_clap_hands_rush_together():
    assert any(run(CameraClap(aspect=1.0), [0.4, 0.3, 0.2, 0.1]))


def test_camera_clap_when_a_hand_vanishes_on_contact():
    assert run(CameraClap(aspect=1.0), [0.4, 0.3, 0.18, 0.18], drop_last=True)[-1]


def test_hands_held_close_or_moving_slowly_is_not_a_clap():
    assert not any(run(CameraClap(aspect=1.0), [0.1] * 20))
    slow = list(np.linspace(0.4, 0.1, 40))      # 1.3 s to close
    assert not any(run(CameraClap(aspect=1.0), slow))


def sound(blocks, s=MicClapSettings()):
    det, hits = ClapDetector(s), []
    for i, b in enumerate(blocks):
        hits.append(det.feed(b, i * s.block / s.sample_rate))
    return hits


def quiet(rng, n=1):
    return [rng.normal(0, 0.005, 256) for _ in range(n)]


def test_mic_hears_a_clap():
    rng = np.random.default_rng(0)
    clap = rng.normal(0, 0.3, 256)
    assert sum(sound(quiet(rng, 50) + [clap] + quiet(rng, 10))) == 1


def test_mic_ignores_sustained_loud_sound():
    rng = np.random.default_rng(1)
    loud = [rng.normal(0, 0.3, 256) for _ in range(30)]     # half a second of noise
    assert sum(sound(quiet(rng, 50) + loud)) == 0


def test_switch_toggles_once_per_clap():
    sw = ClapSwitch(cooldown_s=1.0)
    assert sw.clap(10.0) and not sw.clap(10.2) and sw.clap(11.5)
