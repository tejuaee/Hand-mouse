"""Hand mouse app: camera -> handtracker pipeline -> cursor + pinch clicks."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

import cv2

from handtracker.camera import CameraError, find_camera, open_camera
from handtracker.config import Config
from handtracker.pipeline import Pipeline
from handtracker.renderer import Renderer

from .clap import CameraClap, ClapSwitch, MicClap
from .background import keep_running_in_background, window_closed
from .cursor import CursorMapper, CursorSettings, pointer_point
from .driver import HANDS, MouseDriver, PynputMouse, make_scroller, screen_size
from .recorder import ClipRecorder
from .scroll import ScrollGesture, ScrollSettings
from .spaces import QuartzSpaceKeys, SpaceSwipe, SpaceSwipeSettings

WINDOW = "Hand Mouse"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Move the mouse with your hand; pinch to click and drag, "
                                            "index + middle finger up to scroll.")
    p.add_argument("--camera", type=int, default=None, help="camera index (default: first with a picture)")
    p.add_argument("--armed", action="store_true", help="control the real mouse from the start")
    p.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="part of the camera image (0..1) that maps to the whole screen")
    p.add_argument("--smooth", type=float, default=None,
                   help="cursor steadiness when still (min_cutoff, default 0.5; lower = steadier)")
    p.add_argument("--hand", choices=HANDS, default="right",
                   help="which of your hands controls the mouse (default: right)")
    p.add_argument("--scroll-speed", type=float, default=1.0,
                   help="scroll speed multiplier (default 1.0)")
    p.add_argument("--scroll-invert", action="store_true",
                   help="classic wheel direction instead of natural (hand up = content up)")
    p.add_argument("--no-scroll", action="store_true", help="disable two-finger scrolling")
    p.add_argument("--no-spaces", action="store_true",
                   help="disable four-finger swipes for switching Spaces / full-screen apps")
    p.add_argument("--spaces-invert", action="store_true",
                   help="swipe left = go to the Space on the left (default: like the trackpad)")
    p.add_argument("--debug-pinch", action="store_true",
                   help="print fingertip distances whenever a pinch fires or is unclear (for tuning)")
    p.add_argument("--no-clap", action="store_true", help="don't toggle the mouse with a clap")
    p.add_argument("--no-mic", action="store_true",
                   help="detect claps with the camera only (no microphone)")
    p.add_argument("--no-hand-fix", action="store_true",
                   help="don't swap the tracker's Left/Right labels (use if left and right come out reversed)")
    return p.parse_args(argv)


def run(a: argparse.Namespace) -> int:
    # Two hands: the right one is still found while the left is in view, and claps need both.
    cfg = Config(max_hands=2 if (a.hand != "any" or not a.no_clap) else 1)
    settings = CursorSettings()
    if a.region:
        settings.region = tuple(a.region)
    if a.smooth is not None:
        settings.min_cutoff = a.smooth

    index = a.camera if a.camera is not None else (find_camera() or 0)
    try:
        camera = open_camera(index, cfg.width, cfg.height, mirror=True, threaded=True)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        pipeline = Pipeline(cfg, mirrored=True)
    except FileNotFoundError as e:
        camera.release()
        print(f"error: {e}", file=sys.stderr)
        return 1

    sw, sh = screen_size()
    scroll = None
    if not a.no_scroll:
        ss = ScrollSettings(invert=a.scroll_invert)
        ss.gain *= a.scroll_speed
        scroll = ScrollGesture(sh, ss)
    driver = MouseDriver(CursorMapper((sw, sh), settings), PynputMouse(), armed=a.armed,
                         scroll=scroll, scroller=make_scroller() if scroll else None, hand=a.hand,
                         swap_handedness=not a.no_hand_fix,
                         debug_pinch=a.debug_pinch, **_spaces(a))
    renderer = Renderer(cfg)
    renderer.flags.show_features = False
    print(f"[mouse] screen {sw}x{sh}. Mouse is {'ARMED' if driver.armed else 'disarmed'}: "
          f"{'clap or ' if not a.no_clap else ''}press C to toggle, R to record a clip, Q to quit.")

    cam_clap = None if a.no_clap else CameraClap(cfg.width / cfg.height)
    mic_clap = None
    if not (a.no_clap or a.no_mic):
        try:
            mic_clap = MicClap()
            print("[mouse] listening for claps on the microphone.")
        except Exception as e:
            print(f"[mouse] microphone unavailable ({e}); claps seen by the camera only.",
                  file=sys.stderr)
    switch = ClapSwitch()
    rec = ClipRecorder()

    if keep_running_in_background():
        print("[mouse] background mode on: keeps tracking while other apps are in front.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *camera.resolution)
    try:
        while True:
            item = camera.read()
            if item is None:
                break
            frame, ts = item
            result = pipeline.process(frame, ts)
            driver.update(result.hands, ts, result.feats)

            seen = cam_clap is not None and cam_clap.update(result.hands, ts)
            heard = mic_clap is not None and mic_clap.poll()
            if (seen or heard) and switch.clap():
                driver.armed = not driver.armed
                how = " + ".join(n for n, f in (("seen", seen), ("heard", heard)) if f)
                print(f"[mouse] clap ({how}): {'ARMED' if driver.armed else 'disarmed'}")

            rec.write(frame, ts, result, driver)      # before the overlay is drawn on it
            for hand in result.hands:
                renderer.draw_hand(frame, hand, result.feats[hand.id])
            _draw_overlay(frame, driver, settings, result, pipeline, sw, sh)
            if rec.recording:
                _draw_rec(frame, rec, ts)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                driver.armed = not driver.armed
                print(f"[mouse] {'ARMED' if driver.armed else 'disarmed'}")
            if key == ord("r"):
                if rec.recording:
                    folder = rec.stop()
                    print(f"[rec] saved {rec.frames} frames, {rec.marks} marks -> {folder}")
                    print(f"[rec] replay: .venv/bin/python -m handmouse.replay {folder}")
                else:
                    folder = rec.start(camera.resolution, 30.0, {"hand": a.hand})
                    print(f"[rec] recording -> {folder}  (SPACE = mark a moment, R = stop)")
            if key == ord(" ") and rec.recording:
                rec.mark(ts)
            if window_closed(WINDOW):      # minimized / hidden / behind other apps keeps running
                break
    finally:
        driver.close()            # never leave the button held down
        if rec.recording:
            print(f"[rec] saved -> {rec.stop()}")
        if mic_clap is not None:
            mic_clap.close()
        camera.release()
        pipeline.close()
        cv2.destroyAllWindows()
    return 0


def _spaces(a: argparse.Namespace) -> dict:
    if a.no_spaces or sys.platform != "darwin":
        return {}
    return {"spaces": SpaceSwipe(SpaceSwipeSettings(invert=a.spaces_invert)),
            "space_keys": QuartzSpaceKeys()}


def _draw_overlay(frame, driver, settings, result, pipeline, sw, sh) -> None:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = settings.region
    cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (200, 200, 200), 1)

    hand = next((hd for hd in result.hands if hd.id == driver.hand_id), None)
    if hand is not None:
        px, py = pointer_point(hand)
        color = ((255, 160, 40) if driver.scrolling else (60, 60, 255) if driver.pressed
                 else (150, 150, 150) if driver.fist else (90, 230, 90))
        cv2.circle(frame, (int(px * w), int(py * h)), 10, color, -1, cv2.LINE_AA)
        ds = driver.pinch.dists
        dist = "  ".join(f"{k[0]}{ds[k]:.2f}" for k in ("index", "middle", "ring", "pinky")) if ds else ""
        pose = ("FIST (ignored)" if driver.fist else f"pinch {driver.pinch.finger}" if driver.pinch.finger
                else "unclear: index or middle?" if driver.pinch.unclear else "open")
        pinch = f"{driver.side(hand)} hand  {pose}  [{dist}]"
    else:
        pinch = f"no {driver.hand} hand" if driver.hand != "any" else "no hand"

    cur = f"cursor {int(driver.cursor[0])},{int(driver.cursor[1])}" if driver.cursor else ""
    lines = [
        f"mouse {'ARMED' if driver.armed else 'disarmed (clap or C to arm)'}",
        f"{pinch}   {cur}",
        f"last action: {driver.last_action or '-'}",
    ]
    if driver.scroll is not None:
        state = "SCROLLING" if driver.scrolling else "gliding" if driver.scroll.gliding else "off"
        way = {1: "  [locked: up-page]", -1: "  [locked: down-page]"}.get(driver.scroll.direction, "")
        lines.append(f"scroll {state}{way}   total {int(driver.scrolled_px)} px")
    for i, text in enumerate(lines):
        org = (16, 36 + i * 32)
        cv2.putText(frame, text, org, FONT, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, FONT, 0.8,
                    (60, 60, 255) if i == 0 and driver.armed else (255, 255, 255), 2, cv2.LINE_AA)


def _draw_rec(frame, rec, ts) -> None:
    w = frame.shape[1]
    text = f"REC {rec.elapsed_s(ts):4.1f}s   marks {rec.marks}"
    cv2.circle(frame, (w - 250, 30), 8, (60, 60, 255), -1, cv2.LINE_AA)
    cv2.putText(frame, text, (w - 232, 38), FONT, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (w - 232, 38), FONT, 0.7, (60, 60, 255), 2, cv2.LINE_AA)


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(parse_args(argv)))
