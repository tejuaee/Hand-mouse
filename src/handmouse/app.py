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

from .cursor import CursorMapper, CursorSettings, pointer_point
from .driver import MouseDriver, PynputMouse, screen_size

WINDOW = "Hand Mouse"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Move the mouse with your hand; pinch to click and drag.")
    p.add_argument("--camera", type=int, default=None, help="camera index (default: first with a picture)")
    p.add_argument("--armed", action="store_true", help="control the real mouse from the start")
    p.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="part of the camera image (0..1) that maps to the whole screen")
    p.add_argument("--smooth", type=float, default=None,
                   help="cursor steadiness when still (min_cutoff, default 0.5; lower = steadier)")
    return p.parse_args(argv)


def run(a: argparse.Namespace) -> int:
    cfg = Config(max_hands=1)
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
    driver = MouseDriver(CursorMapper((sw, sh), settings), PynputMouse(), armed=a.armed)
    renderer = Renderer(cfg)
    renderer.flags.show_features = False
    print(f"[mouse] screen {sw}x{sh}. Mouse is {'ARMED' if driver.armed else 'disarmed'}: "
          "press C to toggle, Q to quit.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *camera.resolution)
    try:
        while True:
            item = camera.read()
            if item is None:
                break
            frame, ts = item
            result = pipeline.process(frame, ts)
            driver.update(result.hands, result.events, ts)

            for hand in result.hands:
                renderer.draw_hand(frame, hand, result.feats[hand.id])
            _draw_overlay(frame, driver, settings, result, pipeline, sw, sh)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                driver.armed = not driver.armed
                print(f"[mouse] {'ARMED' if driver.armed else 'disarmed'}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        driver.close()            # never leave the button held down
        camera.release()
        pipeline.close()
        cv2.destroyAllWindows()
    return 0


def _draw_overlay(frame, driver, settings, result, pipeline, sw, sh) -> None:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = settings.region
    cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (200, 200, 200), 1)

    hand = next((hd for hd in result.hands if hd.id == driver.hand_id), None)
    if hand is not None:
        px, py = pointer_point(hand)
        color = (60, 60, 255) if driver.pressed else (90, 230, 90)
        cv2.circle(frame, (int(px * w), int(py * h)), 10, color, -1, cv2.LINE_AA)
        ps = pipeline.engine.pinch(hand.id)
        pinch = f"pinch {ps.distance:.2f} {'DOWN' if ps.down else 'up'}" if ps else ""
    else:
        pinch = "no hand"

    cur = f"cursor {int(driver.cursor[0])},{int(driver.cursor[1])}" if driver.cursor else ""
    lines = [
        f"mouse {'ARMED' if driver.armed else 'disarmed (C to arm)'}",
        f"{pinch}   {cur}   screen {sw}x{sh}",
    ]
    for i, text in enumerate(lines):
        org = (16, 36 + i * 32)
        cv2.putText(frame, text, org, FONT, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, FONT, 0.8,
                    (60, 60, 255) if i == 0 and driver.armed else (255, 255, 255), 2, cv2.LINE_AA)


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(parse_args(argv)))
