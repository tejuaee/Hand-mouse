"""Run a recording (key R in the app) back through the current mouse logic.

    .venv/bin/python -m handmouse.replay recordings/2026-12-01_20-30-00
    .venv/bin/python -m handmouse.replay recordings/latest --verbose

Prints every click, release, right-click, scroll start/stop and Space switch with its
time, next to your SPACE marks, then a summary. Nothing touches the real mouse.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

from handtracker.config import Config
from handtracker.pipeline import Pipeline

from .cursor import CursorMapper, CursorSettings
from .driver import MouseDriver
from .recorder import DEFAULT_DIR
from .scroll import ScrollGesture, ScrollSettings
from .spaces import SpaceSwipe, SpaceSwipeSettings

SCREEN = (1512, 982)


class _Events:
    def __init__(self) -> None:
        self.t = 0
        self.log: List[Tuple[int, str]] = []

    def add(self, what: str) -> None:
        self.log.append((self.t, what))


class FakeMouse:
    def __init__(self, ev: _Events) -> None:
        self.ev = ev

    def move(self, x: float, y: float) -> None:
        pass

    def press(self) -> None:
        self.ev.add("LEFT down")

    def release(self) -> None:
        self.ev.add("LEFT up")

    def right_click(self) -> None:
        self.ev.add("RIGHT click")


class FakeScroller:
    def __init__(self) -> None:
        self.px = 0.0

    def scroll(self, content_px: float) -> None:
        self.px += content_px


class FakeSpaces:
    def __init__(self, ev: _Events) -> None:
        self.ev = ev

    def switch(self, direction: int) -> None:
        self.ev.add(f"SPACE {'right' if direction > 0 else 'left'}")


def resolve(folder: Path) -> Path:
    if folder.name == "latest" and not folder.exists():
        runs = sorted(p for p in DEFAULT_DIR.iterdir() if (p / "video.mp4").exists())
        if not runs:
            raise SystemExit(f"no recordings in {DEFAULT_DIR}")
        return runs[-1]
    return folder


def replay(folder: Path, verbose: bool = False, hand: str = "right") -> dict:
    folder = resolve(folder)
    stamps = [json.loads(l)["t_ms"] for l in (folder / "frames.jsonl").open()]
    marks_path = folder / "marks.jsonl"
    marks = [json.loads(l) for l in marks_path.open()] if marks_path.exists() else []

    ev = _Events()
    scroller = FakeScroller()
    cfg = Config(max_hands=2)
    pipeline = Pipeline(cfg, mirrored=True)
    driver = MouseDriver(CursorMapper(SCREEN, CursorSettings()), FakeMouse(ev), armed=True,
                         log=lambda s: ev.add(s) if verbose else None,
                         scroll=ScrollGesture(SCREEN[1], ScrollSettings()), scroller=scroller,
                         hand=hand, spaces=SpaceSwipe(SpaceSwipeSettings()),
                         space_keys=FakeSpaces(ev), debug_pinch=verbose)
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    was_scrolling, unclear_frames, n = False, 0, 0
    try:
        for ts in stamps:
            ok, frame = cap.read()
            if not ok:
                break
            ev.t = ts
            result = pipeline.process(frame, ts)
            driver.update(result.hands, ts, result.feats)
            if driver.scrolling != was_scrolling:
                ev.add("scroll start" if driver.scrolling else f"scroll stop ({scroller.px:+.0f} px total)")
                was_scrolling = driver.scrolling
            unclear_frames += driver.pinch.unclear
            n += 1
    finally:
        driver.close()
        pipeline.close()
        cap.release()

    t0 = stamps[0] if stamps else 0
    timeline = sorted([(t, e) for t, e in ev.log] + [(m["t_ms"], f"--- MARK {m.get('note', '')}".rstrip())
                                                      for m in marks])
    for t, e in timeline:
        print(f"{(t - t0) / 1000:7.2f}s  {e}")
    summary = {
        "frames": n,
        "fps": round(n / max((stamps[-1] - t0) / 1000, 1e-6), 1) if n > 1 else 0,
        "left_clicks": sum(e == "LEFT down" for _, e in ev.log),
        "right_clicks": sum(e == "RIGHT click" for _, e in ev.log),
        "scrolls": sum(e == "scroll start" for _, e in ev.log),
        "scrolled_px": round(scroller.px),
        "unclear_frames": unclear_frames,
        "marks": len(marks),
    }
    print(json.dumps(summary))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Replay a Hand-mouse recording through the current code.")
    p.add_argument("folder", type=Path, nargs="?", default=Path("latest"))
    p.add_argument("--verbose", "-v", action="store_true", help="also print pinch debug lines")
    p.add_argument("--hand", default="right")
    a = p.parse_args(argv)
    replay(a.folder, a.verbose, a.hand)


if __name__ == "__main__":
    sys.exit(main())
