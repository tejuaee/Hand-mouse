"""Record what the camera saw plus what the mouse logic decided, for tuning (key R).

Each recording is a folder under recordings/:

    video.mp4     the camera frames exactly as the tracker got them (mirrored, no overlay)
    frames.jsonl  one line per frame: timestamp, hand landmarks, and the driver's state
                  (pinch distances, which finger won, unclear, fist, pressed, scrolling, ...)
    marks.jsonl   one line per SPACE press: "I meant to do something here"

Replay a recording through the current code with `python -m handmouse.replay <folder>`.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "recordings"


class _VideoWriter:
    """cv2.VideoWriter on a background thread, so encoding never stalls tracking."""

    def __init__(self, path: Path, size: tuple, fps: float) -> None:
        self._w = None
        for codec in ("avc1", "mp4v"):
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
            if w.isOpened():
                self._w = w
                break
        if self._w is None:
            raise RuntimeError(f"could not open a video writer for {path}")
        self._q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=240)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def write(self, frame: np.ndarray) -> None:
        self._q.put(frame.copy())

    def close(self) -> None:
        self._q.put(None)
        self._t.join()
        self._w.release()

    def _run(self) -> None:
        while True:
            f = self._q.get()
            if f is None:
                return
            self._w.write(f)


class ClipRecorder:
    def __init__(self, out_dir: Path = DEFAULT_DIR) -> None:
        self.out_dir = Path(out_dir)
        self.folder: Optional[Path] = None
        self.frames = 0
        self.marks = 0
        self._video: Optional[_VideoWriter] = None
        self._log = None
        self._marks = None
        self._t0: Optional[int] = None

    @property
    def recording(self) -> bool:
        return self.folder is not None

    def start(self, size: tuple, fps: float, meta: Optional[Dict[str, Any]] = None) -> Path:
        folder = self.out_dir / time.strftime("%Y-%m-%d_%H-%M-%S")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps(
            {"size": list(size), "fps": fps, "mirrored": True, **(meta or {})}, indent=2))
        self._video = _VideoWriter(folder / "video.mp4", tuple(size), fps)
        self._log = (folder / "frames.jsonl").open("w")
        self._marks = (folder / "marks.jsonl").open("w")
        self.folder, self.frames, self.marks, self._t0 = folder, 0, 0, None
        return folder

    def write(self, frame: np.ndarray, ts: int, result, driver) -> None:
        if not self.recording:
            return
        if self._t0 is None:
            self._t0 = ts
        self._video.write(frame)
        self._log.write(json.dumps(_frame_record(self.frames, ts, result, driver)) + "\n")
        self.frames += 1

    def mark(self, ts: int, note: str = "") -> None:
        if not self.recording:
            return
        self._marks.write(json.dumps({"frame": self.frames, "t_ms": ts, "note": note}) + "\n")
        self._marks.flush()
        self.marks += 1

    def stop(self) -> Optional[Path]:
        if not self.recording:
            return None
        folder = self.folder
        self._video.close()
        self._log.close()
        self._marks.close()
        self.folder = self._video = self._log = self._marks = None
        return folder

    def elapsed_s(self, ts: int) -> float:
        return 0.0 if self._t0 is None else (ts - self._t0) / 1000.0


def _frame_record(i: int, ts: int, result, driver) -> Dict[str, Any]:
    hands: List[Dict[str, Any]] = []
    for h in result.hands:
        f = result.feats.get(h.id)
        hands.append({
            "id": h.id,
            "label": h.handedness,
            "side": driver.side(h),
            "score": round(float(h.score), 3),
            "image": np.round(h.image_pts, 4).tolist(),
            "world": np.round(h.world_pts, 5).tolist(),
            "fingers": dict(f.finger_states) if f is not None else None,
            "pinch_raw": {k: round(float(v), 4) for k, v in f.pinch.items()} if f is not None else None,
        })
    p = driver.pinch
    return {
        "frame": i,
        "t_ms": ts,
        "hands": hands,
        "driver": {
            "hand_id": driver.hand_id,
            "pinch": p.finger,
            "unclear": p.unclear,
            "dists": {k: round(float(v), 4) for k, v in p.dists.items()},
            "fist": driver.fist,
            "pressed": driver.pressed,
            "scrolling": driver.scrolling,
            "last_action": driver.last_action,
            "cursor": [round(c, 1) for c in driver.cursor] if driver.cursor else None,
        },
    }
