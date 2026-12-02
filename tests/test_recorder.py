import json
from types import SimpleNamespace

import numpy as np

from handmouse.recorder import ClipRecorder


def _driver():
    pinch = SimpleNamespace(finger=None, unclear=False, dists={"index": 0.5})
    return SimpleNamespace(pinch=pinch, hand_id=None, fist=False, pressed=False, scrolling=False,
                           last_action=None, cursor=None, side=lambda h: "right")


def test_records_video_frames_and_marks(tmp_path):
    rec = ClipRecorder(tmp_path)
    folder = rec.start((64, 48), 30.0)
    result = SimpleNamespace(hands=[], feats={})
    for i in range(5):
        rec.write(np.zeros((48, 64, 3), np.uint8), 1000 + i * 33, result, _driver())
        if i == 2:
            rec.mark(1000 + i * 33)
    assert rec.stop() == folder and not rec.recording
    lines = [json.loads(l) for l in (folder / "frames.jsonl").open()]
    assert [l["t_ms"] for l in lines] == [1000 + i * 33 for i in range(5)]
    assert json.loads((folder / "marks.jsonl").read_text())["frame"] == 3
    assert (folder / "video.mp4").stat().st_size > 0
