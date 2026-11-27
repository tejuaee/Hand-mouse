"""Keep working while the preview window is behind other apps, minimized or hidden.

Two things get in the way on macOS:
- App Nap throttles timers and CPU for apps the user isn't looking at, which would
  drop the camera loop to a crawl. An NSProcessInfo "activity" opts out of it.
- OpenCV reports the preview as not visible (0) when it's minimized or the app is
  hidden (Cmd+H), so "visible < 1" can't be used to mean "the user closed it".
"""

from __future__ import annotations

import sys

import cv2

# NSActivityUserInitiated | NSActivityLatencyCritical
_ACTIVITY_OPTIONS = 0x00FFFFFF | 0xFF00000000

_activity = None   # must stay referenced, or the activity ends


def keep_running_in_background() -> bool:
    """Opt out of App Nap for the life of the process. Returns True if it took effect."""
    global _activity
    if sys.platform != "darwin" or _activity is not None:
        return _activity is not None
    try:
        from Foundation import NSProcessInfo

        _activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            _ACTIVITY_OPTIONS, "Hand Mouse tracks the camera and drives the mouse")
    except Exception:
        return False
    return _activity is not None


def window_closed(name: str) -> bool:
    """True only if the preview window is really gone, not just minimized or hidden."""
    try:
        visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return True
    if visible >= 1:
        return False
    if sys.platform == "darwin":
        try:
            from AppKit import NSApplication

            app = NSApplication.sharedApplication()
            return not any(w.title() == name for w in app.windows())
        except Exception:
            return False          # can't tell: keep running (Q / Esc / Ctrl+C still quit)
    return True               # other platforms: unchanged (closing reads as < 1)
