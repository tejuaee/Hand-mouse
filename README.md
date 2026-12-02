# Hand-mouse

Control the mouse with your right hand. Open or relaxed hand moves the cursor, a fist does nothing. Each finger has its own job: thumb + index = left click (hold to drag), thumb + middle = right-click. Index + middle up and swipe = scroll. Four fingers swipe left/right = switch full-screen apps. Clap to turn it off or on.
Built on the shared core in [../Hand-tracker](../Hand-tracker) (`handtracker`), which does the detection, smoothing, tracking and pinch events. This project only holds the mouse logic.

## Run

```bash
npm run dev                          # first run: creates .venv, installs ../Hand-tracker (editable) + deps
npm run dev -- --armed               # control the real mouse from the start
npm run dev -- --camera 1 --smooth 0.3
npm run dev -- --hand any --scroll-speed 1.5   # either hand; faster scrolling
npm test
```

The mouse starts **disarmed**: the preview shows where the cursor would go, but the real mouse isn't touched. **Clap** (or press `C`) to arm or disarm, and `Q`/`Esc` to quit.
On macOS, the app you launch from (Terminal, VS Code) needs **Camera**, **Accessibility** and, for clap detection by sound, **Microphone** permission (System Settings → Privacy & Security).

## How it works

| | |
|---|---|
| Pointer | Index knuckle (landmark 5), not the fingertip, so pinching doesn't move the cursor |
| Area | The rectangle in the preview (`--region`, default 0.2 0.15 0.8 0.75) maps to the whole screen, so corners are reachable without leaving the frame |
| Smoothing | The core's landmark filter, plus a One Euro filter tuned for the cursor (`--smooth`), plus a 1.5 px deadzone |
| Hand | Only your right hand is followed (`--hand left` or `--hand any` to change). The tracker's Left/Right labels come out reversed with the mirrored camera, so they're swapped back (`--no-hand-fix` turns that off) |
| Scroll | Index + middle up, ring + pinky down (held 80 ms); the cursor freezes. Swipe the fingertips (fingers or whole hand) up or down: the page follows (natural: fingers up = content up; `--scroll-invert` flips it). Only vertical motion counts. The first swipe locks the direction and return movements are ignored, so repeated swipes keep scrolling with a glide between them. To reverse, hold still ~0.3 s or relax the pose, then swipe the other way. Tunables in `ScrollSettings` ([src/handmouse/scroll.py](src/handmouse/scroll.py)) |
| Fingers | Thumb + fingertip runs that finger's action ([src/handmouse/fingers.py](src/handmouse/fingers.py), `FINGER_ACTIONS`): index = left button (hold to drag), middle = right-click, ring and pinky free. Distances are smoothed, and a finger only wins when it's clearly closer than the next one (≤ 0.65× and ≥ 0.07 palm sizes apart); when it's too close to call, nothing fires (overlay: `unclear`). A pinch must win for 40 ms and is locked until it opens. Closes below 0.45, opens above 0.55 palm sizes (tuned on recordings). `R` records a clip (video + per-frame decisions, `Space` marks intended clicks) and `python -m handmouse.replay` runs it through the current code. `--debug-pinch` prints the numbers |
| Spaces | All four fingers straight + a quick horizontal swipe switches Spaces / full-screen apps (presses Ctrl+← / Ctrl+→, Mission Control's default shortcuts). Like the trackpad: swipe left = the Space to the right. The return movement is ignored; slow moves just move the cursor. `--spaces-invert`, `--no-spaces` ([src/handmouse/spaces.py](src/handmouse/spaces.py)) |
| Fist | Ignored: the cursor stays still and nothing clicks (a closing hand passes through "pinch", so fists are filtered out) |
| Clap | Toggles armed/disarmed. Seen by the camera (both hands rush together) and heard by the microphone (short, sharp sound); one clap toggles once. `--no-mic` for camera only, `--no-clap` to turn off ([src/handmouse/clap.py](src/handmouse/clap.py)) |
| Stability | The cursor freezes for 120 ms after a press, so a click lands where you aimed |
| Background | Keeps tracking while you use other apps, with the preview behind them, minimized or hidden (Cmd+H): App Nap is turned off for the process. `C`/`Q` only work when the preview is focused; Ctrl+C in the terminal also quits |
| Safety | The button is always released when the hand is lost, you disarm, or the app quits |

Tunables are in `CursorSettings` ([src/handmouse/cursor.py](src/handmouse/cursor.py)) and the core's `Config` (pinch thresholds).

## Layout

```
src/handmouse/
  cursor.py   hand point -> screen pixels (region, smoothing, deadzone)
  fingers.py  which finger touches the thumb -> its action; fist filter
  scroll.py   two-finger pose -> scroll pixels, with momentum
  spaces.py   four-finger swipe -> Ctrl+Left/Right (switch Spaces)
  clap.py     clap by camera and microphone -> arm / disarm
  driver.py   hands -> mouse move / clicks / scroll; pynput mouse; Quartz scroll; screen size
  background.py  App Nap opt-out; tell a closed preview from a minimized/hidden one
  app.py      camera + preview window + CLI
tests/        npm test
```
