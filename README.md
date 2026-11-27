# Hand-mouse

Move the mouse cursor with your hand: pinch thumb and index to click, pinch and move to drag.
Built on the shared core in [../Hand-tracker](../Hand-tracker) (`handtracker`), which does the detection, smoothing, tracking and pinch events. This project only holds the mouse logic.

## Run

```bash
npm run dev                          # first run: creates .venv, installs ../Hand-tracker (editable) + deps
npm run dev -- --armed               # control the real mouse from the start
npm run dev -- --camera 1 --smooth 0.3
npm test
```

The mouse starts **disarmed**: the preview shows where the cursor would go, but the real mouse isn't touched. Press `C` to arm or disarm, and `Q`/`Esc` to quit.
On macOS, the app you launch from (Terminal, VS Code) needs **Camera** and **Accessibility** permission (System Settings → Privacy & Security).

## How it works

| | |
|---|---|
| Pointer | Index knuckle (landmark 5), not the fingertip, so pinching doesn't move the cursor |
| Area | The rectangle in the preview (`--region`, default 0.2 0.15 0.8 0.75) maps to the whole screen, so corners are reachable without leaving the frame |
| Smoothing | The core's landmark filter, plus a One Euro filter tuned for the cursor (`--smooth`), plus a 1.5 px deadzone |
| Click | `pinch_down` → button down, `pinch_up` → button up. Hysteresis comes from the core: press below 0.30, release above 0.40 palm sizes, held open 60 ms |
| Stability | The cursor freezes for 120 ms after a press, so a click lands where you aimed |
| Safety | The button is always released when the hand is lost, you disarm, or the app quits |

Tunables are in `CursorSettings` ([src/handmouse/cursor.py](src/handmouse/cursor.py)) and the core's `Config` (pinch thresholds).

## Layout

```
src/handmouse/
  cursor.py   hand point -> screen pixels (region, smoothing, deadzone)
  driver.py   hands + pinch events -> mouse move / press / release; pynput mouse; screen size
  app.py      camera + preview window + CLI
tests/        npm test
```
