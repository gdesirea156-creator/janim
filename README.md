# janim

Give Claude a video of the colour-faced R6 dummy and it copies the animation: pose sheet, frame-by-frame fit, shake
removal, Blender render, and a list of what is still off.

**[Download janim (zip)](https://github.com/gdesirea156-creator/janim/archive/refs/heads/main.zip)**

## Install (Windows)
1. Install **Blender** (blender.org) and **Python 3.11** (python.org, tick "Add python.exe to PATH").
2. Unzip this download.
3. Double-click **INSTALL.bat**.
4. Restart Claude.

Mac or Linux: `sh install.sh` (not tested).

## Use
Attach your video in Claude and type `/janim`. That is all.
You get a side-by-side video, `janim.blend` with the animation, and a report.

## What works
- The video must show the colour-faced R6 dummy (red front, blue back and top, yellow left, green right, orange
  bottom, grey head) on the plain grey backdrop, with a still camera, vertical.
- A normal avatar or a real person will not work.
- The camera settings are tuned to one viewer. Videos framed differently may need them changed (Claude can do that).
- It is close, not perfect: hidden limbs are guessed.
- No Roblox export.

## Plugin route (optional, instead of INSTALL.bat)
    claude plugin marketplace add "<unzipped folder>"
    claude plugin install janim@janim-local
