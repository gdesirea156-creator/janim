---
name: janim
description: Copy the animation in a reference video onto an R6 rig in Blender, start to finish. Use when the user gives a video of the colour-faced R6 dummy and wants it copied, matched, remade or animated, or says janim. Give it the video and it writes the pose sheet, animates, renders and compares by itself.
argument-hint: <video file>
---

# janim: give it a video, get the animation

**When this skill is used with a video, do the whole job without stopping to ask questions.** Only ask if there is no
video, or a step fails and the fix is the user's to make (Blender or Python missing).

`<scripts>` is the `scripts` folder next to this file. Work in a job folder inside the current working folder,
never inside the skill.

## Steps, in order
1. `python <scripts>/janim.py setup` installs missing Python packages and finds Blender. If Blender is missing,
   tell the user to install it from blender.org and stop.
2. `python <scripts>/janim.py sheets "<video>" "<job>"`, then read every sheet in `<job>/watch/`. If the video does
   not show the colour-faced R6 dummy (front red, back and top blue, left yellow, right green, bottom orange, grey
   head, plain grey backdrop, still camera), say so and stop: the fit cannot work on anything else.
3. Write `<job>/pose_sheet.md`: FPS, total frames, camera angle, rig R6, and every key pose with its frame number.
4. `python <scripts>/janim.py make "<video>" "<job>" --quality full` in the background. It is long (many minutes,
   more for long videos). Use `--quality fast` instead if the user wants it quickly. Tell the user it has started.
   Progress is in `<job>/status.json`, details in `<job>/janim.log`.
5. Look at `<job>/compare/sheet_*.jpg` and `worst.jpg` yourself, and read `<job>/report.md`.
6. Send the user `<job>/compare/side_by_side.mp4`, `<job>/janim.blend` and the report. Say plainly what is off, by
   frame, and which poses are guesses (limbs the camera never sees). Do not call it 1:1 while frames are still wrong.

## Options
- `--cuts 177,300`: first frame of each shot, if the cuts were not found from the white flashes.
- `--letters`: face letters on the rig. By default the remake has no words, and captions are never copied.
- `--camera-pos X Y Z --focal F --cx X --cy Y`: the default camera was solved for one viewer. If the floor and
  character size do not line up with the video, solve these from the floor grid and rerun.
- `--blender PATH`: if Blender is somewhere unusual.

## If a stretch is wrong
Correct `yaw` (degrees per frame, 0 = facing camera, -90 = facing screen left) or `cuts` in `<job>/job.json`, run
`python <scripts>/run.py "<job>"`, then `janim.py blender "<job>"` and `janim.py compare "<job>"`.
A fast swing also counts as shake, so do not smooth a march or spin until it reads still.

## The user's open Blender
janim runs headless and never touches an open file. To load the result into an open Blender through a Blender MCP,
exec `blender_build.py`, `blender_apply.py`, `blender_look.py` with `{"BASE": job}`. Never save the user's file.

No Roblox export: the result is a Blender animation.
