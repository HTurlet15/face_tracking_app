---
title: Face Tracking App
emoji: 👀
colorFrom: green
colorTo: yellow
sdk: static
pinned: false
short_description: Reachy Mini follows your face with its head
tags:
 - reachy_mini
 - reachy_mini_python_app
---

# Face Tracking App

**Reachy Mini looks at you, and follows your face with its head.**

## What it is

[Reachy Mini](https://github.com/pollen-robotics/reachy_mini) is a small
desktop robot by Pollen Robotics. It has a camera in its head, and runs
**apps**: small programs that give it a behaviour.

This app gives it one behaviour only: when it sees a face, it turns its head
to it and follows it. When the face leaves, it looks along its path for a
moment, then turns back to the front.

## Why it exists

This face tracking was first written for
[Reachy Alive](https://github.com/HTurlet15/reachy_alive), a larger app that
makes the robot feel alive (it breathes, yawns, reacts). Here it is taken out
on its own, like a Lego brick:

- **to use it:** follow faces without the rest of Reachy Alive;
- **to learn from it:** each step is a short file you can read;
- **to improve it:** try a better idea on one part, and compare.

## Try it

[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) takes you from nothing to a
robot that follows your face, on a Wireless or a Lite, then through a
20-minute test session. Start there.

In short, you need the robot's software at version 1.16 or newer, and
internet once, to download the face model.

## What you'll see

1. You sit in front of the robot. After about half a second, it turns its head
   to you, looking a little below your eyes.
2. You move: the head follows. A small move of yours (less than 2°) doesn't
   make it twitch.
3. You stand far to the side: its body turns too, more slowly than its head.
4. Someone holds a phone with a face on it, nearer than you: it stays on you.
5. You leave: it looks along your path for half a second, then, after about
   a second, back to the front.

The app's page (`http://reachy-mini.local:8042` on a Wireless) shows, seen
from above, where the robot places your face, has a pause switch, and lets
you change every setting live. It can also show the camera live, with the
square searched and each face found drawn on it. That's off by default:
showing it makes the robot work harder and can slow the tracking down.

## How it works, step by step

The code follows the six chapters of the article *How I taught Reachy Mini
to follow my face*. For the full story (what was tried, measured, and why
each choice was made), read it on [hugoturlet.com/blog](https://hugoturlet.com/blog/).

The code has two parts:

- **[`tracking/`](face_tracking_app/tracking/): the face tracking itself,**
  one file per chapter. Each file works on its own: no thread, none of the
  app's settings, you give it plain values and it gives you a result.
- **the app around it:** the two threads that run the chapters, the
  settings, and the page.

The diagram shows how an image becomes a head move, from left to right. The
numbers are the article's chapters; in the loop, an image goes through them
in this order: 3 Search, 1 Detect, 2 Place, 4 Associate, 5 Predict and
correct, 6 Move. The dotted arrow is the way back: the head pose measured at
each instant, so that every image is placed with the pose of the moment it
was taken.

```mermaid
flowchart LR
    camera(["Robot camera"]) -->|image| search
    subgraph vision_thread ["Vision thread: vision_loop.py and tracker.py, 5 to 10 images a second"]
        search["3 · Search<br/>search.py"] --> detect["1 · Detect<br/>detect.py"]
        detect --> place["2 · Place<br/>place.py"]
        place --> associate["4 · Associate<br/>associate.py"]
        associate --> predict["5 · Predict and correct<br/>predict_correct.py"]
    end
    predict -->|writes| facts[("TrackingFacts<br/>the face followed")]
    facts -->|read| move
    subgraph control_thread ["Control loop: control_loop.py, 50 times a second"]
        move["6 · Move<br/>move.py"]
    end
    move -->|"set_target()"| motors(["Robot motors"])
    motors -.->|"head pose measured"| place
```

The files in the boxes are in `tracking/`. The app around them:

- `vision_loop.py` grabs an image, runs Search and Detect (`find_faces`),
  then hands the faces to `tracker.py`, which chains Place, Associate and
  Predict and correct, and writes what it knows in `TrackingFacts`;
- `control_loop.py` reads `TrackingFacts` 50 times a second, decides where to
  look (a new face, follow it, let go), and drives the motors with `move.py`;
- `settings.py` holds every value you may want to tune, and hands them to the
  pieces; `main.py` builds every part, starts both threads and serves the page.

### 1. Detect: find the face

`detect.py` asks YuNet, the face model in Pollen's SDK, where the faces are.
It answers with a box, the nose, and a score from 0 to 1 (how sure it is).
To be fast, it searches a **small image** (320 x 180 pixels: one pixel in 4
of the camera's 1280 x 720).

### 2. Place: from a pixel to a place in the room

`place.py` turns each face into a place in the room: a **direction** from the
nose, and a **distance** from the width of the face. The camera is in the
head, and the head moves, so each image is placed with the head pose
**measured** when it was taken (`PoseHistory` keeps the last 3 seconds),
never the pose sent: trust what is measured, not what was asked.

### 3. Search: look faster by looking at less

Once a face is followed, `search.py` only searches a **small square** around
where it was last seen, 2.5 face widths wide. The square is cut from the
*full* image, so it is sharper than the small image. If the square has no
face, the whole small image is searched (plan B).

`search_square()` decides where the square is (it only draws a rectangle),
and `crop()` copies its pixels from the full image. The top of `search.py`
explains this with numbers.

### 4. Associate: which face is mine?

`associate.py` keeps one face, with two rules:

- **Harder to get in than to stay in:** a new face needs a score of 0.6
  (`enter_score`); once followed, 0.35 is enough (`stay_score`).
- **The same face is in the same place:** once a face is followed, only a
  face within 20° of where it is expected counts (`pick_my_face`). A phone
  held nearer does not take over.

A face counts as present after 0.4 s, and as lost after 1 s unseen
(`FacePresence`).

### 5. Predict and correct: where is the face, really?

`predict_correct.py` is an **alpha-beta filter** that calms the noise. For
each image, it predicts where the face should be from its speed, compares
with where it is seen, and corrects: halfway toward what it sees (`alpha` =
0.5), and the speed a little (`beta` = 0.4). A jump bigger than 0.3 m is
ignored once. One image gives a *detection*; several give a *track*: a
position and a speed.

### 6. Move: turn the head

`move.py` has two halves. `HeadAim` decides where to look: 10° below the
face, only when the face moved more than 2°, in 0.3 s (being less late beats
guessing the future). When the face leaves the image, the head keeps going
along its path for a moment: this is **coasting** (after 0.25 s missing, for
0.5 s at most, 30° at most). Once the face is lost, it looks back over the
body.

`Motion` does the turn itself, along a smooth curve that starts and stops
gently. If the head goes more than 30° from the body, the body follows, more
slowly.

## Use one piece in your own app

Copy the file you need from `tracking/` (and `place.py` if it imports it).
For example, to smooth any position that a sensor gives you:

```python
from face_tracking_app.tracking.predict_correct import AlphaBetaFilter

face_filter = AlphaBetaFilter(alpha=0.5, beta=0.4, max_jump_m=0.3)
track = face_filter.update((1.0, 0.2, 0.0), perceived_at=0.0)
track = face_filter.update((1.0, 0.25, 0.0), perceived_at=0.2)
print(track.position_world_m, track.velocity_world_m_s)
```

What each file needs:

| File | Needs |
|---|---|
| `detect.py` | numpy, and a face finder with `detect(image)` (the SDK's `FaceDetector`) |
| `place.py` | numpy, and the SDK for where the camera sits in the head |
| `search.py` | `detect.py` and `place.py` |
| `associate.py` | `place.py` |
| `predict_correct.py` | numpy only |
| `move.py` | `place.py`, `predict_correct.py`, and the SDK for the neutral head pose |

Each piece's default values are the app's; a test checks they stay the same.

## Tune it

Every setting lives in [`settings.py`](face_tracking_app/settings.py), with a
comment saying how it was chosen (most were tuned on a real Wireless). You can
change them while the app runs, from its page: each one shows a line saying
what it does, and the page refuses values outside safe limits. They go back to
their defaults when the app restarts.

## Develop it

```bash
git clone https://github.com/HTurlet15/face_tracking_app.git
cd face_tracking_app
uv sync --python 3.12   # the app, plus the dev tools listed in pyproject.toml
uv run pytest
```

On Linux, install GStreamer first, as Pollen's setup guide says: the SDK
won't import without it. GitHub runs the same tests, plus `ruff`, on every
pull request (`.github/workflows/tests.yml`).

The tests need no robot: stand-ins replace the robot, the camera and the face
model. One test, `tests/test_sim.py`, also runs the whole app against the
simulator, with a simulated person, and checks the simulated head turns to
them. Start the simulator first (`reachy-mini-daemon --sim --headless
--no-media`); without it, that test is skipped.

### Try it without a robot

The simulator has no one in front of its camera, so `demo.py` adds a
simulated person who walks from side to side. Everything else is the real
app, page included.

1. Start the simulator, in a first terminal (on macOS, Pollen's guide uses
   `mjpython -m reachy_mini.daemon.app.main --sim --no-media` instead):

   ```bash
   uv run reachy-mini-daemon --sim --no-media
   ```

2. Once it says the daemon started, start the demo in a second terminal:

   ```bash
   uv run python -m face_tracking_app.demo
   ```

3. Open `http://localhost:8042`: the page shows the person followed, and the
   simulator's 3D window shows the head following them.

## Good to know

- **The robot also has its own face tracking**, run by its daemon
  (`start_head_tracking()` in the SDK). This app is another tracker, in plain
  Python you can read and change.
- **Up and down is the weak axis.** The body only turns left and right.
- **One person at a time, by position only.** It can't tell who is who.
- **Standing up fast, close to the robot,** it may lose you, then find you a
  moment later.

## Credits

Ported from Reachy Alive v1.4.0, by Hugo Turlet. Apache-2.0 license.
