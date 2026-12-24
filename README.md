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

The app's page (`http://reachy-mini.local:8042` on a Wireless) shows what the
tracker sees, has a pause switch, and lets you change every setting live.

## How it works, step by step

The code follows the six chapters of the article *How I taught Reachy Mini
to follow my face*. For the full story (what was tried, measured, and why
each choice was made), read it on [hugoturlet.com/blog](https://hugoturlet.com/blog/).

The diagram shows how an image becomes a head move, file by file, from left
to right. The numbers are the article's chapters. In the loop, an image goes
through them in this order: 3 Search, 1 Detect, 2 Place, 4 Associate,
5 Predict and correct, 6 Move. Dotted arrows are the way back: the head pose
measured at each instant, so that every image is placed with the pose of the
moment it was taken.

```mermaid
flowchart LR
    camera(["Robot camera"]) -->|image| vision_loop
    subgraph vision_thread ["Vision thread: 5 to 10 images a second"]
        vision_loop["vision_loop.py"] --> vision["tracking/search.py<br/>tracking/detect.py<br/>3 · Search<br/>1 · Detect"]
        vision --> tracker["tracker.py<br/>2 · Place<br/>4 · Associate<br/>5 · Predict and correct"]
    end
    tracker -->|writes| facts[("TrackingFacts<br/>the face followed")]
    facts -->|read| control_loop
    subgraph control_thread ["Control loop: 50 times a second"]
        control_loop["control_loop.py"] --> aim["aim.py<br/>6 · Move: where to look,<br/>coasting"]
        aim --> motion["motion.py<br/>6 · Move: smooth turn"]
    end
    motion -->|"set_target()"| motors(["Robot motors"])
    control_loop -.->|"head pose measured"| poses[("tracking/place.py")]
    poses -.->|"pose at the image's instant"| vision_loop
```

Three files are left out of the diagram to keep it readable: `main.py`
builds every part, starts both threads and serves the app's page;
`settings.py` is read by every step; and `frames.py` holds the rotations that
turn the head toward a direction.

### 1. Detect: find the face

`tracking/detect.py` asks YuNet, the face model in Pollen's SDK, where the faces are.
It answers with a box, the eyes, the nose, and a score from 0 to 1 (how sure
it is). To be fast, it searches a **small image** (320 x 180 pixels: one
pixel in 4 of the camera's 1280 x 720), 5 times a second.

### 2. Place: from a pixel to a place in the room

`tracking/place.py` turns each face into a place in the room: a **direction** from
the nose, and a **distance** from the width of the face. The camera is in
the head, and the head moves, so each image is placed with the head pose
**measured** when it was taken (`tracking/place.py` keeps the last 3 seconds), never
the pose sent: trust what is measured, not what was asked.

### 3. Search: look faster by looking at less

Once a face is followed, `tracking/search.py` only searches a **small square** around
where it was last seen, 2.5 face widths wide, about 9 times a second. The
square is cut from the *full* image, so it is sharper than the small image.
If the square has no face, the whole small image is searched (plan B).

In the code, `search_square()` decides where the square is (it only draws a
rectangle), and `crop()` copies its pixels from the full image. The top of
`tracking/search.py` explains this with numbers.

### 4. Associate: which face is mine?

`tracking/associate.py` keeps one face, with two rules:

- **Harder to get in than to stay in:** a new face needs a score of 0.6
  (`enter_score`); once followed, 0.35 is enough (`stay_score`).
- **The same face is in the same place:** once a face is followed, only a
  face within 20° of where it is expected counts (`same_face_within_deg`).
  A phone held nearer does not take over.

A face counts as present after 0.4 s, and as lost after 1 s unseen.

### 5. Predict and correct: where is the face, really?

An **alpha-beta filter** calms the noise. For each image, it predicts where
the face should be from its speed, compares with where it is seen, and
corrects: halfway toward what it sees (`alpha` = 0.5), and the speed a little
(`beta` = 0.4). A jump bigger than 0.3 m is ignored once. One image gives a
*detection*; several give a *track*: a position and a speed. It is all in
`tracking/predict_correct.py`.

### 6. Move: turn the head

`aim.py` looks 10° below the face, and moves only when the face moved more
than 2°. Each move takes 0.3 s: being less late beats guessing the future.
When the face leaves the image, the head keeps going along its path for a
moment: this is **coasting** (after 0.25 s missing, for 0.5 s at most, 30° at
most). Once the face is lost, it looks back over the body.

`motion.py` turns the head along a smooth curve, starting and stopping
gently. If the head goes more than 30° from the body, the body follows, more
slowly.

### Who runs all this

Two threads share the work, and never wait on each other:

- **the vision thread** (`vision_loop.py`) runs chapters 1 to 5, 5 to 10 times
  a second;
- **the control loop** (`control_loop.py`) runs chapter 6, 50 times a second.
  It is the only part that sends orders to the robot.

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
