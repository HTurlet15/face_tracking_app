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

The diagram shows each file and how information flows between them. Solid
arrows carry data; dotted arrows mean "builds and starts". The numbers match
the steps below.

```mermaid
flowchart TB
    camera(["Robot camera"])
    page(["App page, in your browser"])
    main["main.py<br/>the app: builds and starts everything"]

    subgraph vision_thread ["Vision thread, a few times a second"]
        vision_loop["vision_loop.py"]
        vision["vision.py<br/>1. find the faces"]
        tracker["tracker.py<br/>2. place them in the room<br/>3. follow one face"]
        vision_loop --> vision --> tracker
    end

    facts[("TrackingFacts<br/>the face followed, if any")]
    poses[("poses.py<br/>where the head was")]

    subgraph control_thread ["Control loop, 50 times a second"]
        control_loop["control_loop.py"]
        aim["aim.py<br/>4. decide where to look"]
        motion["motion.py<br/>5. turn smoothly there"]
        control_loop --> aim --> motion
    end

    motors(["Robot motors"])

    page <-- "status, pause, settings" --> main
    main -.-> vision_loop
    main -.-> control_loop
    camera -- image --> vision_loop
    tracker -- writes --> facts
    facts -- read --> control_loop
    control_loop -- writes --> poses
    poses -- read --> vision_loop
    control_loop -- "set_target()" --> motors
```

Two shared files are left out of the diagram to keep it readable:
`settings.py` is read by every step, and `frames.py` holds the math to go
from image pixels to the room and back.

### 1. Find the faces in one image

`vision.py` asks the SDK's face model (YuNet) where the faces are. To be fast,
it never searches the camera's full image (1280 x 720 pixels):

- **No face yet:** it searches a **small image**, the full image with one
  pixel in 4 kept each way (320 x 180), 5 times a second.
- **Following a face:** it only searches a **square around the face**, about
  9 times a second on a Wireless. The square is cut from the *full* image, so
  it is sharper than the small image: a face 2 m away is only about 20 pixels
  wide in the small image, but 80 in the square.

These are the first three steps of the textbook tracking loop: **predict**
where the face is, **search** a region around it, **detect** the faces there.

In the code, `ImageBox.centered_square()` decides where the square is (it only
draws a rectangle), and `ImageBox.crop_from()` copies its pixels from the full
image. The top of `vision.py` explains this with numbers.

### 2. Place each face in the room

The camera moves with the head, so a face's place in the image changes each
time the head turns. `tracker.py` places each face in the room instead, using
the head's position measured when the image was taken. Seen that way, a still
face stays still while the head turns.

### 3. Follow one face from image to image

`tracker.py` runs the last two steps of the textbook tracking loop:

- **Associate:** in the next image, the face nearest to where it should be
  now (within 20°) is the same face.
- **Correct:** an alpha-beta filter smooths its position and estimates its
  speed. One image gives a *detection*; several give a *track*.

A face must be seen for 0.4 s to count, and missing
for 1 s to be lost: a face seen in a single image, or missed in a few, changes
nothing.

### 4. Decide where to look

`aim.py` aims 10° below the face, and re-aims only when the face moved more
than 2°. When the face leaves the image, it keeps aiming along the face's
path, at the speed the tracker estimated, for half a second at most: this is
**coasting**. Once the face is lost, it looks back over the body.

### 5. Turn the head there

`motion.py` turns the head along a smooth curve, starting and stopping
gently. If the head goes more than 30° from the body, the body follows, more
slowly.

### Who runs all this

Two threads share the work, and never wait on each other:

- **the vision thread** (`vision_loop.py`) runs steps 1 to 3 a few times a second;
- **the control loop** (`control_loop.py`) runs steps 4 and 5, 50 times a
  second. It is the only part that sends orders to the robot.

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
