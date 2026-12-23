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

### 1. Find the faces in one image

`vision.py` takes the camera image and asks the SDK's face model (YuNet)
where the faces are. Without a face, it searches the whole image, 5 times a
second. Once it follows one, it only searches a small, sharper crop around
it: faster, about 9 times a second on a Wireless.

### 2. Place each face in the room

The camera moves with the head, so a face's place in the image changes each
time the head turns. `tracker.py` places each face in the room instead, using
the head's position measured when the image was taken. Seen that way, a still
face stays still while the head turns.

### 3. Follow one face from image to image

`tracker.py` keeps one face: in the next image, the face nearest to where it
should be (within 20°) is the same face. A small filter smooths its position
and estimates its speed. A face must be seen for 0.4 s to count, and missing
for 1 s to be lost: a face seen in a single image, or missed in a few, changes
nothing.

### 4. Decide where to look

`aim.py` aims 10° below the face, and re-aims only when the face moved more
than 2°. When the face leaves the image, it aims along the face's path, for
half a second at most. Once the face is lost, it looks back over the body.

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
comment saying what it does and how it was chosen (most were tuned on a real
Wireless). You can change them while the app runs, from its page, within safe
limits. They go back to their defaults when the app restarts.

## Develop it

```bash
git clone https://github.com/HTurlet15/face_tracking_app.git
cd face_tracking_app
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e . pytest httpx ruff "reachy-mini[mujoco]"
pytest
```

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
