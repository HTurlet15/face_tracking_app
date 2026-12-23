# Getting started: try the Face Tracking App on your Reachy Mini

This guide takes you from nothing to a Reachy Mini that follows your face,
then through a short test session. You don't need to know Python for path A.
Every command is copied from Pollen's official documentation or was run on the
simulator; the few points still to confirm on a real robot are marked
**(to confirm)**.

- [1. What you need](#1-what-you-need)
- [2. Update the robot](#2-update-the-robot)
- [3. Install the app](#3-install-the-app): A from Reachy Mini Control, B on a Wireless from the code, C on a Lite from the code
- [4. Start it and open its page](#4-start-it-and-open-its-page)
- [5. What you should see](#5-what-you-should-see)
- [6. Test it, step by step](#6-test-it-step-by-step)
- [7. If something goes wrong](#7-if-something-goes-wrong)
- [8. Stop and uninstall](#8-stop-and-uninstall)

## 1. What you need

| | |
|---|---|
| **Robot** | A Reachy Mini **Wireless** (Wi-Fi, computer inside) or **Lite** (USB to your computer) |
| **Computer** | Linux, macOS or Windows |
| **Reachy Mini Control** | Pollen's desktop app, from [pollen-robotics.com/reachy-mini/download](https://pollen-robotics.com/reachy-mini/download/) |
| **Network** | Wireless: the robot and your computer on the same Wi-Fi |
| **Internet** | Once, at the first start: the app downloads its face model from Hugging Face |
| **Space** | Sit or stand 0.5 to 2 m in front of the robot, in a room with normal light |

For paths B and C (installing from the code), you also need `git`.
For path C (Lite), you also need Python 3.10 to 3.12.

## 2. Update the robot

The app needs the robot's software at **version 1.16 or newer** (the version
whose face detector gives a score for each face).

1. Open **Reachy Mini Control** and connect to your robot.
2. Click the **⚙️** settings tab, then **System Updates**.
3. If an update is offered, install it.

To check the version from a terminal on a Wireless (your computer, same Wi-Fi):

```bash
curl http://reachy-mini.local:8000/api/daemon/status
```

Look for `"version"` in the answer: it should read `1.16.0` or higher. On a
Lite, use `http://localhost:8000/api/daemon/status` instead.

## 3. Install the app

Pick **one** path.

### Path A: from Reachy Mini Control (once the app is published)

> **Not available yet.** The app isn't published in the Reachy Mini app store
> yet. Use path B or C until then.

1. In **Reachy Mini Control**, open the **Applications** tab.
2. Click **Discover Apps**, and search for **Face Tracking App**.
3. Click **Install**.

### Path B: on a Wireless, from the code

You copy the app onto the robot, then install it in the robot's apps
environment.

**On your computer**, in a terminal:

```bash
git clone https://github.com/HTurlet15/face_tracking_app.git
scp -r face_tracking_app pollen@reachy-mini.local:/home/pollen/
```

When asked, the robot's password is `root`.

**On the robot**, through SSH:

```bash
ssh pollen@reachy-mini.local
cd /home/pollen/face_tracking_app
/venvs/apps_venv/bin/pip install --no-deps -e .
```

`--no-deps` keeps the robot's own SDK as it is: the app needs nothing the robot
doesn't already have, and an SDK newer than the robot's software breaks it
without a clear error.

The app now counts as installed: it should show in Reachy Mini Control's
**Applications** tab **(to confirm)**, and the robot's daemon lists it:

```bash
curl http://reachy-mini.local:8000/api/apps/list-available/installed
```

### Path C: on a Lite, from the code

The Lite's software runs on your computer, so the app is installed there.

1. **Install the SDK** on your computer, following Pollen's
   [installation guide](https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/installation.md).
   In short:

   ```bash
   uv venv reachy_mini_env --python 3.12
   source reachy_mini_env/bin/activate   # Windows: reachy_mini_env\Scripts\activate
   uv pip install "reachy-mini"
   ```

   **On Linux only**, install GStreamer first, as Pollen's
   [GStreamer guide](https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/SDK/gstreamer-installation.md)
   says (an `apt-get install` line with `libgirepository1.0-dev`,
   `libcairo2-dev` and the GStreamer packages). Without it, the install
   fails while building `pygobject`.

2. **Get the app and install it**, in the same terminal:

   ```bash
   git clone https://github.com/HTurlet15/face_tracking_app.git
   uv pip install -e face_tracking_app
   ```

3. **Start the robot's software**: keep **Reachy Mini Control** open and
   connected to the Lite, or run `reachy-mini-daemon` in another terminal of
   the same environment, and leave it open.

## 4. Start it and open its page

Only one app runs at a time: stop any other app first (in Reachy Mini Control,
**Stop** ⏹️).

**Start it**, one of three ways:

- **Reachy Mini Control:** in **Applications**, click **Start ▶️** next to Face
  Tracking App.
- **A terminal** (Wireless: your computer; Lite: replace the address with `localhost:8000`):

  ```bash
  curl -X POST http://reachy-mini.local:8000/api/apps/start-app/face_tracking_app
  ```

- **By hand, to see its log lines** (Wireless, on the robot through SSH):

  ```bash
  cd /home/pollen/face_tracking_app
  /venvs/apps_venv/bin/python -m face_tracking_app.main
  ```

  On a Lite: `python -m face_tracking_app.main` in the app's folder. `Ctrl+C`
  stops it and puts the robot to sleep.

**Open its page:** Reachy Mini Control opens it by itself. Otherwise, in a browser:

- Wireless: `http://reachy-mini.local:8042`
- Lite: `http://localhost:8042`

The page shows what the tracker sees, a **Pause tracking** switch, and every
tuning value. A value you change applies at once, until the app restarts.

## 5. What you should see

1. The robot wakes up and looks straight ahead. The page says **Looking for a face**.
2. The first time only, the app downloads its face model; this takes a few
   seconds with internet.
3. Sit in front of the robot. After about half a second, it turns its head to
   you, looking a little below your eyes. The page says **Following a face**
   and shows how far you are.
4. Move: the head follows. Leave: after about a second it looks back to the
   front.

## 6. Test it, step by step

About 20 minutes. Note what you see; if a value needs changing, change it on
the page, then report it with the value that worked.

| # | Do this | It should |
|---|---|---|
| 1 | Start the app | Wake up; the page says **Looking for a face** |
| 2 | Look at **Images per second** on the page | About 5 with no face, about 9 while following (Wireless) **(to confirm)** |
| 3 | Sit to the robot's **left** (your right, facing it) | Turn its head toward you, not away. The most important test |
| 4 | Look at where it aims | Slightly below your eyes. Too high or low: change `look_below_face_deg` |
| 5 | Walk slowly left to right, then faster | Follow you. Lagging: try `follow_turn_duration_s` at 0.2 |
| 6 | Stand up quickly, close to the robot | Find you again by looking along your path. It may lose you a moment first: a known limit |
| 7 | Hold a phone showing a face, nearer than you | Stay on you |
| 8 | Leave its field of view | Consider you gone after about 1 s, then look back to the front |
| 9 | Stand more than 30° to the side | Turn its body too, more slowly than the head |
| 10 | Tick **Pause tracking**, then untick it | Look to the front and stay still; then find you again |
| 11 | If you started it by hand, watch the log | No repeated `Skipped N ticks` lines: the loop keeps its 50 times a second |
| 12 | Stay 5 minutes, moving a little | No drift, no shaking of the head |

## 7. If something goes wrong

| What you see | What to do |
|---|---|
| The app stops at once; the log says it could not load the face model | The robot needs internet once, to download the model from Hugging Face. Check its Wi-Fi, then start again |
| The app stops at once with an import or attribute error | The robot's software is older than 1.16: update it (step 2) |
| Nothing moves, though the app runs | Restart the robot's software (power the robot off and on). Pollen's [troubleshooting guide](https://github.com/pollen-robotics/reachy_mini/blob/main/docs/source/troubleshooting.md) covers motors that don't answer |
| The head turns the wrong way | Stop, and report it with what you saw: this is test 3, the one that matters most |
| It never finds a face | Check the head is up (a head down in the sleep pose sees the inside of the shell); improve the light; come within 2 m |
| **Start** fails: another app is running | Stop the other app first: only one runs at a time |
| The page doesn't open | Wait a few seconds after starting; check the address (`reachy-mini.local:8042` on a Wireless) |
| Images per second far below the numbers above | The robot's computer is busy: stop other programs. On the robot, `top` shows what uses the CPU |

## 8. Stop and uninstall

- **Stop:** **Stop** ⏹️ in Reachy Mini Control, `Ctrl+C` if you started it by
  hand, or:

  ```bash
  curl -X POST http://reachy-mini.local:8000/api/apps/stop-current-app
  ```

- **Uninstall**, path B (on the robot):

  ```bash
  /venvs/apps_venv/bin/pip uninstall face_tracking_app
  rm -r /home/pollen/face_tracking_app
  ```

- **Uninstall**, path C: `uv pip uninstall face_tracking_app`, then delete the
  folder.
- **Path A:** remove it from the **Applications** tab of Reachy Mini Control.
