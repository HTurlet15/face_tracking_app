"""Face Tracking App: Reachy Mini follows a face with its head.

The face tracking of Reachy Alive (https://github.com/HTurlet15/reachy_alive,
v1.4.0), taken out on its own so it can be reused and tuned without the rest.

Two parts:

- tracking/: the face tracking itself, one file per chapter of the face
  tracking article (hugoturlet.com/blog). Each file works on its own: copy
  the one you need into your own app.
- the app around it: main.py builds every part and serves the page;
  vision_loop.py and control_loop.py are the two threads; tracker.py chains
  chapters 2, 4 and 5 for each image; settings.py holds every value you may
  want to tune, editable live from the page.

README.md has a diagram of how these files talk to each other.
"""
