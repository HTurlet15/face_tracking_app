"""Face Tracking App: Reachy Mini follows a face with its head.

The face tracking of Reachy Alive (https://github.com/HTurlet15/reachy_alive,
v1.4.0), taken out on its own so it can be reused and tuned without the rest.

How one image becomes a head move, file by file, with the chapters of the
face tracking article (hugoturlet.com/blog):
- tracking/search.py: 3. Search (a small square around the face, or the whole
  image), and find_faces, which runs Search then Detect on one image;
- tracking/detect.py: 1. Detect (find the faces with YuNet);
- tracking/associate.py: 4. Associate (which face is mine, and is it there?);
- tracking/predict_correct.py: 5. Predict and correct (the alpha-beta filter);
- tracker.py: chains 2. Place, 4. Associate and 5. Predict and correct for
  each image, and writes what it knows for the control loop;
- aim.py: 6. Move, where to look: a little below the face, coasting along its
  path when it leaves the image, back to the front once it is lost;
- motion.py: 6. Move, the turn itself: smooth, and the body after the head
  when the turn is large;
- vision_loop.py and control_loop.py: the two threads that run all this;
- tracking/place.py: 2. Place on its own, reusable as is: from a pixel to the
  room, with where the head was, measured, when the image was taken;
- frames.py: the rotations to turn the head toward a direction;
- settings.py: every value you may want to tune, in one place, editable live
  from the app's page;
- main.py: the app itself, which builds all the parts and serves the page.

README.md has a diagram of how these files talk to each other.
"""
