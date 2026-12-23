"""Face Tracking App: Reachy Mini follows a face with its head.

The face tracking of Reachy Alive (https://github.com/HTurlet15/reachy_alive,
v1.4.0), taken out on its own so it can be reused and tuned without the rest.

How one image becomes a head move, file by file:
- vision.py: find the faces in the image, in a crop around the face tracked
  once there is one;
- tracker.py: place each face in the world, follow one face from image to
  image, decide when it appeared and when it left;
- aim.py: decide where to look: a little below the face, along its path for a
  moment when it leaves the image, back to the front once it is lost;
- motion.py: turn the head there smoothly, and the body after it when the turn
  is large;
- vision_loop.py and control_loop.py: the two threads that run all this;
- settings.py: every value you may want to tune, in one place, editable live
  from the app's page.
"""
