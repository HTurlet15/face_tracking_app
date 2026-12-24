"""The face tracking itself: one file per chapter of the face tracking article.

Each file works on its own, with no thread and none of the app's settings:
you give it plain values, it gives you a result. Copy the one you need into
your own app.

- detect.py: 1. Detect, find the faces in an image.
- place.py: 2. Place, from a pixel to a place in the room.
- search.py: 3. Search, look faster by looking at less; find_faces runs
  Search then Detect on one image.
- associate.py: 4. Associate, which face is mine, and is it there or gone?
- predict_correct.py: 5. Predict and correct, the alpha-beta filter.
- move.py: 6. Move, where to look and the smooth turn of the head and body.
"""
