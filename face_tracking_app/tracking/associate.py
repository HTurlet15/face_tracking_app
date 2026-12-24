"""4. Associate: which face is mine?

Two questions, one function and one class:

- **Which face is mine?** (pick_my_face) Before a face is mine, take the
  nearest one. Once a face is mine, it is in the same place: take the face
  nearest to where it should be, if within same_face_within_deg. A face
  elsewhere in the image, even nearer, is someone else.
- **Is my face there or gone?** (FacePresence) The face finder flickers: it
  misses a face in one image, or imagines one for an image. So a face
  "appears" only once seen without a break for face_present_after_s, and
  "leaves" only once unseen for face_lost_after_s. Two score thresholds
  (hysteresis): a new face must score enter_score to count; once in view, it
  is kept down to stay_score, because a face half hidden or at the image's
  edge scores lower.

Needs only numpy, and place.py for the angle between two faces.
"""

import numpy as np

from face_tracking_app.tracking.place import angle_between_rad

Point = tuple[float, float, float]


def pick_my_face(
    faces_world_m: list[Point], expected_world_m: Point | None, same_face_within_deg: float
) -> Point | None:
    """Return the face that is mine, or None.

    Args:
        faces_world_m: Where each face seen is, nearest first.
        expected_world_m: Where my face should be now (the filter's
            prediction); None when no face is mine yet: then the nearest is taken.
        same_face_within_deg: How far, seen from the head, a face can be from
            where mine should be and still be mine.
    """
    if expected_world_m is None:
        return faces_world_m[0] if faces_world_m else None
    angles_deg = [
        (float(np.degrees(angle_between_rad(face, expected_world_m))), face)
        for face in faces_world_m
    ]
    close = [(angle, face) for angle, face in angles_deg if angle <= same_face_within_deg]
    return min(close, key=lambda pair: pair[0])[1] if close else None


class FacePresence:
    """Decides when my face appears and leaves, despite the face finder's flickers.

    All four values can be changed at any time: the next image uses them.
    """

    APPEARED = "appeared"
    LOST = "lost"
    # A face seen but not yet in view, then missed: whoever tracks it should start over.
    DROPPED = "dropped"

    def __init__(
        self,
        enter_score: float = 0.6,
        stay_score: float = 0.35,
        face_present_after_s: float = 0.4,
        face_lost_after_s: float = 1.0,
    ) -> None:
        """Start with no face in view.

        Args:
            enter_score: The score a new face needs to count.
            stay_score: The score a face in view needs to stay.
            face_present_after_s: How long a face must be seen, without a break, to appear.
            face_lost_after_s: How long a face in view must be unseen to leave.
        """
        self.enter_score = enter_score
        self.stay_score = stay_score
        self.face_present_after_s = face_present_after_s
        self.face_lost_after_s = face_lost_after_s
        self.forget()

    @property
    def is_in_view(self) -> bool:
        """Return whether a face is in view."""
        return self._in_view

    @property
    def min_score(self) -> float:
        """Return the score a face needs now: stay_score once in view, else enter_score."""
        return self.stay_score if self._in_view else self.enter_score

    @property
    def first_seen_at(self) -> float | None:
        """Return when the face seen now was first seen, without a break; None if none is."""
        return self._first_seen_at

    def forget(self) -> None:
        """Forget the face in view, without saying it left."""
        self._in_view = False
        self._first_seen_at: float | None = None
        self._unseen_started_at: float | None = None

    def update(self, perceived_at: float, face_seen: bool) -> str | None:
        """Take in whether my face was seen in the image taken at perceived_at.

        Returns:
            APPEARED when it has just appeared, LOST when it has just left,
            DROPPED when a face not yet in view was missed, else None.
        """
        if face_seen:
            return self._seen(perceived_at)
        return self._unseen(perceived_at)

    def _seen(self, perceived_at: float) -> str | None:
        if self._first_seen_at is None:
            self._first_seen_at = perceived_at
        self._unseen_started_at = None
        if not self._in_view and perceived_at - self._first_seen_at >= self.face_present_after_s:
            self._in_view = True
            return self.APPEARED
        return None

    def _unseen(self, perceived_at: float) -> str | None:
        # A face not yet in view is forgotten at once: it must then be seen
        # again without a break.
        if not self._in_view:
            self._first_seen_at = None
            return self.DROPPED
        if self._unseen_started_at is None:
            self._unseen_started_at = perceived_at
        if perceived_at - self._unseen_started_at >= self.face_lost_after_s:
            self.forget()
            return self.LOST
        return None
