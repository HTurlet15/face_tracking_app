"""The app's tracker: chapters 2, 4 and 5 chained, for one image at a time.

For each image, FaceTracker.update:

1. **2. Place** each face in the room, with the head pose measured when the
   image was taken (tracking/place.py);
2. **4. Associate**: picks the face that is mine (tracking/associate.py);
3. **5. Predict and correct**: smooths it with the alpha-beta filter
   (tracking/predict_correct.py);
4. decides whether my face appeared or left (tracking/associate.py), and
   writes all this in TrackingFacts, for the control loop.

The pieces in tracking/ know nothing of the app; this file reads the app's
settings and hands their values to them.

Ported from Reachy Alive v1.4.0 (perception/vision/face_tracker.py,
face_presence_detector.py and state/vision_facts.py).
"""

import logging
import threading
from dataclasses import dataclass, replace

import numpy as np

from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracking.associate import FacePresence, pick_my_face
from face_tracking_app.tracking.detect import FaceDetection
from face_tracking_app.tracking.place import face_position_m
from face_tracking_app.tracking.predict_correct import AlphaBetaFilter, FaceTrack
from face_tracking_app.tracking.search import FacesInImage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackingSnapshot:
    """What the tracker knows, at one moment.

    Fields are never cleared: each one says what happened last.

    Attributes:
        is_face_in_view: Whether a face is in view: between its appearance and its loss.
        last_face_appeared_at: When the last face to appear appeared, or None.
        last_face_loss_confirmed_at: When the tracker was last sure a face had
            left, or None; at least face_lost_after_s after it was last seen.
        last_face_track: The track of the face last seen, or None. Its
            perceived_at is when a face was last seen.
        last_image_at: When the last image judged was taken, or None. Later
            than last_face_track.perceived_at when that image did not have the face.
        images_per_s: How many images the tracker judged per second, lately.
    """

    is_face_in_view: bool = False
    last_face_appeared_at: float | None = None
    last_face_loss_confirmed_at: float | None = None
    last_face_track: FaceTrack | None = None
    last_image_at: float | None = None
    images_per_s: float = 0.0


class TrackingFacts:
    """What the tracker knows, shared between the vision thread and the control loop.

    Written by FaceTracker only. Each write builds a new TrackingSnapshot under
    the lock, whole: a reader never sees a face that appeared without its track.
    """

    def __init__(self) -> None:
        """Start with no face seen."""
        self._lock = threading.Lock()
        self._snapshot = TrackingSnapshot()

    def snapshot(self) -> TrackingSnapshot:
        """Return what the tracker knows now, frozen."""
        with self._lock:
            return self._snapshot

    def write(self, **changes) -> None:
        """Change some fields of the snapshot, all at once."""
        with self._lock:
            self._snapshot = replace(self._snapshot, **changes)


class FaceTracker:
    """Tracks my face from image to image, and writes what it knows in TrackingFacts."""

    def __init__(self, facts: TrackingFacts, settings: SettingsStore) -> None:
        """Start with no face in view."""
        self._facts = facts
        self._settings = settings
        self._filter = AlphaBetaFilter()
        self._presence = FacePresence()
        self.forget()

    @property
    def is_in_view(self) -> bool:
        """Return whether a face is in view."""
        return self._presence.is_in_view

    def forget(self) -> None:
        """Forget the face in view, without recording that it left: the app stopped looking."""
        self._presence.forget()
        self._filter.forget()
        self._facts.write(is_face_in_view=False)

    def update(self, image: FacesInImage, T_world_head: np.ndarray) -> None:
        """Track my face through one image, placed with the head pose of when it was taken."""
        self._tune()
        settings = self._settings.get()
        perceived_at = image.perceived_at

        # 2. Place: where each face's nose is in the room, nearest first.
        faces_world_m = [
            nose_world_m(face, image, T_world_head)
            for face in image.faces
            if face.score >= self._presence.min_score
        ]
        faces_world_m = [
            face for face in faces_world_m if np.linalg.norm(face) <= settings.max_face_distance_m
        ]

        # 4. Associate: which face is mine? Once in view, it is where it should be.
        expected_world_m = self._filter.predict(perceived_at) if self.is_in_view else None
        mine_world_m = pick_my_face(faces_world_m, expected_world_m, settings.same_face_within_deg)

        # 5. Predict and correct.
        track = None if mine_world_m is None else self._filter.update(mine_world_m, perceived_at)

        # 4. Associate, again: is my face there or gone?
        was_in_view = self.is_in_view
        change = self._presence.update(perceived_at, track is not None)
        if change == FacePresence.APPEARED:
            self._facts.write(
                is_face_in_view=True,
                last_face_appeared_at=self._presence.first_seen_at,
                last_face_track=track,
            )
            logger.info("Face appeared, %.1f m away", track.distance_m)
        elif track is not None and was_in_view:
            self._facts.write(last_face_track=track)
        elif change == FacePresence.DROPPED:
            self._filter.forget()
        elif change == FacePresence.LOST:
            self._filter.forget()
            self._facts.write(is_face_in_view=False, last_face_loss_confirmed_at=perceived_at)
            logger.info("Face lost")
        self._facts.write(last_image_at=perceived_at)

    def _tune(self) -> None:
        """Hand the current settings to the filter and the presence: the page can change them."""
        settings = self._settings.get()
        self._filter.alpha = settings.alpha
        self._filter.beta = settings.beta
        self._filter.max_jump_m = settings.max_jump_m
        self._presence.enter_score = settings.enter_score
        self._presence.stay_score = settings.stay_score
        self._presence.face_present_after_s = settings.face_present_after_s
        self._presence.face_lost_after_s = settings.face_lost_after_s


def nose_world_m(
    face: FaceDetection,
    image: FacesInImage,
    T_world_head: np.ndarray,
) -> tuple[float, float, float]:
    """Return where the nose of a face found in the image is, in the world frame."""
    small_image = image.small_image
    return face_position_m(
        face.nose_image_px,
        face.box.width_px,
        (small_image.width_px, small_image.height_px),
        small_image.focal_px,
        T_world_head,
    )
