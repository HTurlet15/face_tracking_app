"""The tracker: one face followed from image to image, and when it is present or lost.

It holds three chapters of the face tracking article (1. Detect and
3. Search are in vision.py, 6. Move in aim.py and motion.py):

- **2. Place:** from a pixel to a place in the room. Each nose goes to the
  world frame with the head pose *measured* when the image was taken
  (nose_world_m, with poses.py): trust what is measured, not what was asked.
- **4. Associate:** which face is mine? Two thresholds, enter_score to enter
  and stay_score to stay (FacePresence.update), and the same face is in the
  same place: within same_face_within_deg of where it is expected
  (FaceTracker._associate).
- **5. Predict and correct:** the alpha-beta filter predicts where the face
  should be from its speed, compares, and corrects (FaceFilter.update).

One image gives a detection (FaceDetection, in vision.py); several images
give a track (FaceTrack, here): where the face is, and how fast it moves.

Then FacePresence decides, despite the face finder's flickers, when a face
appeared and when it left, and writes it in TrackingFacts for the control loop.

Ported from Reachy Alive v1.4.0 (perception/vision/face_tracker.py,
face_presence_detector.py and state/vision_facts.py).
"""

import logging
import threading
from dataclasses import dataclass, replace

import numpy as np

from face_tracking_app.frames import angle_between_rad, camera_to_world, image_to_camera
from face_tracking_app.settings import SettingsStore
from face_tracking_app.vision import AVERAGE_FACE_WIDTH_M, FaceDetection, FacesInImage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceTrack:
    """A face tracked over several images: where it is, and how fast it moves.

    Positions are where its nose is, in the world frame (frames.py), in meters.

    Attributes:
        perceived_at: When the latest image it was seen in was taken (time.monotonic()).
        position_world_m: Where it was then, smoothed: (x ahead, y left, z up).
        velocity_world_m_s: How fast it moves along x, y and z, in meters per second.
    """

    perceived_at: float
    position_world_m: tuple[float, float, float]
    velocity_world_m_s: tuple[float, float, float]

    @property
    def distance_m(self) -> float:
        """Return how far the face is from the neutral head."""
        return float(np.linalg.norm(self.position_world_m))

    def position_world_m_at(self, at: float) -> tuple[float, float, float]:
        """Return where the face will be at `at` (time.monotonic()), if it keeps its speed."""
        elapsed_s = at - self.perceived_at
        return tuple(
            float(position_m + speed_m_s * elapsed_s)
            for position_m, speed_m_s in zip(
                self.position_world_m, self.velocity_world_m_s, strict=True
            )
        )


class FaceFilter:
    """An alpha-beta filter on the face's position in the world frame.

    Chapter 5 of the article, for each image: predict where the face should
    be from its speed, compare with where it is seen, and correct: the
    position moves by `alpha` of the gap, and the speed by `beta` of it.
    With alpha = 0.5, the position goes halfway toward what the camera saw:
    smooth, yet quick to follow.

    A face seen farther than `max_jump_m` from the prediction is ignored once (a
    one-image glitch); if it is seen there again, the filter starts over from it.
    """

    def __init__(self, settings: SettingsStore) -> None:
        """Start with no face."""
        self._settings = settings
        self.forget()

    def forget(self) -> None:
        """Forget the face tracked: the next one starts over."""
        self._track: FaceTrack | None = None
        self._skipped_previous = False

    def predicted_position_world_m_at(self, at: float) -> tuple[float, float, float] | None:
        """Return where the face tracked should be at `at`, in the world frame, or None."""
        return None if self._track is None else self._track.position_world_m_at(at)

    def update(
        self,
        nose_world_m: tuple[float, float, float],
        predicted_world_m: tuple[float, float, float] | None,
        perceived_at: float,
    ) -> FaceTrack:
        """Take in the face seen in the image taken at perceived_at, and return its track."""
        if self._track is None or predicted_world_m is None:
            return self._start(nose_world_m, perceived_at)
        predicted = np.array(predicted_world_m)
        residual_m = np.array(nose_world_m) - predicted
        if np.linalg.norm(residual_m) > self._settings.get().max_jump_m:
            return self._skip_or_restart(nose_world_m, perceived_at)
        return self._correct(predicted, residual_m, perceived_at)

    def _start(self, nose_world_m: tuple[float, float, float], perceived_at: float) -> FaceTrack:
        """Start tracking from the face seen, still."""
        self._track = FaceTrack(
            perceived_at=perceived_at,
            position_world_m=tuple(float(m) for m in nose_world_m),
            velocity_world_m_s=(0.0, 0.0, 0.0),
        )
        self._skipped_previous = False
        return self._track

    def _skip_or_restart(
        self, nose_world_m: tuple[float, float, float], perceived_at: float
    ) -> FaceTrack:
        """Skip a face far from the prediction once; start over from it the second time."""
        if self._skipped_previous:
            return self._start(nose_world_m, perceived_at)
        self._skipped_previous = True
        return self._track

    def _correct(
        self, predicted_world_m: np.ndarray, residual_m: np.ndarray, perceived_at: float
    ) -> FaceTrack:
        """Move the prediction and the speed toward the face seen, by alpha and beta."""
        settings = self._settings.get()
        dt_s = perceived_at - self._track.perceived_at
        if dt_s <= 0.0:
            # An image no newer than the track (the clock did not move):
            # nothing to learn, and no division by zero. Note that the same
            # camera frame read twice counts as a new image: its time comes
            # from the clock when it is read.
            return self._track
        position_world_m = predicted_world_m + settings.alpha * residual_m
        velocity_world_m_s = (
            np.array(self._track.velocity_world_m_s) + settings.beta / dt_s * residual_m
        )
        self._track = FaceTrack(
            perceived_at=perceived_at,
            position_world_m=tuple(float(m) for m in position_world_m),
            velocity_world_m_s=tuple(float(m_s) for m_s in velocity_world_m_s),
        )
        self._skipped_previous = False
        return self._track


class FaceTracker:
    """Tracks one face from image to image: associate, then correct.

    Until a face is confirmed (in view), it takes the nearest face. Once a
    face is in view, it only takes a face within `same_face_within_deg` of where that
    face should be: a different face elsewhere in the image is ignored.
    """

    def __init__(self, settings: SettingsStore) -> None:
        """Start with no face tracked."""
        self._settings = settings
        self._filter = FaceFilter(settings)

    def forget(self) -> None:
        """Forget the face tracked: the next one starts over."""
        self._filter.forget()

    def track(
        self,
        noses_world_m: list[tuple[float, float, float]],
        perceived_at: float,
        is_confirmed: bool,
    ) -> FaceTrack | None:
        """Track the face through one image; return its track, or None if it isn't seen.

        Args:
            noses_world_m: Where the nose of each face seen is, in the world frame, nearest first.
            perceived_at: When the image was taken (time.monotonic()).
            is_confirmed: Whether the face tracked is in view: only then must
                a face be the same one to be taken.
        """
        # 4. Associate: which face is mine?
        predicted_world_m = self._filter.predicted_position_world_m_at(perceived_at)
        nose_world_m = self._associate(noses_world_m, predicted_world_m, is_confirmed)
        if nose_world_m is None:
            return None

        # 5. Predict and correct
        return self._filter.update(nose_world_m, predicted_world_m, perceived_at)

    def _associate(
        self,
        noses_world_m: list[tuple[float, float, float]],
        predicted_world_m: tuple[float, float, float] | None,
        is_confirmed: bool,
    ) -> tuple[float, float, float] | None:
        """Return the nose that belongs to the face tracked, or None.

        Before the face is confirmed: the nearest face. After: the face nearest
        to where it should be now, if within same_face_within_deg.
        """
        if is_confirmed and predicted_world_m is not None:
            same_face_within_deg = self._settings.get().same_face_within_deg
            noses_world_m = sorted(
                (
                    nose
                    for nose in noses_world_m
                    if _angle_deg(nose, predicted_world_m) <= same_face_within_deg
                ),
                key=lambda nose: _angle_deg(nose, predicted_world_m),
            )
        return noses_world_m[0] if noses_world_m else None


def _angle_deg(
    nose_world_m: tuple[float, float, float], other_world_m: tuple[float, float, float]
) -> float:
    """Return the angle between two faces, seen from the neutral head, in degrees."""
    return float(np.degrees(angle_between_rad(nose_world_m, other_world_m)))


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

    Written by FacePresence only. Each write builds a new TrackingSnapshot under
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


class FacePresence:
    """Decides when a face appears and leaves, despite the face finder's flickers.

    The face finder flickers: it misses a face in one image, or imagines one
    for an image. So a face "appears" only once seen without a break for
    face_present_after_s, and "leaves" only once unseen for face_lost_after_s. The
    facts still record when it was really first and last seen: the delays only
    make the tracker sure.

    Two score thresholds (hysteresis): a new face must score enter_score to
    count; once in view, it is kept down to stay_score, because a face half
    hidden or at the image's edge scores lower.
    """

    def __init__(self, facts: TrackingFacts, settings: SettingsStore) -> None:
        """Start with no face in view."""
        self._facts = facts
        self._settings = settings
        self._tracker = FaceTracker(settings)
        self.forget()

    @property
    def is_in_view(self) -> bool:
        """Return whether a face is in view."""
        return self._in_view

    def forget(self) -> None:
        """Forget the face in view, without recording that it left: the app stopped looking."""
        self._in_view = False
        self._first_seen_at: float | None = None
        self._unseen_started_at: float | None = None
        self._tracker.forget()
        self._facts.write(is_face_in_view=False)

    def update(self, image: FacesInImage, T_world_head: np.ndarray) -> None:
        """Track the face through one image, placed with the head pose of when it was taken."""
        settings = self._settings.get()
        perceived_at = image.perceived_at
        min_score = settings.stay_score if self._in_view else settings.enter_score
        # Where each face's nose is in the world, nearest first: vision sorts them.
        noses_world_m = [
            nose_world_m(face, image, T_world_head)
            for face in image.faces
            if face.score >= min_score
        ]
        noses_world_m = [
            nose for nose in noses_world_m if np.linalg.norm(nose) <= settings.max_face_distance_m
        ]
        track = self._tracker.track(noses_world_m, perceived_at, self._in_view)
        if track is not None:
            self._on_face_seen(perceived_at, track)
        else:
            self._on_no_face(perceived_at)
        self._facts.write(last_image_at=perceived_at)

    def _on_face_seen(self, perceived_at: float, track: FaceTrack) -> None:
        """Note a face seen at perceived_at; it appears once it has been seen long enough."""
        if self._first_seen_at is None:
            self._first_seen_at = perceived_at
        self._unseen_started_at = None
        seen_long_enough = (
            perceived_at - self._first_seen_at >= self._settings.get().face_present_after_s
        )
        if self._in_view:
            self._facts.write(last_face_track=track)
        elif seen_long_enough:
            self._in_view = True
            self._facts.write(
                is_face_in_view=True,
                last_face_appeared_at=self._first_seen_at,
                last_face_track=track,
            )
            logger.info("Face appeared, %.1f m away", track.distance_m)

    def _on_no_face(self, perceived_at: float) -> None:
        """Note that no face is seen at perceived_at.

        A face not yet confirmed is forgotten at once: it must then be seen
        again without a break. A face in view leaves once unseen long enough.
        """
        if not self._in_view:
            self._first_seen_at = None
            self._tracker.forget()
            return
        if self._unseen_started_at is None:
            self._unseen_started_at = perceived_at
        unseen_s = perceived_at - self._unseen_started_at
        if unseen_s >= self._settings.get().face_lost_after_s:
            self._in_view = False
            self._first_seen_at = None
            self._unseen_started_at = None
            self._tracker.forget()
            self._facts.write(is_face_in_view=False, last_face_loss_confirmed_at=perceived_at)
            logger.info("Face lost")


def nose_world_m(
    face: FaceDetection,
    image: FacesInImage,
    T_world_head: np.ndarray,
) -> tuple[float, float, float]:
    """Return where the nose of a face found in the image is, in the world frame.

    Its distance comes from the face's width (AVERAGE_FACE_WIDTH_M): right to
    within about 20 %.
    """
    small_image = image.small_image
    distance_m = small_image.distance_of(face.box.width_px, AVERAGE_FACE_WIDTH_M)
    nose_x_px, nose_y_px = face.nose_image_px
    nose_camera_m = image_to_camera(
        nose_x_px,
        nose_y_px,
        distance_m,
        small_image.width_px,
        small_image.height_px,
        small_image.focal_px,
    )
    return tuple(float(m) for m in camera_to_world(nose_camera_m, T_world_head))
