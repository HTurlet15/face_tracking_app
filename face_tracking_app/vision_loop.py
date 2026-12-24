"""The vision thread: grab an image, find the faces, track one, a few times a second.

It reads the camera (never the motors) and writes TrackingFacts; it never
moves the robot. It waits for the control loop to be ready: before then, no
head pose has been measured, so a face seen in an image can't be placed in
the room.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from face_tracking_app.camera_view import CameraView
from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracker import FaceTracker, TrackingFacts
from face_tracking_app.tracking.detect import FaceFinder
from face_tracking_app.tracking.place import PoseHistory
from face_tracking_app.tracking.search import find_faces

logger = logging.getLogger(__name__)


class VisionLoop:
    """Runs the tracking on one image every search_period_s, faster once a face is in view."""

    def __init__(
        self,
        camera: Any,
        face_finder: FaceFinder,
        tracker: FaceTracker,
        facts: TrackingFacts,
        poses: PoseHistory,
        settings: SettingsStore,
        paused: threading.Event,
        clock: Callable[[], float] = time.monotonic,
        camera_view: CameraView | None = None,
    ) -> None:
        """Keep what it reads and writes.

        Args:
            camera: The robot's media (reachy_mini.media): get_frame() and camera.K.
            face_finder: Finds the faces in one image (the SDK's YuNet model).
            tracker: Tracks the face, and decides when it appears and leaves.
            facts: Where the tracker writes; read here to know where to crop.
            poses: The head poses measured by the control loop.
            settings: The current tuning.
            paused: Set while the page has the tracking paused.
            clock: Where time is read: time.monotonic, or a test's own clock.
            camera_view: Where the latest image goes while the page shows the live camera.
        """
        self._camera = camera
        self._face_finder = face_finder
        self._tracker = tracker
        self._facts = facts
        self._poses = poses
        self._settings = settings
        self._paused = paused
        self._clock = clock
        self._camera_view = camera_view
        # When the last few images were judged, for images_per_s.
        self._judged_at: deque[float] = deque(maxlen=20)
        self._was_paused = False
        self._failures_in_a_row = 0

    def run(self, stop_event: threading.Event, ready: threading.Event) -> None:
        """Judge images until stop_event is set; start once `ready` is set."""
        while not ready.wait(timeout=0.1):
            if stop_event.is_set():
                return
        while not stop_event.is_set():
            started_at = time.monotonic()
            if self._paused.is_set():
                self._pause()
                stop_event.wait(0.1)
                continue
            self._was_paused = False
            try:
                self.judge_one_image()
                self._failures_in_a_row = 0
            except Exception:
                # One bad image must not end the tracking: log it, and go on.
                # A camera that keeps failing is logged once in 50 images.
                if self._failures_in_a_row % 50 == 0:
                    logger.exception("Could not judge an image")
                self._failures_in_a_row += 1
            settings = self._settings.get()
            period_s = (
                settings.tracking_period_s if self._tracker.is_in_view else settings.search_period_s
            )
            stop_event.wait(max(0.0, period_s - (time.monotonic() - started_at)))

    def _pause(self) -> None:
        """Stop tracking when the pause starts (once): forget the face, even one not confirmed."""
        if self._was_paused:
            return
        self._was_paused = True
        self._tracker.forget()
        self._judged_at.clear()
        self._facts.write(images_per_s=0.0)

    def judge_one_image(self) -> bool:
        """Grab the latest image and run the tracking on it; return whether it could be used."""
        settings = self._settings.get()
        image = self._camera.get_frame()
        taken_at = self._clock() - settings.image_age_s
        camera_matrix = self._camera.camera.K if self._camera.camera is not None else None
        if image is None or camera_matrix is None:
            return False
        # The head pose at the instant the image was taken tells where to crop.
        # If it is unknown (the control loop stalled), the whole image is
        # searched, and the faces are placed with the latest pose instead.
        # Before the control loop's first tick, there is no pose at all.
        pose_at_image = self._poses.at(taken_at)
        measured_pose = pose_at_image or self._poses.latest()
        if measured_pose is None:
            return False

        tracking = self._facts.snapshot()
        tracked_face_world_m = (
            tracking.last_face_track.position_world_m if tracking.is_face_in_view else None
        )
        image_faces = find_faces(
            image,
            camera_matrix,
            self._face_finder,
            taken_at,
            tracked_face_world_m,
            None if pose_at_image is None else pose_at_image.T_world_head,
            small_image_width_px=settings.small_image_width_px,
            min_face_score=settings.min_face_score,
            square_face_widths=settings.square_face_widths,
            min_square_px=settings.min_square_px,
            square_target_width_px=settings.square_target_width_px,
        )
        self._tracker.update(image_faces, measured_pose.T_world_head)
        if self._camera_view is not None and self._camera_view.is_on():
            self._camera_view.keep(image, image_faces)
        self._record_rate(self._clock())
        return True

    def _record_rate(self, now: float) -> None:
        """Note an image judged at now, and write how many a second, lately."""
        self._judged_at.append(now)
        if len(self._judged_at) >= 2:
            span_s = self._judged_at[-1] - self._judged_at[0]
            if span_s > 0:
                self._facts.write(images_per_s=(len(self._judged_at) - 1) / span_s)
