"""Where to look: a little below the face, re-aimed only when it moves, back to the front once lost.

The first half of chapter 6 of the face tracking article (6. Move: turn the
head): where to look, when to move, and coasting when the face leaves the
image. motion.py does the turn itself.

Ported from Reachy Alive v1.4.0 (decision/reflexes/face_following.py, HeadAim),
without its attention: here the robot follows a face for as long as it is in view.
"""

import logging
from dataclasses import dataclass

import numpy as np

from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracker import TrackingSnapshot
from face_tracking_app.tracking.place import direction_of
from face_tracking_app.tracking.predict_correct import FaceTrack

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LookAt:
    """An order: where to look, and how long to take getting there.

    Attributes:
        yaw_world_rad: Left of the robot's front.
        pitch_world_rad: Below level.
        duration_s: How long the turn takes.
    """

    yaw_world_rad: float
    pitch_world_rad: float
    duration_s: float


class HeadAim:
    """The head's aim at a face. It returns LookAt orders, and remembers its last aim."""

    def __init__(self, settings: SettingsStore) -> None:
        """Start without aiming at any face."""
        self._settings = settings
        # Where it last aimed at a face: yaw, then pitch; None before the first one.
        self._aim_world_rad: tuple[float, float] | None = None

    def start(self, last_face_track: FaceTrack) -> LookAt:
        """Aim at a face that just appeared, and turn there in turn_duration_s."""
        self._aim_world_rad = self._offset_aim(direction_of(last_face_track.position_world_m))
        return self._look_at(self._aim_world_rad, self._settings.get().turn_duration_s)

    def follow(
        self, last_face_track: FaceTrack, last_image_at: float | None, now: float
    ) -> LookAt | None:
        """Re-aim at the face it follows; None if the head should stay.

        The parts of chapter 6 (Move), in order:

        - Where the face is: its direction, where it was last seen.
        - Coasting: if the latest image did not have the face, and it has been
          unseen for coast_after_s, the target keeps moving along the face's
          path, at the speed the filter estimated (it probably left the image
          the way it was going).
        - Where to look: look_below_face_deg below the target.
        - When to move: only if the aim moved more than min_move_to_follow_deg;
          smaller moves are just noise.
        - How fast: turn to the new aim in follow_turn_duration_s.
        """
        settings = self._settings.get()
        if self._aim_world_rad is None:
            return self.start(last_face_track)

        # Where the face is
        target_world_rad = direction_of(last_face_track.position_world_m)

        # Coasting
        target_world_rad = self._coast(last_face_track, last_image_at, target_world_rad, now)

        # Where to look
        aim_world_rad = self._offset_aim(target_world_rad)

        # When to move
        if not self._past_threshold(aim_world_rad, settings.min_move_to_follow_deg):
            return None

        # How fast
        self._aim_world_rad = aim_world_rad
        return self._look_at(aim_world_rad, settings.follow_turn_duration_s)

    def back_over_body(self, body_yaw_world_rad: float) -> LookAt:
        """Return the head over the body, level: where it looks once the face is lost."""
        self._aim_world_rad = None
        return LookAt(
            yaw_world_rad=body_yaw_world_rad,
            pitch_world_rad=0.0,
            duration_s=self._settings.get().turn_duration_s,
        )

    def _coast(
        self,
        last_face_track: FaceTrack,
        last_image_at: float | None,
        target_world_rad: tuple[float, float],
        now: float,
    ) -> tuple[float, float]:
        """Coasting: return the target moved along the face's path once it is unseen.

        Before coast_after_s without the face, the target is unchanged.
        """
        settings = self._settings.get()
        # The track's age alone can't tell: it includes the time spent finding
        # the face, so a face still in view would look unseen for a moment.
        seen_in_last_image = last_image_at is None or last_image_at <= last_face_track.perceived_at
        unseen_s = now - last_face_track.perceived_at

        # 1. Seen in the latest image, or missing only briefly: no coasting.
        if seen_in_last_image or unseen_s <= settings.coast_after_s:
            return target_world_rad

        # 2. Where the face would be if it kept its speed, coast_s of path at most.
        coast_s = min(unseen_s, settings.coast_s)
        coasted_world_rad = direction_of(
            last_face_track.position_world_m_at(last_face_track.perceived_at + coast_s)
        )

        # 3. In total, never farther than coast_max_deg from where it was last
        # seen: the step keeps its direction and gets shorter.
        step_yaw_rad = coasted_world_rad[0] - target_world_rad[0]
        step_pitch_rad = coasted_world_rad[1] - target_world_rad[1]
        step_rad = np.hypot(step_yaw_rad, step_pitch_rad)
        max_step_rad = np.deg2rad(settings.coast_max_deg)
        if step_rad > max_step_rad:
            shorten = max_step_rad / step_rad
            step_yaw_rad, step_pitch_rad = shorten * step_yaw_rad, shorten * step_pitch_rad
        return target_world_rad[0] + step_yaw_rad, target_world_rad[1] + step_pitch_rad

    def _offset_aim(self, target_world_rad: tuple[float, float]) -> tuple[float, float]:
        """Return where to look, look_below_face_deg below a target direction: yaw, then pitch."""
        yaw_world_rad, pitch_world_rad = target_world_rad
        below_rad = np.deg2rad(self._settings.get().look_below_face_deg)
        return yaw_world_rad, pitch_world_rad + below_rad

    def _past_threshold(self, aim_world_rad: tuple[float, float], threshold_deg: float) -> bool:
        """Return whether aim_world_rad is more than threshold_deg from the last aim."""
        yaw_moved_rad = aim_world_rad[0] - self._aim_world_rad[0]
        pitch_moved_rad = aim_world_rad[1] - self._aim_world_rad[1]
        return np.hypot(yaw_moved_rad, pitch_moved_rad) > np.deg2rad(threshold_deg)

    @staticmethod
    def _look_at(aim_world_rad: tuple[float, float], duration_s: float) -> LookAt:
        """Return the order to turn to aim_world_rad in duration_s."""
        return LookAt(
            yaw_world_rad=float(aim_world_rad[0]),
            pitch_world_rad=float(aim_world_rad[1]),
            duration_s=duration_s,
        )


class FaceFollower:
    """Decides once per tick where to look: at a face that appears, along it, and back once lost.

    Reachy Alive's FaceFollowing, without the attention: the robot follows a
    face for as long as it is in view.
    """

    def __init__(self, settings: SettingsStore) -> None:
        """Start following no face."""
        self._aim = HeadAim(settings)
        # The appearance it last reacted to; None before the first face.
        self._following_appearance_at: float | None = None
        self._is_following = False

    @property
    def is_following(self) -> bool:
        """Return whether it is following a face."""
        return self._is_following

    def tick(
        self, tracking: TrackingSnapshot, body_yaw_world_rad: float, now: float
    ) -> LookAt | None:
        """Return this tick's order, if any: look at a new face, follow it, or let go.

        - Case 1 - Start: a new face appeared; the head turns toward it.
        - Case 2 - Let go: the face followed is lost; the head comes back over the body.
        - Case 3 - Follow: the face is still in view; re-aim only if it moved.
        """
        # Case 1 - Start
        if (
            tracking.is_face_in_view
            and tracking.last_face_appeared_at != self._following_appearance_at
        ):
            self._following_appearance_at = tracking.last_face_appeared_at
            self._is_following = True
            look_at = self._aim.start(tracking.last_face_track)
            logger.info(
                "Face in view: looking at yaw %.0f°, pitch %.0f° (left and down positive)",
                np.degrees(look_at.yaw_world_rad),
                np.degrees(look_at.pitch_world_rad),
            )
            return look_at

        # Case 2 - Let go
        if self._is_following and not tracking.is_face_in_view:
            self._is_following = False
            logger.info("Face lost: back over the body")
            return self._aim.back_over_body(body_yaw_world_rad)

        # Case 3 - Follow
        if not self._is_following:
            return None
        return self._aim.follow(tracking.last_face_track, tracking.last_image_at, now)
