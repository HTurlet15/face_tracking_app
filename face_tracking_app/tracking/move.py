"""6. Move: turn the head toward the face, smoothly.

Two halves, two classes:

- **Where to look** (HeadAim): a little below the face (look_below_face_deg),
  only once it moved past its jitter (min_move_to_follow_deg), quickly
  (follow_turn_duration_s); and when the face leaves the image, coasting:
  the head keeps going along the face's path, at the speed the filter
  estimated, for a moment. Once the face is lost, back over the body.
- **The turn itself** (Motion): each axis follows a smooth curve (Turn) that
  starts gently and arrives still, and bends toward a new target without
  stopping first. The body follows big turns only, more slowly.

A direction is a yaw (left of the robot's front) and a pitch (below level),
in radians, in the world frame of place.py.

Needs numpy, place.py (to turn a position into a direction) and the SDK (for
the neutral head pose).
"""

from dataclasses import dataclass

import numpy as np
from reachy_mini.utils import create_head_pose

from face_tracking_app.tracking.place import direction_of
from face_tracking_app.tracking.predict_correct import FaceTrack

# The head pose looking straight ahead, which every pose is turned from.
NEUTRAL_HEAD_POSE = create_head_pose()
# The antennas at rest: about 10° off vertical, where they jitter otherwise
# (Reachy Alive, moves/base.py). Right, then left.
NEUTRAL_ANTENNAS_RAD = np.array([-0.1745, 0.1745])


# --- Where to look ---------------------------------------------------------------------------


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
    """The head's aim at a face. It returns LookAt orders, and remembers its last aim.

    Every value can be changed at any time: the next order uses it.
    """

    def __init__(
        self,
        look_below_face_deg: float = 10.0,
        min_move_to_follow_deg: float = 2.0,
        turn_duration_s: float = 1.0,
        follow_turn_duration_s: float = 0.3,
        coast_after_s: float = 0.25,
        coast_s: float = 0.5,
        coast_max_deg: float = 30.0,
    ) -> None:
        """Start without aiming at any face.

        Args:
            look_below_face_deg: How far below the face to look: not straight into the eyes.
            min_move_to_follow_deg: Smaller moves of the face are jitter: the head stays.
            turn_duration_s: How long the head takes to turn to a face that appears.
            follow_turn_duration_s: How long it takes to follow a face that moved.
            coast_after_s: How long a face must be unseen before coasting starts.
            coast_s: How many seconds of the face's path the head follows, at most.
            coast_max_deg: How far from where the face was last seen it goes, at most.
        """
        self.look_below_face_deg = look_below_face_deg
        self.min_move_to_follow_deg = min_move_to_follow_deg
        self.turn_duration_s = turn_duration_s
        self.follow_turn_duration_s = follow_turn_duration_s
        self.coast_after_s = coast_after_s
        self.coast_s = coast_s
        self.coast_max_deg = coast_max_deg
        # Where it last aimed at a face: yaw, then pitch; None before the first one.
        self._aim_world_rad: tuple[float, float] | None = None

    def start(self, last_face_track: FaceTrack) -> LookAt:
        """Aim at a face that just appeared, and turn there in turn_duration_s."""
        self._aim_world_rad = self._offset_aim(direction_of(last_face_track.position_world_m))
        return self._look_at(self._aim_world_rad, self.turn_duration_s)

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
        if self._aim_world_rad is None:
            return self.start(last_face_track)

        # Where the face is
        target_world_rad = direction_of(last_face_track.position_world_m)

        # Coasting
        target_world_rad = self._coast(last_face_track, last_image_at, target_world_rad, now)

        # Where to look
        aim_world_rad = self._offset_aim(target_world_rad)

        # When to move
        if not self._past_threshold(aim_world_rad, self.min_move_to_follow_deg):
            return None

        # How fast
        self._aim_world_rad = aim_world_rad
        return self._look_at(aim_world_rad, self.follow_turn_duration_s)

    def back_over_body(self, body_yaw_world_rad: float) -> LookAt:
        """Return the head over the body, level: where it looks once the face is lost."""
        self._aim_world_rad = None
        return LookAt(
            yaw_world_rad=body_yaw_world_rad,
            pitch_world_rad=0.0,
            duration_s=self.turn_duration_s,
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
        # The track's age alone can't tell: it includes the time spent finding
        # the face, so a face still in view would look unseen for a moment.
        seen_in_last_image = last_image_at is None or last_image_at <= last_face_track.perceived_at
        unseen_s = now - last_face_track.perceived_at

        # 1. Seen in the latest image, or missing only briefly: no coasting.
        if seen_in_last_image or unseen_s <= self.coast_after_s:
            return target_world_rad

        # 2. Where the face would be if it kept its speed, coast_s of path at most.
        coast_s = min(unseen_s, self.coast_s)
        coasted_world_rad = direction_of(
            last_face_track.position_world_m_at(last_face_track.perceived_at + coast_s)
        )

        # 3. In total, never farther than coast_max_deg from where it was last
        # seen: the step keeps its direction and gets shorter.
        step_yaw_rad = coasted_world_rad[0] - target_world_rad[0]
        step_pitch_rad = coasted_world_rad[1] - target_world_rad[1]
        step_rad = np.hypot(step_yaw_rad, step_pitch_rad)
        max_step_rad = np.deg2rad(self.coast_max_deg)
        if step_rad > max_step_rad:
            shorten = max_step_rad / step_rad
            step_yaw_rad, step_pitch_rad = shorten * step_yaw_rad, shorten * step_pitch_rad
        return target_world_rad[0] + step_yaw_rad, target_world_rad[1] + step_pitch_rad

    def _offset_aim(self, target_world_rad: tuple[float, float]) -> tuple[float, float]:
        """Return where to look, look_below_face_deg below a target direction: yaw, then pitch."""
        yaw_world_rad, pitch_world_rad = target_world_rad
        below_rad = np.deg2rad(self.look_below_face_deg)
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


# --- The turn itself -----------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """A turn of one axis (yaw or pitch) toward an angle, along a smooth curve.

    From a standstill, it is the SDK's min-jerk curve: it starts gently,
    speeds up, and slows down to arrive still. A turn can also start while the
    head is already moving (from_speed_rad_s), when a new target comes
    mid-turn: it then bends toward the new target instead of stopping first,
    and still arrives still. One fifth-degree polynomial covers both cases.

    Attributes:
        from_rad: Where the turn starts: left of the front for a yaw, below level for a pitch.
        to_rad: Where it ends.
        started_at: When it started: a time.monotonic() reading.
        duration_s: How long it takes; 0 turns at once.
        from_speed_rad_s: How fast it is already turning when it starts.
    """

    from_rad: float
    to_rad: float
    started_at: float
    duration_s: float
    from_speed_rad_s: float = 0.0

    def angle_at(self, now: float) -> float:
        """Return where the turn is at now; once it is over, where it ends."""
        if self.duration_s <= 0.0:
            return self.to_rad
        s = min(max((now - self.started_at) / self.duration_s, 0.0), 1.0)
        to_target = (10 * s**3 - 15 * s**4 + 6 * s**5) * (self.to_rad - self.from_rad)
        from_speed = (s - 6 * s**3 + 8 * s**4 - 3 * s**5) * self.from_speed_rad_s * self.duration_s
        return self.from_rad + to_target + from_speed

    def toward(self, to_rad: float, now: float, duration_s: float) -> "Turn":
        """Return a new turn to to_rad, from where this one is at now, as fast as it goes then."""
        return Turn(
            from_rad=self.angle_at(now),
            to_rad=to_rad,
            started_at=now,
            duration_s=duration_s,
            from_speed_rad_s=self.speed_at(now),
        )

    def speed_at(self, now: float) -> float:
        """Return how fast the turn goes at now, in radians per second; 0 once it is over."""
        if self.duration_s <= 0.0:
            return 0.0
        s = min(max((now - self.started_at) / self.duration_s, 0.0), 1.0)
        to_target = (30 * s**2 - 60 * s**3 + 30 * s**4) * (self.to_rad - self.from_rad)
        from_speed = (1 - 18 * s**2 + 32 * s**3 - 15 * s**4) * self.from_speed_rad_s
        return to_target / self.duration_s + from_speed


def _still(angle_rad: float = 0.0) -> Turn:
    """Return a turn that holds angle_rad."""
    return Turn(from_rad=angle_rad, to_rad=angle_rad, started_at=0.0, duration_s=0.0)


@dataclass(frozen=True)
class RobotCommand:
    """What the robot is sent on one tick.

    Attributes:
        T_world_head: The head's 4x4 pose in the world frame (place.py).
        antennas_rad: Antenna angles, right then left.
        body_yaw_world_rad: Where the body faces, left of the robot's front.
    """

    T_world_head: np.ndarray
    antennas_rad: np.ndarray
    body_yaw_world_rad: float


class Motion:
    """Turns each LookAt into smooth turns of the head and the body, and reads one command per tick.

    The head has two turns (yaw and pitch), the body one (yaw). Nobody orders
    the body: when the head's target is more than body_follows_beyond_deg
    away from it, the body starts turning there too, body_slower_than_head
    times slower, so the head leads. A small glance turns the head alone. The
    body only turns left and right: it never tilts.

    It never talks to the robot: whoever drives the robot sends what it returns.
    Both values can be changed at any time.
    """

    def __init__(
        self, body_follows_beyond_deg: float = 30.0, body_slower_than_head: float = 1.5
    ) -> None:
        """Start looking straight ahead, the body facing the front."""
        self.body_follows_beyond_deg = body_follows_beyond_deg
        self.body_slower_than_head = body_slower_than_head
        self._head_yaw = _still()
        self._head_pitch = _still()
        self._body_yaw = _still()

    def tick(self, now: float, look_at: LookAt | None) -> RobotCommand:
        """Return this tick's command, after giving the head its new target, if any."""
        if look_at is not None and self._is_new_target(look_at):
            self._head_yaw = self._head_yaw.toward(look_at.yaw_world_rad, now, look_at.duration_s)
            self._head_pitch = self._head_pitch.toward(
                look_at.pitch_world_rad, now, look_at.duration_s
            )
        self._body_follows_head(now)
        return RobotCommand(
            T_world_head=head_pose_world(
                NEUTRAL_HEAD_POSE, self._head_yaw.angle_at(now), self._head_pitch.angle_at(now)
            ),
            antennas_rad=NEUTRAL_ANTENNAS_RAD.copy(),
            body_yaw_world_rad=self._body_yaw.angle_at(now),
        )

    def body_yaw_world_rad_at(self, now: float) -> float:
        """Return where the body faces at now, left of the robot's front, in radians."""
        return self._body_yaw.angle_at(now)

    def _is_new_target(self, look_at: LookAt) -> bool:
        """Return whether look_at points elsewhere than where the head is going."""
        return (look_at.yaw_world_rad, look_at.pitch_world_rad) != (
            self._head_yaw.to_rad,
            self._head_pitch.to_rad,
        )

    def _body_follows_head(self, now: float) -> None:
        """Start turning the body where the head goes, if that is far enough away."""
        head_target_rad = self._head_yaw.to_rad
        from_body_rad = head_target_rad - self._body_yaw.angle_at(now)
        far_enough = abs(from_body_rad) > np.deg2rad(self.body_follows_beyond_deg)
        if far_enough and self._body_yaw.to_rad != head_target_rad:
            self._body_yaw = self._body_yaw.toward(
                head_target_rad, now, self._head_yaw.duration_s * self.body_slower_than_head
            )


def _still(angle_rad: float = 0.0) -> Turn:
    """Return a turn that holds angle_rad."""
    return Turn(from_rad=angle_rad, to_rad=angle_rad, started_at=0.0, duration_s=0.0)


# --- Rotations, to turn the head pose toward a direction ---------------------------------------


def yaw_rotation(yaw_rad: float) -> np.ndarray:
    """Return the 4x4 rotation by yaw_rad around the vertical axis: positive to the left."""
    cos, sin = np.cos(yaw_rad), np.sin(yaw_rad)
    return np.array(
        [
            [cos, -sin, 0.0, 0.0],
            [sin, cos, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def pitch_rotation(pitch_rad: float) -> np.ndarray:
    """Return the 4x4 rotation by pitch_rad around the side axis: positive tilts down."""
    cos, sin = np.cos(pitch_rad), np.sin(pitch_rad)
    return np.array(
        [
            [cos, 0.0, sin, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sin, 0.0, cos, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def head_pose_world(
    offset_pose: np.ndarray, yaw_world_rad: float, pitch_world_rad: float
) -> np.ndarray:
    """Return the head pose to send: the offset, turned toward a look direction.

    The offset is a pose written as if looking straight ahead (a move,
    breathing). It is tilted first, then turned: tilting a head that already
    faces sideways would roll it instead.

    Args:
        offset_pose: 4x4 head pose, written looking straight ahead.
        yaw_world_rad: Where the head looks, left of the robot's front.
        pitch_world_rad: How far below level.
    """
    return yaw_rotation(yaw_world_rad) @ pitch_rotation(pitch_world_rad) @ offset_pose
