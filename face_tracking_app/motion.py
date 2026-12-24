"""Motion: the head turns smoothly toward where it is told to look, and the body follows far turns.

The second half of chapter 6 of the face tracking article (6. Move): how
fast, and how smoothly. aim.py decides where to look.

Ported from Reachy Alive v1.4.0 (control/turn.py, head_trajectory.py,
body_trajectory.py, and the part of motion_generator.py that points the head),
without moves and breathing: the head holds the neutral pose, turned.
"""

from dataclasses import dataclass

import numpy as np
from reachy_mini.utils import create_head_pose

from face_tracking_app.aim import LookAt
from face_tracking_app.frames import head_pose_world
from face_tracking_app.settings import SettingsStore

# The head pose looking straight ahead, which every pose is turned from.
NEUTRAL_HEAD_POSE = create_head_pose()
# The antennas at rest: about 10° off vertical, where they jitter otherwise
# (Reachy Alive, moves/base.py). Right, then left.
NEUTRAL_ANTENNAS_RAD = np.array([-0.1745, 0.1745])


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


class HeadTrajectory:
    """Where the head points at each moment, on its way to the last place it was told to look."""

    def __init__(self) -> None:
        """Start pointing straight ahead, level."""
        self._yaw_turn = _still()
        self._pitch_turn = _still()

    def is_new_target(self, look_at: LookAt) -> bool:
        """Return whether look_at points elsewhere than where the head is going."""
        new_yaw = look_at.yaw_world_rad != self._yaw_turn.to_rad
        new_pitch = look_at.pitch_world_rad != self._pitch_turn.to_rad
        return new_yaw or new_pitch

    def set_target(self, look_at: LookAt, now: float) -> None:
        """Head for look_at, from where the head points at now, and as fast as it turns then."""
        self._yaw_turn = Turn(
            from_rad=self._yaw_turn.angle_at(now),
            to_rad=look_at.yaw_world_rad,
            started_at=now,
            duration_s=look_at.duration_s,
            from_speed_rad_s=self._yaw_turn.speed_at(now),
        )
        self._pitch_turn = Turn(
            from_rad=self._pitch_turn.angle_at(now),
            to_rad=look_at.pitch_world_rad,
            started_at=now,
            duration_s=look_at.duration_s,
            from_speed_rad_s=self._pitch_turn.speed_at(now),
        )

    def target_yaw_world_rad(self) -> float:
        """Return where the head is going, left of the robot's front."""
        return self._yaw_turn.to_rad

    def turn_duration_s(self) -> float:
        """Return how long the head's latest turn lasts in all, not the time left."""
        return self._yaw_turn.duration_s

    def direction_at(self, now: float) -> tuple[float, float]:
        """Return where the head looks at now: yaw, then pitch."""
        return self._yaw_turn.angle_at(now), self._pitch_turn.angle_at(now)


class BodyTrajectory:
    """Where the body faces at each moment. Nobody orders it: it follows the head.

    When the head's target is more than body_follows_beyond_deg away from the
    body, the body starts turning there too, more slowly than the head, so the head
    leads. A small glance turns the head alone. The body only turns left and
    right: it never tilts.
    """

    def __init__(self, settings: SettingsStore) -> None:
        """Start facing the robot's front."""
        self._settings = settings
        self._yaw_turn = _still()

    def follow_head(self, head_trajectory: HeadTrajectory, now: float) -> None:
        """Start turning where the head goes, if that is more than body_follows_beyond_deg away."""
        settings = self._settings.get()
        head_target_world_rad = head_trajectory.target_yaw_world_rad()
        head_target_from_body_rad = head_target_world_rad - self.yaw_world_rad_at(now)
        beyond_dead_zone = abs(head_target_from_body_rad) > np.deg2rad(
            settings.body_follows_beyond_deg
        )
        if beyond_dead_zone and self._yaw_turn.to_rad != head_target_world_rad:
            self._yaw_turn = Turn(
                from_rad=self.yaw_world_rad_at(now),
                to_rad=head_target_world_rad,
                started_at=now,
                duration_s=head_trajectory.turn_duration_s() * settings.body_slower_than_head,
                from_speed_rad_s=self._yaw_turn.speed_at(now),
            )

    def yaw_world_rad_at(self, now: float) -> float:
        """Return where the body faces at now, left of the robot's front, in radians."""
        return self._yaw_turn.angle_at(now)


@dataclass(frozen=True)
class RobotCommand:
    """What the robot is sent on one tick.

    Attributes:
        T_world_head: The head's 4x4 pose in the world frame (tracking/place.py).
        antennas_rad: Antenna angles, right then left.
        body_yaw_world_rad: Where the body faces, left of the robot's front.
    """

    T_world_head: np.ndarray
    antennas_rad: np.ndarray
    body_yaw_world_rad: float


class Motion:
    """Turns each LookAt into head and body trajectories, and reads one command per tick.

    It never talks to the robot: the control loop sends what it returns.
    """

    def __init__(self, settings: SettingsStore) -> None:
        """Start looking straight ahead, the body facing the front."""
        self._head = HeadTrajectory()
        self._body = BodyTrajectory(settings)

    def tick(self, now: float, look_at: LookAt | None) -> RobotCommand:
        """Return this tick's command, after giving the head its new target, if any."""
        if look_at is not None and self._head.is_new_target(look_at):
            self._head.set_target(look_at, now)
        self._body.follow_head(self._head, now)
        yaw_world_rad, pitch_world_rad = self._head.direction_at(now)
        return RobotCommand(
            T_world_head=head_pose_world(NEUTRAL_HEAD_POSE, yaw_world_rad, pitch_world_rad),
            antennas_rad=NEUTRAL_ANTENNAS_RAD.copy(),
            body_yaw_world_rad=self._body.yaw_world_rad_at(now),
        )

    def body_yaw_world_rad_at(self, now: float) -> float:
        """Return where the body faces at now."""
        return self._body.yaw_world_rad_at(now)
