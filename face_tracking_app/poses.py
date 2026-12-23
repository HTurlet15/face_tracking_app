"""The head poses measured by the motors over the last few seconds.

Why: the camera is in the head, and the head moves. To know where a face seen
in an image is in the room, we need where the head was *when the image was
taken*, measured by the motors, not the pose we asked for (on the robot, the
head can lag the order by about half a second).

Ported from Reachy Alive v1.4.0 (state/robot_state.py, MeasuredPose).
"""

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeasuredPose:
    """Where the head was, measured by its motors.

    Attributes:
        at: When it was measured (time.monotonic()).
        T_world_head: The head's 4x4 pose in the world frame (frames.py); read-only.
    """

    at: float
    T_world_head: np.ndarray


class PoseHistory:
    """The head poses of the last ticks: written by the control loop, read by the vision thread."""

    # 3 s at 50 ticks a second: far more than an image is ever late.
    KEPT = 150
    # If no pose was measured within this of an instant, that instant's pose is unknown.
    MAX_GAP_S = 0.1

    def __init__(self) -> None:
        """Start with no pose measured."""
        self._lock = threading.Lock()
        self._poses: deque[MeasuredPose] = deque(maxlen=self.KEPT)

    def record(self, at: float, T_world_head: np.ndarray) -> None:
        """Record where the head was measured at `at`; past KEPT, the oldest is forgotten."""
        pose = np.array(T_world_head, dtype=float, copy=True)
        pose.setflags(write=False)
        with self._lock:
            self._poses.append(MeasuredPose(at=at, T_world_head=pose))

    def at(self, at: float) -> MeasuredPose | None:
        """Return the pose measured nearest to `at`; None if none is within MAX_GAP_S.

        We take the nearest pose rather than blending two: ticks are 20 ms
        apart, so the nearest is at most 10 ms off, less than the uncertainty
        on when an image was taken.
        """
        with self._lock:
            poses = list(self._poses)
        if not poses:
            return None
        nearest = min(poses, key=lambda pose: abs(pose.at - at))
        if abs(nearest.at - at) > self.MAX_GAP_S:
            return None
        return nearest

    def latest(self) -> MeasuredPose | None:
        """Return the last pose measured, or None before the first tick."""
        with self._lock:
            return self._poses[-1] if self._poses else None
