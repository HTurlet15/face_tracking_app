"""The head poses measured by the motors, kept a few seconds, to place each image.

The camera is in the head, and the head moves: an image must be placed with
the head pose of the instant it was taken, never the pose sent (on the robot,
the head lags the order by about half a second during a sway).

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
    """The head poses measured on the last ticks: written by the control loop, read by vision."""

    # 3 s at 50 ticks a second: far more than an image is ever late.
    KEPT = 150
    # Farther than this from every pose measured, an instant is not known.
    MAX_GAP_S = 0.1

    def __init__(self) -> None:
        """Start with no pose measured."""
        self._lock = threading.Lock()
        self._poses: deque[MeasuredPose] = deque(maxlen=self.KEPT)

    def record(self, at: float, T_world_head: np.ndarray) -> None:  # noqa: N803
        """Record where the head was measured at `at`; past KEPT, the oldest is forgotten."""
        pose = np.array(T_world_head, dtype=float, copy=True)
        pose.setflags(write=False)
        with self._lock:
            self._poses.append(MeasuredPose(at=at, T_world_head=pose))

    def at(self, at: float) -> MeasuredPose | None:
        """Return the pose measured nearest `at`; None if none within MAX_GAP_S.

        The nearest, not a blend: a tick is 20 ms, so at most 10 ms of motion
        apart, less than how well an image's age is known.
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
