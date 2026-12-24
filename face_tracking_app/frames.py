"""Rotations, to turn the head toward a look direction.

`world` is fixed to the robot's base (x forward, y left, z up), like the SDK's.
The conversions from a pixel to the room are in tracking/place.py. Ported as is
from Reachy Alive v1.4.0 (frames.py).
"""

import numpy as np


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
