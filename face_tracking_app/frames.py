"""Frames: converting a point or a pose from one frame to another.

Named like the SDK's: `world` is fixed to the robot's base, with its origin at
the neutral head (x forward, y left, z up); `head` moves with the head;
`camera` is the camera's optical frame (x right, y down, z forward); `image`
is in pixels from its top-left corner. `T_a_b` is the 4x4 transform from
frame b to frame a: `T_world_head @ T_head_camera` is `T_world_camera`.

A direction is a yaw (left of the robot's front) and a pitch (below level),
like the SDK's head. Numbers and numpy arrays only: this module knows none
of the app's types. Ported as is from Reachy Alive v1.4.0 (frames.py).
"""

import numpy as np
from reachy_mini.vision.look_at import default_head_to_camera_transform

# Where the camera sits in the head, from the robot's CAD.
T_HEAD_CAMERA = default_head_to_camera_transform()


def image_to_camera(
    x_px: float, y_px: float, distance_m: float, width_px: int, height_px: int, focal_px: float
) -> np.ndarray:
    """Return the point seen at a pixel, distance_m away, in the camera frame.

    A pinhole camera: the image's center is straight ahead.

    Args:
        x_px: The pixel, from the image's left edge.
        y_px: The pixel, from its top edge.
        distance_m: How far the point is, along the camera's axis.
        width_px: The image's width.
        height_px: Its height.
        focal_px: The focal length, in pixels of that image.
    """
    return np.array(
        [
            (x_px - width_px / 2) * distance_m / focal_px,
            (y_px - height_px / 2) * distance_m / focal_px,
            distance_m,
        ]
    )


def camera_to_world(point_camera_m: np.ndarray, T_world_head: np.ndarray) -> np.ndarray:
    """Return a point seen in the camera frame, in the world frame.

    Args:
        point_camera_m: The point (x, y, z) in the camera frame, in meters.
        T_world_head: The head pose when the point was seen.
    """
    T_world_camera = T_world_head @ T_HEAD_CAMERA
    return (T_world_camera @ np.append(point_camera_m, 1.0))[:3]


def world_to_camera(point_world_m: np.ndarray | tuple, T_world_head: np.ndarray) -> np.ndarray:
    """Return a point of the world frame, in the camera frame: camera_to_world's inverse."""
    T_world_camera = T_world_head @ T_HEAD_CAMERA
    return (np.linalg.inv(T_world_camera) @ np.append(point_world_m, 1.0))[:3]


def camera_to_image(
    point_camera_m: np.ndarray, width_px: int, height_px: int, focal_px: float
) -> tuple[float, float]:
    """Return the pixel a point of the camera frame is seen at: image_to_camera's inverse."""
    x_m, y_m, z_m = point_camera_m
    return focal_px * x_m / z_m + width_px / 2, focal_px * y_m / z_m + height_px / 2


def direction_of(point_world_m: np.ndarray | tuple) -> tuple[float, float]:
    """Return the direction of a point from the neutral head: yaw, then pitch, in radians.

    Args:
        point_world_m: The point (x, y, z) in the world frame, in meters.
    """
    x_m, y_m, z_m = point_world_m
    yaw_world_rad = float(np.arctan2(y_m, x_m))
    pitch_world_rad = float(np.arctan2(-z_m, np.hypot(x_m, y_m)))
    return yaw_world_rad, pitch_world_rad


def angle_between_rad(point_a_m: np.ndarray | tuple, point_b_m: np.ndarray | tuple) -> float:
    """Return the angle between two points, seen from the origin of their frame, in radians."""
    a, b = np.asarray(point_a_m, float), np.asarray(point_b_m, float)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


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
