"""2. Place: from a pixel in the image to a place in the room.

The camera is in the head, and the head moves. So a face seen in an image is
placed with where the head was *when the image was taken*, as measured by its
motors, not with the pose we asked for: on the robot, the head can lag the
order by about half a second. Trust what is measured, not what was asked.

Three steps, each a function here:
1. how far the face is: from its width in pixels (distance_from_width);
2. where it is from the camera: from the pixel of its nose (image_to_camera);
3. where it is in the room: with the head pose of that instant
   (camera_to_world, and PoseHistory to find that pose).
face_position_m does all three in one call.

Frames are named like the SDK's: `world` is fixed to the robot's base, with
its origin at the neutral head (x forward, y left, z up); `head` moves with
the head; `camera` is the camera's optical frame (x right, y down, z
forward); `image` is in pixels from its top-left corner. `T_a_b` is the 4x4
transform from frame b to frame a: `T_world_head @ T_head_camera` is
`T_world_camera`. A direction is a yaw (left of the robot's front) and a
pitch (below level), like the SDK's head.

Needs only numpy, and the SDK for where the camera sits in the head (pass
your own T_head_camera to do without).
"""

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
from reachy_mini.vision.look_at import default_head_to_camera_transform

# Where the camera sits in the head, from the robot's CAD.
T_HEAD_CAMERA = default_head_to_camera_transform()

# The average width of a face, as the face finder boxes it. A face's distance
# is computed from it; checked against a tape measure from 0.5 to 2.5 m.
# Faces differ by about 20 % in width, so the distance can be off by as much.
# Known issue: the true average is about 0.161 m. 0.195 makes up for a focal
# length that SDK 1.16 reports too short (fixed in pollen-robotics/reachy_mini
# PR #1610): distances are right, but directions are about 20 % too large.
# Switch to 0.161 with the SDK version that has the fix (see the article,
# chapter 2).
AVERAGE_FACE_WIDTH_M = 0.195


# 1. How far the face is.


def distance_from_width(
    width_px: float, focal_px: float, real_width_m: float = AVERAGE_FACE_WIDTH_M
) -> float:
    """Return how far a thing real_width_m wide is when it looks width_px wide.

    A pinhole camera: twice as far looks half as wide. Right to within about
    20 % for a face, since faces aren't all the same width.

    Args:
        width_px: How wide it looks, in pixels of the image.
        focal_px: The focal length, in pixels of that same image.
        real_width_m: How wide it really is.
    """
    return focal_px * real_width_m / width_px


# 2. Where it is from the camera.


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


def camera_to_image(
    point_camera_m: np.ndarray, width_px: int, height_px: int, focal_px: float
) -> tuple[float, float]:
    """Return the pixel a point of the camera frame is seen at: image_to_camera's inverse."""
    x_m, y_m, z_m = point_camera_m
    return focal_px * x_m / z_m + width_px / 2, focal_px * y_m / z_m + height_px / 2


# 3. Where it is in the room.


def camera_to_world(
    point_camera_m: np.ndarray, T_world_head: np.ndarray, T_head_camera: np.ndarray = T_HEAD_CAMERA
) -> np.ndarray:
    """Return a point seen in the camera frame, in the world frame.

    Args:
        point_camera_m: The point (x, y, z) in the camera frame, in meters.
        T_world_head: The head pose when the point was seen, measured.
        T_head_camera: Where the camera sits in the head.
    """
    T_world_camera = T_world_head @ T_head_camera
    return (T_world_camera @ np.append(point_camera_m, 1.0))[:3]


def world_to_camera(
    point_world_m: np.ndarray | tuple,
    T_world_head: np.ndarray,
    T_head_camera: np.ndarray = T_HEAD_CAMERA,
) -> np.ndarray:
    """Return a point of the world frame, in the camera frame: camera_to_world's inverse."""
    T_world_camera = T_world_head @ T_head_camera
    return (np.linalg.inv(T_world_camera) @ np.append(point_world_m, 1.0))[:3]


def face_position_m(
    nose_px: tuple[float, float],
    face_width_px: float,
    image_size_px: tuple[int, int],
    focal_px: float,
    T_world_head: np.ndarray,
) -> tuple[float, float, float]:
    """Return where a face's nose is in the room, from where it is in the image.

    The three steps of this chapter in one call.

    Args:
        nose_px: Where the nose is in the image, (x, y) in pixels.
        face_width_px: How wide the face looks, in pixels.
        image_size_px: The image's (width, height).
        focal_px: The focal length, in pixels of that image.
        T_world_head: The head pose measured when the image was taken.

    Returns:
        (x ahead, y left, z up) in the world frame, in meters.
    """
    width_px, height_px = image_size_px
    distance_m = distance_from_width(face_width_px, focal_px)
    nose_camera_m = image_to_camera(*nose_px, distance_m, width_px, height_px, focal_px)
    return tuple(float(m) for m in camera_to_world(nose_camera_m, T_world_head))


# A place as a direction, and the angle between two places.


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


# The head pose at the instant an image was taken.


@dataclass(frozen=True)
class MeasuredPose:
    """Where the head was, measured by its motors.

    Attributes:
        at: When it was measured (time.monotonic()).
        T_world_head: The head's 4x4 pose in the world frame; read-only.
    """

    at: float
    T_world_head: np.ndarray


class PoseHistory:
    """The head poses of the last 3 seconds, to find the one of the instant an image was taken.

    Thread-safe: one thread can record while another reads.
    """

    # 3 s at 50 poses a second: far more than an image is ever late.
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

        We take the nearest pose rather than blending two: poses are 20 ms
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
        """Return the last pose measured, or None before the first one."""
        with self._lock:
            return self._poses[-1] if self._poses else None
