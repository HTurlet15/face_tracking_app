"""Stand-ins for the robot, its camera and the face finder: the tests run without a robot."""

from dataclasses import dataclass

import numpy as np
import pytest

from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracking.detect import FaceDetection, ImageBox, SmallImage
from face_tracking_app.tracking.place import AVERAGE_FACE_WIDTH_M

# The small image, as on the robot: 320 px wide.
CAMERA = SmallImage(width_px=320, height_px=180, focal_px=140.0)


@pytest.fixture
def settings() -> SettingsStore:
    return SettingsStore()


def face_at(distance_m: float, nose_x_px: float = 160.0, nose_y_px: float = 90.0, score=0.9):
    """A face distance_m away, its nose at these pixels of the small image."""
    width_px = CAMERA.focal_px * AVERAGE_FACE_WIDTH_M / distance_m
    return FaceDetection(
        box=ImageBox(nose_x_px - width_px / 2, nose_y_px - width_px / 2, width_px, width_px),
        nose_image_px=(nose_x_px, nose_y_px),
        score=score,
    )


@dataclass(frozen=True)
class SdkFace:
    """A face as the SDK's FaceDetector returns it."""

    bbox: tuple[float, float, float, float]
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    score: float


def found_face(nose_x_px: float, nose_y_px: float, width_px: float, score: float = 0.9):
    """A face found at these pixels of whatever image the finder was given."""
    return SdkFace(
        bbox=(nose_x_px - width_px / 2, nose_y_px - width_px / 2, width_px, width_px),
        right_eye=(nose_x_px - width_px / 4, nose_y_px - width_px / 6),
        left_eye=(nose_x_px + width_px / 4, nose_y_px - width_px / 6),
        nose=(nose_x_px, nose_y_px),
        score=score,
    )


class ScriptedFinder:
    """A face finder that returns what it is told, and remembers the size of each image it got."""

    def __init__(self, faces=None) -> None:
        self.faces = list(faces or [])
        self.image_shapes: list[tuple[int, ...]] = []

    def detect(self, frame_bgr):
        self.image_shapes.append(frame_bgr.shape)
        return list(self.faces)


class FakeCamera:
    """reachy_mini.media's stand-in: a black 1280x720 image, and its intrinsics."""

    def __init__(self) -> None:
        self.camera = self
        self.K = np.array([[560.0, 0.0, 640.0], [0.0, 560.0, 360.0], [0.0, 0.0, 1.0]])

    def get_frame(self):
        return np.zeros((720, 1280, 3), dtype=np.uint8)


class FakeRobot:
    """reachy_mini's stand-in for the control loop: the head is where it was last sent."""

    def __init__(self) -> None:
        self.head_pose = np.eye(4)
        self.sent: list[dict] = []
        self.calls: list[str] = []

    def get_current_head_pose(self):
        return self.head_pose.copy()

    def set_target(self, head=None, antennas=None, body_yaw=None):
        self.sent.append({"head": head, "antennas": antennas, "body_yaw": body_yaw})
        self.head_pose = np.array(head)

    def enable_motors(self):
        self.calls.append("enable_motors")

    def disable_motors(self):
        self.calls.append("disable_motors")

    def wake_up(self):
        self.calls.append("wake_up")

    def goto_sleep(self):
        self.calls.append("goto_sleep")
