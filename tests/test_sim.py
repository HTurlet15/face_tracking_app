"""Against the MuJoCo simulator: the whole app runs, and the simulated head turns to a face.

The simulator has no person to film, so the camera and the face finder are
stand-ins: the finder "sees" a person 1 m away, 25° to the robot's left, where
the camera would see them given the head pose the simulator measures. Everything
else is the real app: its threads, the SDK, the daemon.

Run with a simulated daemon started first:
    reachy-mini-daemon --sim --headless --no-media
    pytest -m sim
Skipped when no daemon answers on localhost:8000.
"""

import socket
import threading
import time

import numpy as np
import pytest

from face_tracking_app.frames import camera_to_image, world_to_camera
from face_tracking_app.main import FaceTrackingApp
from face_tracking_app.vision import AVERAGE_FACE_WIDTH_M
from tests.conftest import FakeCamera, found_face

PERSON_YAW_DEG = 25.0
PERSON_WORLD_M = np.array(
    [np.cos(np.deg2rad(PERSON_YAW_DEG)), np.sin(np.deg2rad(PERSON_YAW_DEG)), 0.0]
)


def daemon_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=0.5):
            return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(not daemon_running(), reason="no simulated daemon on localhost:8000"),
]


class SimulatedPersonFinder:
    """Sees one person at PERSON_WORLD_M, placed with the head pose the simulator measures."""

    def __init__(self, reachy_mini, camera: FakeCamera) -> None:
        self.reachy_mini = reachy_mini
        self.camera = camera
        self.visible = True

    def detect(self, frame_bgr):
        height_px, width_px = frame_bgr.shape[:2]
        if not self.visible or width_px != 320:
            return []
        focal_px = self.camera.K[0, 0] * width_px / 1280
        point_camera_m = world_to_camera(PERSON_WORLD_M, self.reachy_mini.get_current_head_pose())
        if point_camera_m[2] <= 0.1:
            return []
        x_px, y_px = camera_to_image(point_camera_m, width_px, height_px, focal_px)
        if not (0 <= x_px < width_px and 0 <= y_px < height_px):
            return []
        return [found_face(x_px, y_px, focal_px * AVERAGE_FACE_WIDTH_M / point_camera_m[2])]


class SimulatedFaceTrackingApp(FaceTrackingApp):
    """The real app, with the simulated person in place of the camera and YuNet."""

    custom_app_url = None  # no page: port 8042 stays free

    def run(self, reachy_mini, stop_event):
        self.reachy_mini = reachy_mini
        self.fake_camera = FakeCamera()
        self.finder = SimulatedPersonFinder(reachy_mini, self.fake_camera)
        super().run(reachy_mini, stop_event)

    def _face_finder(self, settings):
        return self.finder

    def _camera(self, reachy_mini):
        return self.fake_camera


def head_yaw_deg(reachy_mini) -> float:
    pose = reachy_mini.get_current_head_pose()
    return float(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])))


def test_the_simulated_head_turns_to_the_face_and_back():
    app = SimulatedFaceTrackingApp()
    thread = threading.Thread(target=app.wrapped_run, daemon=True)
    thread.start()
    try:
        # Waking up takes a few seconds; the face then appears after 0.4 s.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if hasattr(app, "reachy_mini") and head_yaw_deg(app.reachy_mini) > 20.0:
                break
            time.sleep(0.2)
        time.sleep(1.5)  # let it settle
        assert head_yaw_deg(app.reachy_mini) == pytest.approx(PERSON_YAW_DEG, abs=4.0)

        app.finder.visible = False
        time.sleep(3.5)  # lost after 1 s, then a 1 s turn back
        assert head_yaw_deg(app.reachy_mini) == pytest.approx(0.0, abs=3.0)
    finally:
        app.stop()
        thread.join(timeout=15.0)
    assert not thread.is_alive()
