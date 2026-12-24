"""Try the app without a robot: the simulator, and a simulated person who walks around.

The simulator has no person to film, so this replaces the camera and the face
model with stand-ins: a person 1.2 m away walks slowly from side to side, and
now and then steps out of view. The camera draws their face where the
simulated head would see it, and the stand-in face model finds it there.
Everything else is the real app: its threads, the SDK, the simulated robot,
and its page.

1. Start the simulator, in a first terminal (leave out --headless to see the
   robot move in a 3D window):
       reachy-mini-daemon --sim --no-media
2. Start the demo, in a second terminal:
       python -m face_tracking_app.demo
3. Open http://localhost:8042: the page shows where the robot places the
   person, and the 3D window shows its head following them.
"""

import logging
import math
import time

import numpy as np

from face_tracking_app.main import FaceTrackingApp
from face_tracking_app.tracking.place import AVERAGE_FACE_WIDTH_M, camera_to_image, world_to_camera

# The walk: 1.2 m away, from 35° left to 35° right and back, every 20 s.
DISTANCE_M = 1.2
SWING_DEG = 35.0
WALK_PERIOD_S = 20.0
# Every 30 s, the person steps out of view for 4 s.
AWAY_EVERY_S = 30.0
AWAY_FOR_S = 4.0


class StandInCamera:
    """The robot's media, stood in: a dark 1280x720 image, with the walking person drawn on it.

    The face is a plain oval. The stand-in face model finds it by its color, in the small
    image or in a crop, so the app searches its small square as it does on the robot.
    """

    def __init__(self) -> None:
        """Set the robot camera's intrinsics; the person is given later."""
        self.camera = self
        self.K = np.array([[560.0, 0.0, 640.0], [0.0, 560.0, 360.0], [0.0, 0.0, 1.0]])
        self.person: WalkingPerson | None = None
        rows, columns = np.mgrid[0:720, 0:1280]
        self._rows, self._columns = rows, columns

    def get_frame(self) -> np.ndarray:
        """Return the image: dark, with the person's face where the camera would see it."""
        image = np.full((720, 1280, 3), (64, 38, 42), dtype=np.uint8)
        seen = None if self.person is None else self.person.seen_at_px(1280, 720, self.K[0, 0])
        if seen is not None:
            x_px, y_px, width_px = seen
            inside = ((self._columns - x_px) / (width_px / 2)) ** 2 + (
                (self._rows - y_px) / (width_px * 0.62)
            ) ** 2 <= 1
            image[inside] = (179, 217, 255)  # BGR: a light skin tone
        return image


class StandInFace:
    """A face as the SDK's face model returns it."""

    def __init__(self, x_px: float, y_px: float, width_px: float) -> None:
        """Center the face's box on its nose."""
        self.bbox = (x_px - width_px / 2, y_px - width_px / 2, width_px, width_px)
        self.nose = (x_px, y_px)
        self.score = 0.9


class WalkingPerson:
    """The walking person, and the face model stood in: it finds the face drawn on the image."""

    def __init__(self, reachy_mini, camera: StandInCamera) -> None:
        """Start the walk now."""
        self._reachy_mini = reachy_mini
        self._camera = camera
        self._started_at = time.monotonic()

    def position_world_m(self, now: float) -> np.ndarray | None:
        """Return where the person's nose is in the room, or None while they are away."""
        t = now - self._started_at
        if t % AWAY_EVERY_S > AWAY_EVERY_S - AWAY_FOR_S:
            return None
        yaw_rad = math.radians(SWING_DEG) * math.sin(2 * math.pi * t / WALK_PERIOD_S)
        return np.array([DISTANCE_M * math.cos(yaw_rad), DISTANCE_M * math.sin(yaw_rad), 0.0])

    def seen_at_px(
        self, width_px: int, height_px: int, focal_px: float
    ) -> tuple[float, float, float] | None:
        """Return where the person's nose is in an image of that size, and the face's width.

        None while the person is away, behind the camera, or out of the image.
        """
        person_m = self.position_world_m(time.monotonic())
        if person_m is None:
            return None
        point_camera_m = world_to_camera(person_m, self._reachy_mini.get_current_head_pose())
        if point_camera_m[2] <= 0.1:
            return None
        x_px, y_px = camera_to_image(point_camera_m, width_px, height_px, focal_px)
        if not (0 <= x_px < width_px and 0 <= y_px < height_px):
            return None
        return x_px, y_px, focal_px * AVERAGE_FACE_WIDTH_M / point_camera_m[2]

    def detect(self, frame_bgr: np.ndarray) -> list[StandInFace]:
        """Find the drawn face in the image given (the small image or a crop), in its pixels."""
        skin = (frame_bgr[:, :, 2] > 200) & (frame_bgr[:, :, 0] > 150)
        if not skin.any():
            return []
        rows, columns = np.nonzero(skin)
        width_px = float(columns.max() - columns.min() + 1)
        return [StandInFace(float(columns.mean()), float(rows.mean()), width_px)]


class DemoApp(FaceTrackingApp):
    """The real app, with the walking person in place of the camera and the face model."""

    # The person stands in for the camera: no need for the robot's media.
    request_media_backend = "no_media"

    def run(self, reachy_mini, stop_event) -> None:
        """Stand in for the camera and the face model, then run the app as usual."""
        self._stand_in_camera = StandInCamera()
        self._person = WalkingPerson(reachy_mini, self._stand_in_camera)
        self._stand_in_camera.person = self._person
        super().run(reachy_mini, stop_event)

    def _face_finder(self, settings):
        return self._person

    def _camera(self, reachy_mini):
        return self._stand_in_camera


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("face_tracking_app").setLevel(logging.INFO)
    demo = DemoApp()
    try:
        demo.wrapped_run()
    except KeyboardInterrupt:
        demo.stop()
