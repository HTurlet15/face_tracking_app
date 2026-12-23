"""One face, from the image to the head: every part wired as in main.py, with stand-ins.

Someone sits 1 m away, 20° to the robot's left. The finder sees them in each image,
where the camera would see them given where the head is. The head should turn to them.
"""

import threading

import numpy as np
import pytest

from face_tracking_app.aim import FaceFollower
from face_tracking_app.control_loop import ControlLoop
from face_tracking_app.frames import camera_to_image, world_to_camera
from face_tracking_app.motion import Motion
from face_tracking_app.poses import PoseHistory
from face_tracking_app.tracker import FacePresence, TrackingFacts
from face_tracking_app.vision import AVERAGE_FACE_WIDTH_M, FaceSearch
from face_tracking_app.vision_loop import VisionLoop
from tests.conftest import FakeCamera, FakeRobot, found_face

PERSON_WORLD_M = np.array([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20)), 0.0])


class PersonFinder:
    """Sees one person at PERSON_WORLD_M, wherever the head looks, in the whole image."""

    def __init__(self, robot: FakeRobot, camera: FakeCamera) -> None:
        self.robot = robot
        self.camera = camera
        self.visible = True

    def detect(self, frame_bgr):
        if not self.visible:
            return []
        height_px, width_px = frame_bgr.shape[:2]
        # Only the whole image is handed over here: one pixel in 4 of 1280.
        if width_px != 320:
            return []
        focal_px = self.camera.K[0, 0] * width_px / 1280
        point_camera_m = world_to_camera(PERSON_WORLD_M, self.robot.head_pose)
        x_px, y_px = camera_to_image(point_camera_m, width_px, height_px, focal_px)
        face_width_px = focal_px * AVERAGE_FACE_WIDTH_M / point_camera_m[2]
        return [found_face(x_px, y_px, face_width_px)]


def yaw_deg_of(pose) -> float:
    return float(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])))


def test_the_head_turns_to_a_face_follows_it_and_comes_back_once_it_left(settings):
    robot, camera = FakeRobot(), FakeCamera()
    finder = PersonFinder(robot, camera)
    facts, poses = TrackingFacts(), PoseHistory()
    presence = FacePresence(facts, settings)
    clock = {"now": 100.0}
    vision = VisionLoop(
        camera,
        FaceSearch(finder),
        presence,
        facts,
        poses,
        settings,
        paused=threading.Event(),
        clock=lambda: clock["now"],
    )
    control = ControlLoop(FaceFollower(settings), Motion(settings), facts, poses)

    def run_for(seconds: float) -> None:
        """50 ticks a second, one image every 10 ticks, on the test's own clock."""
        for tick in range(round(seconds * 50)):
            control.tick(robot, clock["now"])
            if tick % 10 == 0:
                vision.judge_one_image()
            clock["now"] = round(clock["now"] + 0.02, 6)

    run_for(3.0)
    assert facts.snapshot().is_face_in_view
    # The head looks 20° to the left: at the face.
    assert yaw_deg_of(robot.head_pose) == pytest.approx(20.0, abs=2.0)

    finder.visible = False
    run_for(3.0)
    assert not facts.snapshot().is_face_in_view
    # Back over the body, which stayed facing the front (a 20° turn is a glance).
    assert yaw_deg_of(robot.head_pose) == pytest.approx(0.0, abs=1.0)


def test_the_control_loop_wakes_the_robot_and_puts_it_to_sleep(settings):
    robot = FakeRobot()
    facts, poses = TrackingFacts(), PoseHistory()
    control = ControlLoop(FaceFollower(settings), Motion(settings), facts, poses)
    stop, ready = threading.Event(), threading.Event()
    thread = threading.Thread(target=control.run, args=(robot, stop, ready))
    thread.start()
    assert ready.wait(1.0)
    stop.set()
    thread.join(1.0)
    assert robot.calls[:2] == ["enable_motors", "wake_up"]
    assert robot.calls[-2:] == ["goto_sleep", "disable_motors"]
    assert robot.sent  # it streamed poses while it ran


def test_a_pause_forgets_even_a_face_not_yet_confirmed(settings):
    robot, camera = FakeRobot(), FakeCamera()
    finder = PersonFinder(robot, camera)
    facts, poses = TrackingFacts(), PoseHistory()
    presence = FacePresence(facts, settings)
    clock = {"now": 100.0}
    paused = threading.Event()
    vision = VisionLoop(
        camera,
        FaceSearch(finder),
        presence,
        facts,
        poses,
        settings,
        paused=paused,
        clock=lambda: clock["now"],
    )
    poses.record(100.0, np.eye(4))

    vision.judge_one_image()  # seen once: not yet in view
    paused.set()
    vision._pause()
    paused.clear()
    clock["now"] = 100.5
    poses.record(100.5, np.eye(4))
    vision.judge_one_image()  # 0.5 s later: must count from scratch

    assert not facts.snapshot().is_face_in_view


def test_the_robot_goes_to_sleep_even_if_a_tick_fails(settings):
    class BrokenRobot(FakeRobot):
        def get_current_head_pose(self):
            raise RuntimeError("motor read failed")

    robot = BrokenRobot()
    control = ControlLoop(FaceFollower(settings), Motion(settings), TrackingFacts(), PoseHistory())
    control.SETTLE_AFTER_WAKE_UP_S = 0.0
    with pytest.raises(RuntimeError):
        control.run(robot, threading.Event(), threading.Event())
    assert robot.calls[-2:] == ["goto_sleep", "disable_motors"]
