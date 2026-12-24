"""The control loop's decision: look at a face that appears, follow it, let go once it is lost."""

import numpy as np
import pytest

from face_tracking_app.control_loop import ControlLoop
from face_tracking_app.tracker import TrackingFacts, TrackingSnapshot
from face_tracking_app.tracking.place import PoseHistory
from face_tracking_app.tracking.predict_correct import FaceTrack


def track_at(yaw_deg: float, at: float = 0.0):
    """A face 1 m away, yaw_deg to the left, seen at `at`."""
    yaw_rad = np.deg2rad(yaw_deg)
    return FaceTrack(
        perceived_at=at,
        position_world_m=(float(np.cos(yaw_rad)), float(np.sin(yaw_rad)), 0.0),
        velocity_world_m_s=(0.0, 0.0, 0.0),
    )


def in_view(track, appeared_at=0.0, last_image_at=None):
    return TrackingSnapshot(
        is_face_in_view=True,
        last_face_appeared_at=appeared_at,
        last_face_track=track,
        last_image_at=last_image_at if last_image_at is not None else track.perceived_at,
    )


def test_nothing_to_follow_nothing_proposed(settings):
    robot_loop = ControlLoop(settings, TrackingFacts(), PoseHistory())
    assert robot_loop.decide(TrackingSnapshot(), 0.0, 0.0) is None


def test_a_face_that_appears_is_looked_at_then_followed_then_let_go(settings):
    follower = ControlLoop(settings, TrackingFacts(), PoseHistory())

    start = follower.decide(in_view(track_at(20.0)), 0.0, 0.0)
    assert np.degrees(start.yaw_world_rad) == pytest.approx(20.0)
    assert follower.is_following

    assert follower.decide(in_view(track_at(20.5, at=0.1)), 0.0, 0.1) is None
    moved = follower.decide(in_view(track_at(30.0, at=0.2)), 0.0, 0.2)
    assert np.degrees(moved.yaw_world_rad) == pytest.approx(30.0)

    lost = TrackingSnapshot(
        is_face_in_view=False, last_face_appeared_at=0.0, last_face_track=track_at(30.0, at=0.2)
    )
    let_go = follower.decide(lost, np.deg2rad(5), 2.0)
    assert np.degrees(let_go.yaw_world_rad) == pytest.approx(5.0)
    assert not follower.is_following
    assert follower.decide(lost, 0.0, 2.1) is None


def test_it_follows_for_as_long_as_the_face_is_in_view(settings):
    follower = ControlLoop(settings, TrackingFacts(), PoseHistory())
    follower.decide(in_view(track_at(0.0)), 0.0, 0.0)
    # A minute later, the same face still in view: still followed (no attention cap).
    look_at = follower.decide(in_view(track_at(15.0, at=60.0)), 0.0, 60.0)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(15.0)


def test_a_new_face_is_looked_at_anew(settings):
    follower = ControlLoop(settings, TrackingFacts(), PoseHistory())
    follower.decide(in_view(track_at(0.0)), 0.0, 0.0)
    look_at = follower.decide(in_view(track_at(-20.0, at=5.0), appeared_at=5.0), 0.0, 5.0)
    assert look_at.duration_s == settings.get().turn_duration_s


def test_the_aim_reads_the_settings_live(settings):
    settings.update({"look_below_face_deg": 15})
    robot_loop = ControlLoop(settings, TrackingFacts(), PoseHistory())
    robot_loop._tune()
    look_at = robot_loop.decide(in_view(track_at(0.0)), 0.0, 0.0)
    assert np.degrees(look_at.pitch_world_rad) == pytest.approx(15.0)
