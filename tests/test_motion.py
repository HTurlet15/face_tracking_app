import numpy as np
import pytest

from face_tracking_app.aim import LookAt
from face_tracking_app.motion import NEUTRAL_HEAD_POSE, Motion, Turn


def test_a_turn_starts_and_ends_still():
    turn = Turn(from_rad=0.0, to_rad=1.0, started_at=0.0, duration_s=1.0)
    assert turn.angle_at(0.0) == 0.0
    assert turn.speed_at(0.0) == 0.0
    assert turn.angle_at(1.0) == pytest.approx(1.0)
    assert turn.speed_at(1.0) == pytest.approx(0.0)
    assert turn.angle_at(0.5) == pytest.approx(0.5)


def test_a_turn_started_moving_keeps_its_speed_and_still_arrives_still():
    turn = Turn(from_rad=0.0, to_rad=0.0, started_at=0.0, duration_s=1.0, from_speed_rad_s=2.0)
    assert turn.speed_at(0.0) == pytest.approx(2.0)
    assert turn.angle_at(1.0) == pytest.approx(0.0)
    assert turn.speed_at(1.0) == pytest.approx(0.0, abs=1e-9)


def test_a_zero_duration_turn_is_there_at_once():
    assert Turn(from_rad=0.0, to_rad=1.0, started_at=0.0, duration_s=0.0).angle_at(0.0) == 1.0


def yaw_deg_of(pose) -> float:
    return float(np.degrees(np.arctan2(pose[1, 0], pose[0, 0])))


def test_with_nothing_to_look_at_the_head_holds_neutral(settings):
    command = Motion(settings).tick(0.0, None)
    assert command.T_world_head == pytest.approx(NEUTRAL_HEAD_POSE)
    assert command.body_yaw_world_rad == 0.0


def test_the_head_turns_smoothly_toward_where_it_looks(settings):
    motion = Motion(settings)
    motion.tick(0.0, LookAt(np.deg2rad(20), 0.0, 1.0))
    halfway = yaw_deg_of(motion.tick(0.5, None).T_world_head)
    arrived = yaw_deg_of(motion.tick(1.0, None).T_world_head)
    assert 5.0 < halfway < 15.0
    assert arrived == pytest.approx(20.0)


def test_a_glance_turns_the_head_alone(settings):
    motion = Motion(settings)
    motion.tick(0.0, LookAt(np.deg2rad(20), 0.0, 1.0))
    assert motion.tick(2.0, None).body_yaw_world_rad == 0.0


def test_a_far_turn_brings_the_body_along_slower(settings):
    motion = Motion(settings)
    motion.tick(0.0, LookAt(np.deg2rad(50), 0.0, 1.0))
    at_one_s = motion.tick(1.0, None)
    assert 0.0 < np.degrees(at_one_s.body_yaw_world_rad) < 50.0  # the head leads
    assert np.degrees(motion.tick(1.5, None).body_yaw_world_rad) == pytest.approx(50.0)
