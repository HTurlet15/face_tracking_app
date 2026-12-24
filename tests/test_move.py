"""6. Move: where to look, and the turn itself."""

import numpy as np
import pytest

from face_tracking_app.tracking.move import NEUTRAL_HEAD_POSE, HeadAim, LookAt, Motion, Turn
from face_tracking_app.tracking.predict_correct import FaceTrack


def track_at(yaw_deg: float, at: float = 0.0, speed_left_m_s: float = 0.0, z_m: float = 0.0):
    """A face 1 m away, yaw_deg to the left, seen at `at`."""
    yaw_rad = np.deg2rad(yaw_deg)
    return FaceTrack(
        perceived_at=at,
        position_world_m=(float(np.cos(yaw_rad)), float(np.sin(yaw_rad)), z_m),
        velocity_world_m_s=(0.0, speed_left_m_s, 0.0),
    )


# --- HeadAim ---


def test_it_looks_a_little_below_the_face():
    aim = HeadAim()
    look_at = aim.start(track_at(20.0))
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(20.0)
    assert np.degrees(look_at.pitch_world_rad) == pytest.approx(10.0)
    assert look_at.duration_s == aim.turn_duration_s


def test_it_stays_while_the_face_moves_less_than_its_jitter():
    aim = HeadAim()
    aim.start(track_at(20.0))
    assert aim.follow(track_at(21.0, at=0.1), last_image_at=0.1, now=0.1) is None


def test_it_re_aims_once_the_face_moved_past_the_threshold():
    aim = HeadAim()
    aim.start(track_at(20.0))
    look_at = aim.follow(track_at(25.0, at=0.1), last_image_at=0.1, now=0.1)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(25.0)
    assert look_at.duration_s == aim.follow_turn_duration_s


def test_a_face_still_seen_does_not_coast_however_old_its_track():
    aim = HeadAim()
    aim.start(track_at(0.0))
    # The last image had the face: its track's age is only the time to find it.
    assert aim.follow(track_at(0.0, speed_left_m_s=1.0), last_image_at=0.0, now=1.0) is None


def test_a_face_unseen_for_a_moment_is_looked_for_along_its_path():
    aim = HeadAim()
    aim.start(track_at(0.0))
    look_at = aim.follow(track_at(0.0, speed_left_m_s=0.4), last_image_at=0.4, now=0.4)
    # 0.4 m/s for 0.4 s, 1 m away: about 22° to the left.
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(np.degrees(np.arctan(0.16)), abs=0.5)


def test_coasting_never_goes_farther_than_its_cap():
    aim = HeadAim()
    aim.start(track_at(0.0))
    look_at = aim.follow(track_at(0.0, speed_left_m_s=10.0), last_image_at=2.0, now=2.0)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(aim.coast_max_deg)


def test_letting_go_brings_the_head_over_the_body_level():
    look_at = HeadAim().back_over_body(np.deg2rad(40))
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(40.0)
    assert look_at.pitch_world_rad == 0.0


def test_its_values_can_change_between_orders():
    aim = HeadAim()
    aim.look_below_face_deg = 15
    assert np.degrees(aim.start(track_at(0.0)).pitch_world_rad) == pytest.approx(15.0)


# --- Motion ---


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


def test_with_nothing_to_look_at_the_head_holds_neutral():
    command = Motion().tick(0.0, None)
    assert command.T_world_head == pytest.approx(NEUTRAL_HEAD_POSE)
    assert command.body_yaw_world_rad == 0.0


def test_the_head_turns_smoothly_toward_where_it_looks():
    motion = Motion()
    motion.tick(0.0, LookAt(np.deg2rad(20), 0.0, 1.0))
    halfway = yaw_deg_of(motion.tick(0.5, None).T_world_head)
    arrived = yaw_deg_of(motion.tick(1.0, None).T_world_head)
    assert 5.0 < halfway < 15.0
    assert arrived == pytest.approx(20.0)


def test_a_glance_turns_the_head_alone():
    motion = Motion()
    motion.tick(0.0, LookAt(np.deg2rad(20), 0.0, 1.0))
    assert motion.tick(2.0, None).body_yaw_world_rad == 0.0


def test_a_far_turn_brings_the_body_along_slower():
    motion = Motion()
    motion.tick(0.0, LookAt(np.deg2rad(50), 0.0, 1.0))
    at_one_s = motion.tick(1.0, None)
    assert 0.0 < np.degrees(at_one_s.body_yaw_world_rad) < 50.0  # the head leads
    assert np.degrees(motion.tick(1.5, None).body_yaw_world_rad) == pytest.approx(50.0)
