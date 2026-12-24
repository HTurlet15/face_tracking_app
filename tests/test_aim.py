import numpy as np
import pytest

from face_tracking_app.aim import FaceFollower, HeadAim
from face_tracking_app.tracker import TrackingSnapshot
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


def test_it_looks_a_little_below_the_face(settings):
    look_at = HeadAim(settings).start(track_at(20.0))
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(20.0)
    assert np.degrees(look_at.pitch_world_rad) == pytest.approx(10.0)
    assert look_at.duration_s == settings.get().turn_duration_s


def test_it_stays_while_the_face_moves_less_than_its_jitter(settings):
    aim = HeadAim(settings)
    aim.start(track_at(20.0))
    assert aim.follow(track_at(21.0, at=0.1), last_image_at=0.1, now=0.1) is None


def test_it_re_aims_once_the_face_moved_past_the_threshold(settings):
    aim = HeadAim(settings)
    aim.start(track_at(20.0))
    look_at = aim.follow(track_at(25.0, at=0.1), last_image_at=0.1, now=0.1)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(25.0)
    assert look_at.duration_s == settings.get().follow_turn_duration_s


def test_a_face_still_seen_does_not_coast_however_old_its_track(settings):
    aim = HeadAim(settings)
    aim.start(track_at(0.0))
    # The last image had the face: its track's age is only the time to find it.
    assert aim.follow(track_at(0.0, speed_left_m_s=1.0), last_image_at=0.0, now=1.0) is None


def test_a_face_unseen_for_a_moment_is_looked_for_along_its_path(settings):
    aim = HeadAim(settings)
    aim.start(track_at(0.0))
    look_at = aim.follow(track_at(0.0, speed_left_m_s=0.4), last_image_at=0.4, now=0.4)
    # 0.4 m/s for 0.4 s, 1 m away: about 22° to the left.
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(np.degrees(np.arctan(0.16)), abs=0.5)


def test_coasting_never_goes_farther_than_its_cap(settings):
    aim = HeadAim(settings)
    aim.start(track_at(0.0))
    look_at = aim.follow(track_at(0.0, speed_left_m_s=10.0), last_image_at=2.0, now=2.0)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(settings.get().coast_max_deg)


def test_letting_go_brings_the_head_over_the_body_level(settings):
    look_at = HeadAim(settings).back_over_body(np.deg2rad(40))
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(40.0)
    assert look_at.pitch_world_rad == 0.0


def test_settings_are_read_live(settings):
    aim = HeadAim(settings)
    settings.update({"look_below_face_deg": 15})
    assert np.degrees(aim.start(track_at(0.0)).pitch_world_rad) == pytest.approx(15.0)


# --- FaceFollower ---


def in_view(track, appeared_at=0.0, last_image_at=None):
    return TrackingSnapshot(
        is_face_in_view=True,
        last_face_appeared_at=appeared_at,
        last_face_track=track,
        last_image_at=last_image_at if last_image_at is not None else track.perceived_at,
    )


def test_nothing_to_follow_nothing_proposed(settings):
    assert FaceFollower(settings).tick(TrackingSnapshot(), 0.0, 0.0) is None


def test_a_face_that_appears_is_looked_at_then_followed_then_let_go(settings):
    follower = FaceFollower(settings)

    start = follower.tick(in_view(track_at(20.0)), 0.0, 0.0)
    assert np.degrees(start.yaw_world_rad) == pytest.approx(20.0)
    assert follower.is_following

    assert follower.tick(in_view(track_at(20.5, at=0.1)), 0.0, 0.1) is None
    moved = follower.tick(in_view(track_at(30.0, at=0.2)), 0.0, 0.2)
    assert np.degrees(moved.yaw_world_rad) == pytest.approx(30.0)

    lost = TrackingSnapshot(
        is_face_in_view=False, last_face_appeared_at=0.0, last_face_track=track_at(30.0, at=0.2)
    )
    let_go = follower.tick(lost, np.deg2rad(5), 2.0)
    assert np.degrees(let_go.yaw_world_rad) == pytest.approx(5.0)
    assert not follower.is_following
    assert follower.tick(lost, 0.0, 2.1) is None


def test_it_follows_for_as_long_as_the_face_is_in_view(settings):
    follower = FaceFollower(settings)
    follower.tick(in_view(track_at(0.0)), 0.0, 0.0)
    # A minute later, the same face still in view: still followed (no attention cap).
    look_at = follower.tick(in_view(track_at(15.0, at=60.0)), 0.0, 60.0)
    assert np.degrees(look_at.yaw_world_rad) == pytest.approx(15.0)


def test_a_new_face_is_looked_at_anew(settings):
    follower = FaceFollower(settings)
    follower.tick(in_view(track_at(0.0)), 0.0, 0.0)
    look_at = follower.tick(in_view(track_at(-20.0, at=5.0), appeared_at=5.0), 0.0, 5.0)
    assert look_at.duration_s == settings.get().turn_duration_s
