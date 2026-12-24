"""The tracker, fed with 5 images a second."""

import numpy as np
import pytest

from face_tracking_app.frames import yaw_rotation
from face_tracking_app.tracker import (
    FaceFilter,
    FacePresence,
    FaceTrack,
    FaceTracker,
    TrackingFacts,
    nose_world_m,
)
from face_tracking_app.tracking.detect import ImageBox
from face_tracking_app.tracking.search import FacesInImage
from tests.conftest import CAMERA, face_at

FRAME_PERIOD_S = 0.2
STRAIGHT_AHEAD = np.eye(4)


def nose_at(y_m: float) -> tuple[float, float, float]:
    """A face 1 m ahead, y_m to the left."""
    return (1.0, y_m, 0.0)


# --- FaceFilter ---


def see(face_filter, nose, at):
    return face_filter.update(nose, face_filter.predicted_position_world_m_at(at), at)


def follow(face_filter, ys_m, start_s=0.0) -> FaceTrack:
    for i, y_m in enumerate(ys_m):
        tracked = see(face_filter, nose_at(y_m), start_s + i * FRAME_PERIOD_S)
    return tracked


def test_the_first_face_is_taken_as_seen_and_still(settings):
    tracked = follow(FaceFilter(settings), [0.2])
    assert tracked.position_world_m == nose_at(0.2)
    assert tracked.velocity_world_m_s == (0.0, 0.0, 0.0)


def test_a_face_moving_steadily_is_tracked_with_its_speed(settings):
    walking_m = [0.04 * i for i in range(30)]  # 0.2 m/s
    tracked = follow(FaceFilter(settings), walking_m)
    assert tracked.velocity_world_m_s[1] == pytest.approx(0.2, abs=0.01)
    assert tracked.position_world_m[1] == pytest.approx(walking_m[-1], abs=0.01)


def test_a_jittering_face_is_tracked_steadier_than_seen(settings):
    face_filter = FaceFilter(settings)
    tracked_m = [
        see(
            face_filter, nose_at(0.2 + (0.01 if i % 2 else -0.01)), i * FRAME_PERIOD_S
        ).position_world_m[1]
        for i in range(20)
    ]
    assert max(tracked_m[10:]) - min(tracked_m[10:]) < 0.02


def test_one_face_far_from_the_prediction_is_skipped_twice_starts_over(settings):
    face_filter = FaceFilter(settings)
    follow(face_filter, [0.2] * 5)
    far_m = 0.2 + 2 * settings.get().max_jump_m

    assert see(face_filter, nose_at(far_m), 1.0).position_world_m[1] == pytest.approx(0.2)
    assert see(face_filter, nose_at(far_m), 1.2).position_world_m == nose_at(far_m)


def test_the_same_image_twice_teaches_nothing(settings):
    face_filter = FaceFilter(settings)
    first = see(face_filter, nose_at(0.0), 1.0)
    assert see(face_filter, nose_at(0.05), 1.0) == first


def test_the_gate_is_read_live(settings):
    face_filter = FaceFilter(settings)
    follow(face_filter, [0.2] * 5)
    settings.update({"max_jump_m": 2.0})
    tracked = see(face_filter, nose_at(1.0), 1.0)
    assert tracked.position_world_m[1] > 0.2  # corrected, not skipped


# --- FaceTracker ---


def test_until_confirmed_it_takes_the_nearest_face(settings):
    tracker = FaceTracker(settings)
    tracker.track([nose_at(0.0)], 0.0, is_confirmed=False)
    track = tracker.track([nose_at(-0.2), nose_at(0.0)], 0.2, is_confirmed=False)
    assert track.position_world_m[1] == pytest.approx(-0.1)


def test_once_confirmed_another_face_is_not_it(settings):
    tracker = FaceTracker(settings)
    tracker.track([nose_at(0.0)], 0.0, is_confirmed=False)
    assert tracker.track([nose_at(-0.8)], 0.2, is_confirmed=True) is None


def test_once_confirmed_it_takes_the_face_nearest_its_prediction(settings):
    tracker = FaceTracker(settings)
    tracker.track([nose_at(0.0)], 0.0, is_confirmed=False)
    track = tracker.track([nose_at(-0.2), nose_at(0.0)], 0.2, is_confirmed=True)
    assert track.position_world_m[1] == pytest.approx(0.0)


# --- FacePresence ---

NEAR = face_at(1.0)
NEAR_MOVED = face_at(1.0, nose_x_px=200.0)  # 16° from NEAR: still the same face
NEARER = face_at(0.6, nose_x_px=80.0)


def image(t, *faces) -> FacesInImage:
    return FacesInImage(perceived_at=t, small_image=CAMERA, roi=ImageBox.whole(CAMERA), faces=faces)


def show(presence, start_s, duration_s, *faces, T_world_head=STRAIGHT_AHEAD) -> float:
    t = start_s
    while t < start_s + duration_s - 1e-9:
        presence.update(image(t, *faces), T_world_head)
        t = round(t + FRAME_PERIOD_S, 6)
    return t


@pytest.fixture
def presence(settings):
    facts = TrackingFacts()
    return FacePresence(facts, settings), facts


def test_a_face_glimpsed_does_not_appear(presence):
    presence, facts = presence
    show(presence, 0.0, 0.2, NEAR)
    show(presence, 0.2, 2.0)
    assert not facts.snapshot().is_face_in_view


def test_a_face_that_stays_appears_since_it_was_first_seen(presence):
    presence, facts = presence
    show(presence, 10.0, 1.0, NEAR)
    snapshot = facts.snapshot()
    assert snapshot.is_face_in_view
    assert snapshot.last_face_appeared_at == 10.0
    assert snapshot.last_face_track.distance_m == pytest.approx(1.0, abs=0.1)


def test_a_face_missed_briefly_stays_in_view(presence):
    presence, facts = presence
    t = show(presence, 0.0, 1.0, NEAR)
    t = show(presence, t, 0.6)
    show(presence, t, 0.4, NEAR_MOVED)
    assert facts.snapshot().is_face_in_view
    assert facts.snapshot().last_face_loss_confirmed_at is None


def test_a_face_gone_for_long_is_lost(presence):
    presence, facts = presence
    t = show(presence, 0.0, 1.0, NEAR)
    show(presence, t, 2.0)
    snapshot = facts.snapshot()
    assert not snapshot.is_face_in_view
    assert snapshot.last_face_loss_confirmed_at == pytest.approx(t + 1.0)
    assert snapshot.last_face_track is not None


def test_a_nearer_face_does_not_steal_the_face_in_view(presence):
    presence, facts = presence
    t = show(presence, 0.0, 1.0, NEAR)
    show(presence, t, 1.0, NEARER, NEAR)
    assert facts.snapshot().last_face_track.distance_m == pytest.approx(1.0, abs=0.1)


def test_too_far_a_face_is_ignored(presence, settings):
    presence, facts = presence
    show(presence, 0.0, 1.0, face_at(settings.get().max_face_distance_m + 0.5))
    assert not facts.snapshot().is_face_in_view


def test_a_face_scoring_low_appears_only_once_scored_high(presence):
    presence, facts = presence
    show(presence, 0.0, 1.0, face_at(1.0, score=0.5))
    assert not facts.snapshot().is_face_in_view
    t = show(presence, 1.0, 1.0, face_at(1.0, score=0.7))
    assert facts.snapshot().is_face_in_view
    show(presence, t, 1.5, face_at(1.0, score=0.4))  # half hidden: kept
    assert facts.snapshot().is_face_in_view


def test_a_still_face_stays_still_in_the_world_while_the_head_turns(settings):
    # The same face, seen with the head turned 20° left, lands 20° right in
    # the image: placed with the head pose, it is in the same place.
    turned = yaw_rotation(np.deg2rad(20))
    straight = nose_world_m(NEAR, image(0.0, NEAR), STRAIGHT_AHEAD)
    shifted = face_at(1.0, nose_x_px=160 + 140 * np.tan(np.deg2rad(20)))
    seen_turned = nose_world_m(shifted, image(0.0, shifted), turned)
    # Shifting right in the image cancels turning left.
    assert np.degrees(np.arctan2(seen_turned[1], seen_turned[0])) == pytest.approx(
        np.degrees(np.arctan2(straight[1], straight[0])), abs=2.0
    )


def test_forget_takes_the_face_out_of_view(presence):
    presence, facts = presence
    show(presence, 0.0, 1.0, NEAR)
    presence.forget()
    assert not facts.snapshot().is_face_in_view
    assert not presence.is_in_view
