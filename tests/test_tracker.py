"""The app's tracker: chapters 2, 4 and 5 chained, fed with 5 images a second."""

import numpy as np
import pytest

from face_tracking_app.tracker import FaceTracker, TrackingFacts, nose_world_m
from face_tracking_app.tracking.detect import ImageBox
from face_tracking_app.tracking.move import yaw_rotation
from face_tracking_app.tracking.search import FacesInImage
from tests.conftest import CAMERA, face_at

FRAME_PERIOD_S = 0.2
STRAIGHT_AHEAD = np.eye(4)


# --- Images in, facts out ---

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
    return FaceTracker(facts, settings), facts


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


def test_its_settings_are_read_live(presence, settings):
    presence, facts = presence
    settings.update({"face_present_after_s": 0.0})
    show(presence, 0.0, 0.2, NEAR)
    assert facts.snapshot().is_face_in_view
