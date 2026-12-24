"""4. Associate: which face is mine, and is it there or gone?"""

from face_tracking_app.tracking.associate import FacePresence, pick_my_face


def nose_at(y_m: float) -> tuple[float, float, float]:
    """A face 1 m ahead, y_m to the left."""
    return (1.0, y_m, 0.0)


def test_before_a_face_is_mine_the_nearest_is_taken():
    assert pick_my_face([nose_at(-0.2), nose_at(0.0)], None, 20.0) == nose_at(-0.2)


def test_once_a_face_is_mine_another_face_elsewhere_is_not_it():
    assert pick_my_face([nose_at(-0.8)], nose_at(0.0), 20.0) is None


def test_once_a_face_is_mine_the_one_nearest_where_it_should_be_is_taken():
    assert pick_my_face([nose_at(-0.2), nose_at(0.0)], nose_at(0.0), 20.0) == nose_at(0.0)


def test_no_face_seen_is_no_face_mine():
    assert pick_my_face([], None, 20.0) is None


def test_a_face_appears_once_seen_long_enough_and_leaves_once_unseen_long_enough():
    presence = FacePresence(face_present_after_s=0.4, face_lost_after_s=1.0)
    assert presence.update(0.0, True) is None
    assert presence.update(0.4, True) == FacePresence.APPEARED
    assert presence.is_in_view and presence.first_seen_at == 0.0
    assert presence.update(0.6, False) is None  # missed briefly: still in view
    assert presence.update(1.6, False) == FacePresence.LOST
    assert not presence.is_in_view


def test_a_face_missed_before_it_appears_is_dropped():
    presence = FacePresence()
    presence.update(0.0, True)
    assert presence.update(0.2, False) == FacePresence.DROPPED
    assert presence.first_seen_at is None


def test_a_face_in_view_needs_a_lower_score_to_stay():
    presence = FacePresence(enter_score=0.6, stay_score=0.35, face_present_after_s=0.0)
    assert presence.min_score == 0.6
    presence.update(0.0, True)
    assert presence.min_score == 0.35
