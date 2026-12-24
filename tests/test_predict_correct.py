"""5. Predict and correct: the alpha-beta filter, fed with 5 images a second."""

import pytest

from face_tracking_app.tracking.predict_correct import AlphaBetaFilter, FaceTrack

FRAME_PERIOD_S = 0.2


def nose_at(y_m: float) -> tuple[float, float, float]:
    """A face 1 m ahead, y_m to the left."""
    return (1.0, y_m, 0.0)


def follow(face_filter, ys_m, start_s=0.0) -> FaceTrack:
    for i, y_m in enumerate(ys_m):
        tracked = face_filter.update(nose_at(y_m), start_s + i * FRAME_PERIOD_S)
    return tracked


def test_the_first_face_is_taken_as_seen_and_still():
    tracked = follow(AlphaBetaFilter(), [0.2])
    assert tracked.position_world_m == nose_at(0.2)
    assert tracked.velocity_world_m_s == (0.0, 0.0, 0.0)


def test_a_face_moving_steadily_is_tracked_with_its_speed():
    walking_m = [0.04 * i for i in range(30)]  # 0.2 m/s
    tracked = follow(AlphaBetaFilter(), walking_m)
    assert tracked.velocity_world_m_s[1] == pytest.approx(0.2, abs=0.01)
    assert tracked.position_world_m[1] == pytest.approx(walking_m[-1], abs=0.01)


def test_a_jittering_face_is_tracked_steadier_than_seen():
    face_filter = AlphaBetaFilter()
    tracked_m = [
        face_filter.update(
            nose_at(0.2 + (0.01 if i % 2 else -0.01)), i * FRAME_PERIOD_S
        ).position_world_m[1]
        for i in range(20)
    ]
    assert max(tracked_m[10:]) - min(tracked_m[10:]) < 0.02


def test_one_face_far_from_the_prediction_is_skipped_twice_starts_over():
    face_filter = AlphaBetaFilter()
    follow(face_filter, [0.2] * 5)
    far_m = 0.2 + 2 * face_filter.max_jump_m

    assert face_filter.update(nose_at(far_m), 1.0).position_world_m[1] == pytest.approx(0.2)
    assert face_filter.update(nose_at(far_m), 1.2).position_world_m == nose_at(far_m)


def test_the_same_image_twice_teaches_nothing():
    face_filter = AlphaBetaFilter()
    first = face_filter.update(nose_at(0.0), 1.0)
    assert face_filter.update(nose_at(0.05), 1.0) == first


def test_its_values_can_change_between_images():
    face_filter = AlphaBetaFilter()
    follow(face_filter, [0.2] * 5)
    face_filter.max_jump_m = 2.0
    assert face_filter.update(nose_at(1.0), 1.0).position_world_m[1] > 0.2  # corrected


def test_it_predicts_along_the_speed():
    face_filter = AlphaBetaFilter()
    assert face_filter.predict(0.0) is None
    follow(face_filter, [0.04 * i for i in range(30)])
    last_s = 29 * FRAME_PERIOD_S
    assert face_filter.predict(last_s + 1.0)[1] == pytest.approx(0.04 * 29 + 0.2, abs=0.02)
