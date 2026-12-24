import numpy as np
import pytest

from face_tracking_app.tracking.move import yaw_rotation
from face_tracking_app.tracking.place import (
    AVERAGE_FACE_WIDTH_M,
    PoseHistory,
    camera_to_image,
    camera_to_world,
    direction_of,
    distance_from_width,
    face_position_m,
    image_to_camera,
    world_to_camera,
)


def test_twice_as_far_looks_half_as_wide():
    near_m = distance_from_width(40.0, 140.0)
    assert distance_from_width(20.0, 140.0) == pytest.approx(2 * near_m)


def test_a_pixel_and_back():
    point_camera_m = image_to_camera(200.0, 50.0, 1.5, 320, 180, 140.0)
    assert camera_to_image(point_camera_m, 320, 180, 140.0) == pytest.approx((200.0, 50.0))


def test_camera_to_world_and_back_with_the_head_turned():
    T_world_head = yaw_rotation(np.deg2rad(30))
    point_camera_m = np.array([0.1, -0.05, 1.2])
    point_world_m = camera_to_world(point_camera_m, T_world_head)
    assert world_to_camera(point_world_m, T_world_head) == pytest.approx(point_camera_m)


def test_left_and_below_are_positive():
    yaw_rad, pitch_rad = direction_of((1.0, 1.0, -1.0))
    assert np.degrees(yaw_rad) == pytest.approx(45.0)
    assert pitch_rad > 0


def test_a_face_in_the_image_center_is_straight_ahead_at_its_distance():
    width_px = 140.0 * AVERAGE_FACE_WIDTH_M / 1.0  # a face 1 m away
    nose_m = face_position_m((160, 90), width_px, (320, 180), 140.0, np.eye(4))
    yaw_rad, _ = direction_of(nose_m)
    assert abs(np.degrees(yaw_rad)) < 1.0
    assert np.linalg.norm(nose_m) == pytest.approx(1.0, abs=0.1)


def test_the_pose_of_an_instant_is_the_nearest_one_measured():
    poses = PoseHistory()
    assert poses.at(1.0) is None and poses.latest() is None
    poses.record(1.00, np.eye(4))
    poses.record(1.02, yaw_rotation(0.1))
    assert poses.at(1.015).at == 1.02
    assert poses.latest().at == 1.02
    assert poses.at(2.0) is None  # nothing within 0.1 s
