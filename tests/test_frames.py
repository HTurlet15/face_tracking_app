import numpy as np
import pytest

from face_tracking_app.frames import (
    camera_to_image,
    camera_to_world,
    direction_of,
    image_to_camera,
    world_to_camera,
    yaw_rotation,
)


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


def test_the_image_center_is_straight_ahead_of_the_neutral_head():
    nose_world_m = camera_to_world(image_to_camera(160, 90, 1.0, 320, 180, 140.0), np.eye(4))
    yaw_rad, _ = direction_of(nose_world_m)
    assert abs(np.degrees(yaw_rad)) < 1.0
