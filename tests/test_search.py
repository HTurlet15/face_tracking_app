import numpy as np
import pytest

from face_tracking_app.tracking import search as search_module
from face_tracking_app.tracking.detect import ImageBox
from face_tracking_app.tracking.place import camera_to_world, image_to_camera
from tests.conftest import FakeCamera, ScriptedFinder, found_face

IMAGE = FakeCamera().get_frame()  # 1280 x 720: the small image is 320 x 180, one pixel in 4
K = FakeCamera().K
STRAIGHT_AHEAD = np.eye(4)


def search(finder, settings, tracked_face_world_m=None):
    tuning = settings.get()
    return search_module.find_faces(
        IMAGE,
        K,
        finder,
        1.0,
        tracked_face_world_m,
        STRAIGHT_AHEAD,
        small_image_width_px=tuning.small_image_width_px,
        min_face_score=tuning.min_face_score,
        square_face_widths=tuning.square_face_widths,
        min_square_px=tuning.min_square_px,
        square_target_width_px=tuning.square_target_width_px,
    )


def test_with_no_face_tracked_it_searches_the_whole_shrunk_image(settings):
    finder = ScriptedFinder([found_face(160, 90, 27)])

    faces = search(finder, settings)

    assert finder.image_shapes == [(180, 320, 3)]
    assert faces.roi == ImageBox(0, 0, 320, 180)
    assert faces.small_image.focal_px == pytest.approx(140.0)
    assert faces.faces[0].nose_image_px == (160.0, 90.0)


def test_with_a_face_tracked_it_searches_a_sharper_crop_around_it(settings):
    face_world_m = camera_to_world(image_to_camera(200, 60, 1.0, 320, 180, 140.0), STRAIGHT_AHEAD)
    # In the crop: its center, at the crop's own scale.
    finder = ScriptedFinder([found_face(50, 50, 50)])

    faces = search(finder, settings, tuple(face_world_m))

    assert faces.roi != ImageBox(0, 0, 320, 180)
    assert faces.roi.width_px == faces.roi.height_px  # a square
    crop_shape = finder.image_shapes[0]
    assert crop_shape[1] > faces.roi.width_px  # sharper than the small image
    # The face found in the crop is placed back in the small image, near where it was tracked.
    nose_x_px, nose_y_px = faces.faces[0].nose_image_px
    assert faces.roi.left_px <= nose_x_px <= faces.roi.left_px + faces.roi.width_px
    assert faces.roi.top_px <= nose_y_px <= faces.roi.top_px + faces.roi.height_px


def test_a_crop_with_no_face_falls_back_to_the_whole_image(settings):
    face_world_m = camera_to_world(image_to_camera(200, 60, 1.0, 320, 180, 140.0), STRAIGHT_AHEAD)
    finder = ScriptedFinder([])

    faces = search(finder, settings, tuple(face_world_m))

    assert len(finder.image_shapes) == 2
    assert finder.image_shapes[1] == (180, 320, 3)
    assert faces.roi == ImageBox(0, 0, 320, 180)


def test_faces_below_the_minimum_score_are_noise(settings):
    finder = ScriptedFinder(
        [found_face(100, 90, 20, score=0.2), found_face(200, 90, 30, score=0.8)]
    )

    faces = search(finder, settings)

    assert [face.score for face in faces.faces] == [0.8]


def test_faces_come_nearest_first(settings):
    finder = ScriptedFinder([found_face(100, 90, 20), found_face(200, 90, 40)])

    faces = search(finder, settings)

    assert [face.box.width_px for face in faces.faces] == [40.0, 20.0]


def test_a_face_behind_the_camera_is_searched_for_in_the_whole_image(settings):
    finder = ScriptedFinder([])
    search(finder, settings, (-1.0, 0.0, 0.0))
    assert finder.image_shapes == [(180, 320, 3)]


class GeometricFinder:
    """Sees one face at a fixed place of the small image, and answers in the pixels of
    whatever image it gets: the whole shrunk image, or a crop (found by its size)."""

    def __init__(self, nose_px, width_px, roi_holder):
        self.nose_px, self.width_px, self.roi_holder = nose_px, width_px, roi_holder

    def detect(self, frame_bgr):
        height_px, width_px = frame_bgr.shape[:2]
        if width_px == 320:  # the whole small image
            return [found_face(*self.nose_px, self.width_px)]
        roi = self.roi_holder["roi"]  # a crop: its pixels are roi.width_px / width_px apart
        scale = roi.width_px / width_px
        return [
            found_face(
                (self.nose_px[0] - roi.left_px) / scale,
                (self.nose_px[1] - roi.top_px) / scale,
                self.width_px / scale,
            )
        ]


def test_a_face_found_in_the_crop_lands_where_the_whole_image_puts_it(settings, monkeypatch):
    nose_px, face_width_px = (200.0, 60.0), 27.3
    face_world_m = camera_to_world(image_to_camera(*nose_px, 1.0, 320, 180, 140.0), STRAIGHT_AHEAD)
    roi_holder = {}
    original_search = search_module.search_square

    def remember_roi(*args):
        roi_holder["roi"] = original_search(*args)
        return roi_holder["roi"]

    monkeypatch.setattr(search_module, "search_square", remember_roi)
    finder = GeometricFinder(nose_px, face_width_px, roi_holder)

    whole = search(finder, settings).faces[0]
    cropped = search(finder, settings, tuple(face_world_m))

    assert cropped.roi != ImageBox(0, 0, 320, 180)
    assert cropped.faces[0].nose_image_px == pytest.approx(whole.nose_image_px, abs=0.5)
    assert cropped.faces[0].box.width_px == pytest.approx(whole.box.width_px, rel=0.05)
