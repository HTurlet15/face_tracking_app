"""1. Detect: find the faces in an image.

The face finder is YuNet, a small face detection model that ships with the
Reachy Mini SDK. It is fast, but not fast enough for the camera's full image
(1280 x 720) five times a second. So the image is first shrunk to about 320
pixels wide, keeping one pixel in 4 each way (shrink), and the faces are
found there (detect_faces).

Every position here is in the pixels of that small image: (x to the right,
y downward), from its top-left corner. A face found in a crop of the image
(see search.py) is brought back to those same pixels, so all faces are
described alike.

Needs only numpy, and any face finder with a `detect(image)` method, like the
SDK's FaceDetector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class SmallImage:
    """The small image's size, and the camera's focal length in its pixels (a pinhole camera).

    Attributes:
        width_px: Width of the small image.
        height_px: Its height.
        focal_px: The focal length, in small-image pixels.
    """

    width_px: int
    height_px: int
    focal_px: float


@dataclass(frozen=True)
class ImageBox:
    """A rectangle in the small image, in its pixels: a face's box, or the region searched."""

    left_px: float
    top_px: float
    width_px: float
    height_px: float

    @classmethod
    def whole(cls, small_image: SmallImage) -> ImageBox:
        """Return a box covering the whole small image."""
        return cls(0.0, 0.0, float(small_image.width_px), float(small_image.height_px))


@dataclass(frozen=True)
class FaceDetection:
    """A face found in one image, in small-image pixels.

    Attributes:
        box: Its box.
        nose_image_px: Its nose, (x, y).
        score: How sure the face finder is that it is a face: 0 to 1.
    """

    box: ImageBox
    nose_image_px: tuple[float, float]
    score: float


class FaceFinder(Protocol):
    """Finds the faces in one image: the SDK's FaceDetector, or a stand-in in tests.

    Each face it returns has, in the pixels of the image it was given:
    `bbox` (left, top, width, height), `nose` (x, y) and `score` (0 to 1).
    """

    def detect(self, frame_bgr: np.ndarray) -> list[Any]:
        """Return every face found in a BGR image."""
        ...


def shrink(
    image: np.ndarray, camera_matrix: np.ndarray, small_width_px: int
) -> tuple[np.ndarray, int, SmallImage]:
    """Shrink the camera's image to about small_width_px wide, keeping one pixel in `step`.

    No pixel is blended: it only skips pixels, which is fast and good enough
    for a face finder.

    Args:
        image: The camera's full image, BGR.
        camera_matrix: The camera's 3x3 intrinsics, for that image's size.
        small_width_px: About how wide the small image should be.

    Returns:
        The small image's pixels, `step` (how many full-image pixels make one
        small-image pixel), and the small image's size and focal length.
    """
    full_width_px = image.shape[1]
    step = max(1, full_width_px // small_width_px)
    small_pixels = image[::step, ::step]
    height_px, width_px = small_pixels.shape[:2]
    small_image = SmallImage(
        width_px=width_px,
        height_px=height_px,
        focal_px=float(camera_matrix[0, 0]) * width_px / full_width_px,
    )
    return small_pixels, step, small_image


def detect_faces(
    pixels: np.ndarray,
    face_finder: FaceFinder,
    min_score: float,
    offset_px: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
) -> list[FaceDetection]:
    """Return the faces in an image, widest (nearest) first, in small-image pixels.

    Args:
        pixels: The image to search: the small image, or a crop of the full image.
        face_finder: The face finder.
        min_score: Faces scored below this are noise, and dropped.
        offset_px: Where `pixels` starts in the small image: (0, 0) for the
            small image itself, a crop's top-left corner for a crop.
        scale: How many small-image pixels one pixel of `pixels` spans: 1 for
            the small image itself, less for a sharper crop.
    """
    left_px, top_px = offset_px
    faces = [
        FaceDetection(
            box=ImageBox(
                left_px + float(face.bbox[0]) * scale,
                top_px + float(face.bbox[1]) * scale,
                float(face.bbox[2]) * scale,
                float(face.bbox[3]) * scale,
            ),
            nose_image_px=(
                left_px + float(face.nose[0]) * scale,
                top_px + float(face.nose[1]) * scale,
            ),
            score=float(face.score),
        )
        for face in face_finder.detect(pixels)
        if face.score >= min_score
    ]
    return sorted(faces, key=lambda face: face.box.width_px, reverse=True)
