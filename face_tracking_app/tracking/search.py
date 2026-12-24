"""3. Search: look faster by looking at less.

Once a face is followed, there is no need to search the whole image: it is
searched for in a small square around where it was last seen. If it isn't
there, the whole image is searched again (plan B).

Three images, three kinds of pixels
-----------------------------------
Keeping them apart is the key to reading this file (numbers for a
1280 x 720 camera, with the default values):

1. **The full image**: what the camera gives, 1280 x 720.
2. **The small image**: one pixel in 4 each way, 320 x 180 (detect.shrink).
   Every position here is in *its* pixels.
3. **The crop**: the square around the face, copied from the *full* image,
   so it is sharper than the small image.

Example: a face 1 m away is about 33 pixels wide in the small image.

- search_square() decides *where* to look: a square 2.5 face widths wide
  (82 pixels) around where the face was last seen, in small-image pixels.
  It is only a rectangle: no pixel is copied.
- crop() then *copies* those pixels from the full image: the same square is
  82 x 4 = 328 camera pixels wide there. It keeps one pixel in 2, so the crop
  is about 164 pixels wide: twice as sharp as the small image, and still fast
  to search.
- detect.detect_faces() brings each face found in the crop back to
  small-image pixels.

No prediction is needed: between two images, a face moves much less than
the square (at 1 m, 2 to 8 cm against 20 cm on each side).

find_faces() runs this chapter and the first one (1. Detect) on one image.
Needs numpy, place.py (to see where the face is from the camera) and detect.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from face_tracking_app.tracking.detect import (
    FaceDetection,
    FaceFinder,
    ImageBox,
    SmallImage,
    detect_faces,
    shrink,
)
from face_tracking_app.tracking.place import AVERAGE_FACE_WIDTH_M, camera_to_image, world_to_camera

# A face nearer than this to the camera, or behind it, can't be drawn in the
# image: the whole image is searched instead.
MIN_DEPTH_M = 0.1


@dataclass(frozen=True)
class FacesInImage:
    """What one image showed: the faces in it, and how to read their pixels.

    Attributes:
        perceived_at: When the camera took the image (time.monotonic()).
        small_image: The small image's size and focal length.
        roi: The region searched ("region of interest"): the square around the
            face followed, or the whole small image.
        faces: Every face found, widest (nearest) first.
    """

    perceived_at: float
    small_image: SmallImage
    roi: ImageBox
    faces: tuple[FaceDetection, ...]


def last_seen_from_camera(
    face_world_m: tuple[float, float, float] | None, T_world_head: np.ndarray | None
) -> np.ndarray | None:
    """Return where the face was last seen, from the camera of this image; None if unknown.

    None if no face is followed, if the head pose isn't known, or if the face
    would be behind the camera.

    Args:
        face_world_m: Where the face was last seen, in the world frame.
        T_world_head: The head pose measured when this image was taken.
    """
    if face_world_m is None or T_world_head is None:
        return None
    face_camera_m = world_to_camera(face_world_m, T_world_head)
    if face_camera_m[2] < MIN_DEPTH_M:
        return None
    return face_camera_m


def search_square(
    face_camera_m: np.ndarray | None,
    small_image: SmallImage,
    square_face_widths: float,
    min_square_px: int,
) -> ImageBox:
    """Return where to look: a square around the face, else the whole small image.

    The square is square_face_widths face widths wide, so it scales with the
    face's distance; never smaller than min_square_px, never bigger than the
    image. Near an edge, it slides back inside the image rather than getting
    smaller.
    """
    if face_camera_m is None:
        return ImageBox.whole(small_image)
    x_px, y_px = camera_to_image(
        face_camera_m, small_image.width_px, small_image.height_px, small_image.focal_px
    )
    face_width_px = small_image.focal_px * AVERAGE_FACE_WIDTH_M / face_camera_m[2]
    side_px = int(
        min(
            max(square_face_widths * face_width_px, min_square_px),
            small_image.width_px,
            small_image.height_px,
        )
    )
    left_px = int(np.clip(x_px - side_px / 2, 0, small_image.width_px - side_px))
    top_px = int(np.clip(y_px - side_px / 2, 0, small_image.height_px - side_px))
    return ImageBox(float(left_px), float(top_px), float(side_px), float(side_px))


def crop(
    full_image: np.ndarray, box: ImageBox, step: int, target_px: int
) -> tuple[np.ndarray, float]:
    """Copy a box's pixels from the full image, shrunk to about target_px wide.

    Args:
        full_image: The camera's full image, `step` times as wide as the small image.
        box: The box, in small-image pixels.
        step: How many full-image pixels make one small-image pixel.
        target_px: About how wide the crop should be, in its own pixels.

    Returns:
        The crop, and how many small-image pixels one crop pixel spans.
    """
    crop_step = max(1, int(box.width_px * step) // target_px)
    top, left = int(box.top_px) * step, int(box.left_px) * step
    bottom = top + int(box.height_px) * step
    right = left + int(box.width_px) * step
    pixels = np.ascontiguousarray(full_image[top:bottom:crop_step, left:right:crop_step])
    return pixels, crop_step / step


def find_faces(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    face_finder: FaceFinder,
    perceived_at: float,
    face_world_m: tuple[float, float, float] | None,
    T_world_head: np.ndarray | None,
    *,
    small_image_width_px: int,
    min_face_score: float,
    square_face_widths: float,
    min_square_px: int,
    square_target_width_px: int,
) -> FacesInImage:
    """Find the faces in one camera image: 3. Search, then 1. Detect.

    Args:
        image: The camera's full image, BGR.
        camera_matrix: The camera's 3x3 intrinsics, for that image's size.
        face_finder: The face finder (the SDK's YuNet model on the robot).
        perceived_at: When the camera took the image (time.monotonic()).
        face_world_m: Where the face followed was last seen, in the world
            frame; None when no face is followed.
        T_world_head: The head pose measured when the image was taken; None
            if not known: then the whole image is searched.
        small_image_width_px: About how wide the small image is.
        min_face_score: Faces scored below this are noise.
        square_face_widths: How many face widths wide the square is.
        min_square_px: The square is never smaller than this, in small-image pixels.
        square_target_width_px: About how wide the crop is, in its own pixels.
    """
    small_pixels, step, small_image = shrink(image, camera_matrix, small_image_width_px)
    whole = ImageBox.whole(small_image)

    # 3. Search: the square around where the face was last seen.
    face_camera_m = last_seen_from_camera(face_world_m, T_world_head)
    roi = search_square(face_camera_m, small_image, square_face_widths, min_square_px)

    # 1. Detect: the faces in the square, else in the whole image (plan B).
    faces: list[FaceDetection] = []
    if roi != whole:
        pixels, scale = crop(image, roi, step, square_target_width_px)
        faces = detect_faces(pixels, face_finder, min_face_score, (roi.left_px, roi.top_px), scale)
    if not faces:
        roi = whole
        faces = detect_faces(small_pixels, face_finder, min_face_score)
    return FacesInImage(
        perceived_at=perceived_at, small_image=small_image, roi=roi, faces=tuple(faces)
    )
