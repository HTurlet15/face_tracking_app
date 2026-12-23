"""Vision: find the faces in one camera image, quickly.

Three images, three kinds of pixels
-----------------------------------
The code below juggles three images. Keeping them apart is the key to
reading it (numbers for a 1280 x 720 camera, with the default settings):

1. **The full image**: what the camera gives, 1280 x 720. Sharp, but too big
   to search 5 times a second.
2. **The small image**: the full image keeping one pixel in 4 each way
   (`step` = 4), 320 x 180. Every position in this module (`ImageBox`,
   `FaceDetection`) is in *its* pixels.
3. **The crop**: once a face is followed, only a square around it is
   searched, cut from the *full* image, so it is sharper than the small image.

Example: a face 1 m away is about 33 pixels wide in the small image.

- `ImageBox.centered_square()` decides *where* to look: the small square,
  2.5 face widths wide (82 pixels), around where the face was last seen, in
  small-image pixels. It is only a rectangle: no pixel is copied.
- `ImageBox.crop_from()` then *copies* those pixels from the full image: the
  same square is 82 x 4 = 328 camera pixels wide there. It keeps one pixel in
  2, so the crop is about 164 pixels wide: twice as sharp as the small image,
  and still fast to search. (A farther face makes a smaller square, which
  keeps every pixel.)
- `ImageBox.crop_to_image()` brings a point found in the crop back to
  small-image pixels, so every face is described in the same pixels.

The types, and how they fit
---------------------------
Read the file top to bottom: what comes out first, then who makes it, then
the small helpers.

    FaceSearch.faces_in(full image) returns one FacesInImage:
        FacesInImage
        ├── perceived_at        when the camera took the image
        ├── small_image         SmallImage: the small image's size and focal length
        ├── roi                 ImageBox: where it searched (region of interest)
        └── faces               FaceDetection, FaceDetection, ... (nearest first)
                                ├── box     ImageBox: the face's rectangle
                                ├── nose_image_px
                                └── score   how sure the face finder is (0 to 1)

    Inside, FaceSearch asks a FaceFinder (the SDK's YuNet model) for faces,
    gets SdkFace objects in the pixels of the image it was given (small image
    or crop), and turns each into a FaceDetection in small-image pixels.

Chapters
--------
The face tracking article has six chapters. This module holds two, those
that need only one image:

- **3. Search:** look faster by looking at less: the small square around
  where the face was last seen, or the whole image (plan B).
- **1. Detect:** find the faces there, with YuNet.

In the loop, Search comes before Detect. The next chapters (2. Place,
4. Associate, 5. Predict and correct) are in tracker.py, and 6. Move in
aim.py and motion.py.

Ported from Reachy Alive v1.4.0 (perception/vision/vision_sense.py and
vision_measurements.py), without its Sense and settings machinery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from face_tracking_app.frames import camera_to_image, world_to_camera
from face_tracking_app.settings import TrackingSettings

# The average width of a face, as the face finder boxes it. A face's distance
# is computed from it; checked against a tape measure from 0.5 to 2.5 m.
# Faces differ by about 20 % in width, so the distance can be off by as much.
# Known issue: the true average is about 0.161 m. 0.195 makes up for a focal
# length that SDK 1.16 reports too short (fixed in pollen-robotics/reachy_mini
# PR #1610): distances are right, but directions are about 20 % too large.
# Switch to 0.161 with the SDK version that has the fix (see the article,
# chapter 2).
AVERAGE_FACE_WIDTH_M = 0.195

# A face predicted nearer than this to the camera, or behind it, can't be
# drawn in the image: the whole image is searched instead.
MIN_PREDICTED_DEPTH_M = 0.1


# --- What comes out: the faces in one image ---------------------------------------------------


@dataclass(frozen=True)
class FacesInImage:
    """What one image showed: the faces in it, and how to read their pixels.

    Attributes:
        perceived_at: When the camera took the image (time.monotonic()).
        small_image: The small image's size and focal length.
        roi: The region searched ("region of interest"): the square around the
            face tracked, or the whole small image.
        faces: Every face found, widest (nearest) first.
    """

    perceived_at: float
    small_image: SmallImage
    roi: ImageBox
    faces: tuple[FaceDetection, ...]


@dataclass(frozen=True)
class FaceDetection:
    """A face found in one image, in small-image pixels.

    Points are (x to the right, y downward), from the image's top-left corner.

    Attributes:
        box: Its box.
        nose_image_px: Its nose.
        score: How sure the face finder is that it is a face: 0 to 1.
    """

    box: ImageBox
    nose_image_px: tuple[float, float]
    score: float


# --- Who makes it -----------------------------------------------------------------------------


class FaceSearch:
    """Finds the faces in one image: in a crop around the face tracked, else in the whole image."""

    def __init__(self, face_finder: FaceFinder) -> None:
        """Keep the face finder: the SDK's YuNet model on the robot, a stand-in in tests."""
        self._face_finder = face_finder

    def faces_in(
        self,
        image: np.ndarray,
        camera_matrix: np.ndarray,
        perceived_at: float,
        tracked_face_world_m: tuple[float, float, float] | None,
        T_world_head: np.ndarray | None,
        settings: TrackingSettings,
    ) -> FacesInImage:
        """Describe the faces in one image.

        First, shrink the full image into the small image (one pixel in `step`
        each way, about small_image_width_px wide). Then:

        3. Search: the small square around where the face was last seen, or
           the whole small image.
        1. Detect: the faces in that region, nearest first.

        Args:
            image: The camera's full image, BGR.
            camera_matrix: The camera's 3x3 intrinsics, for that image's size.
            perceived_at: When the camera took the image (time.monotonic()).
            tracked_face_world_m: Where the face tracked was last seen, in the
                world frame; None when no face is in view.
            T_world_head: The head pose measured when the image was taken;
                None if not known: then the whole image is searched.
            settings: The current tuning.
        """
        # First - Shrink
        full_width_px = image.shape[1]
        step = max(1, full_width_px // settings.small_image_width_px)
        small_pixels = image[::step, ::step]
        height_px, width_px = small_pixels.shape[:2]
        small_image = SmallImage(
            width_px=width_px,
            height_px=height_px,
            focal_px=float(camera_matrix[0, 0]) * width_px / full_width_px,
        )

        # 3. Search: where the face was last seen, and the square around it.
        face_camera_m = self._last_seen(tracked_face_world_m, T_world_head)
        roi = self._search(face_camera_m, small_image, settings)

        # 1. Detect: the faces in that region.
        faces, roi = self._detect(image, small_pixels, step, roi, small_image, settings)
        return FacesInImage(
            perceived_at=perceived_at,
            small_image=small_image,
            roi=roi,
            faces=tuple(sorted(faces, key=lambda face: face.box.width_px, reverse=True)),
        )

    @staticmethod
    def _last_seen(
        tracked_face_world_m: tuple[float, float, float] | None,
        T_world_head: np.ndarray | None,
    ) -> np.ndarray | None:
        """Return where the face tracked was last seen, in this image's camera frame, or None.

        No prediction is needed here: between two images, a face moves much
        less than the size of the square (at 1 m, 2 to 8 cm against 20 cm on
        each side). None if no face is tracked,
        if the head pose isn't known, or if the face would be behind the camera.
        """
        if tracked_face_world_m is None or T_world_head is None:
            return None
        face_camera_m = world_to_camera(tracked_face_world_m, T_world_head)
        if face_camera_m[2] < MIN_PREDICTED_DEPTH_M:
            return None
        return face_camera_m

    @staticmethod
    def _search(
        face_camera_m: np.ndarray | None, small_image: SmallImage, settings: TrackingSettings
    ) -> ImageBox:
        """Return where to look: a square around the face predicted, else the whole small image.

        The square is square_face_widths face widths wide (never smaller than
        min_square_px, never bigger than the image), so it scales with the
        face's distance.
        """
        if face_camera_m is None:
            return ImageBox.whole(small_image)
        x_px, y_px = camera_to_image(
            face_camera_m, small_image.width_px, small_image.height_px, small_image.focal_px
        )
        face_width_px = small_image.focal_px * AVERAGE_FACE_WIDTH_M / face_camera_m[2]
        side_px = int(
            min(
                max(settings.square_face_widths * face_width_px, settings.min_square_px),
                small_image.width_px,
                small_image.height_px,
            )
        )
        return ImageBox.centered_square(x_px, y_px, side_px, small_image)

    def _detect(
        self,
        image: np.ndarray,
        small_pixels: np.ndarray,
        step: int,
        roi: ImageBox,
        small_image: SmallImage,
        settings: TrackingSettings,
    ) -> tuple[list[FaceDetection], ImageBox]:
        """Return the faces found, in small-image pixels, and the region they were found in.

        With a square to search, its crop is copied from the full image and
        searched. If the crop has no face, the whole small image is searched
        instead, so a face that moved out of the square is found again.
        """
        whole = ImageBox.whole(small_image)
        if roi != whole:
            crop, scale = roi.crop_from(image, step, settings.square_target_width_px)
            found = self._found_faces(crop, settings)
            if found:
                return [self._from_crop(face, roi, scale) for face in found], roi
        return [self._detection(face) for face in self._found_faces(small_pixels, settings)], whole

    def _found_faces(self, image: np.ndarray, settings: TrackingSettings) -> list[SdkFace]:
        """Return the faces the face finder sees, keeping those scored min_face_score or more."""
        return [
            face
            for face in self._face_finder.detect(image)
            if face.score >= settings.min_face_score
        ]

    @staticmethod
    def _detection(face: SdkFace) -> FaceDetection:
        """Describe a face found in the small image."""
        return FaceDetection(
            box=ImageBox(*(float(value) for value in face.bbox)),
            nose_image_px=(float(face.nose[0]), float(face.nose[1])),
            score=float(face.score),
        )

    @staticmethod
    def _from_crop(face: SdkFace, roi: ImageBox, scale: float) -> FaceDetection:
        """Describe a face found in a crop, in small-image pixels."""
        left_px, top_px = roi.crop_to_image(face.bbox[:2], scale)
        return FaceDetection(
            box=ImageBox(left_px, top_px, face.bbox[2] * scale, face.bbox[3] * scale),
            nose_image_px=roi.crop_to_image(face.nose, scale),
            score=float(face.score),
        )


# --- Helpers: the small image, and rectangles in it -------------------------------------------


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

    def distance_of(self, width_px: float, real_width_m: float) -> float:
        """Return how far an object real_width_m wide is, if it spans width_px."""
        return self.focal_px * real_width_m / width_px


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

    @classmethod
    def centered_square(
        cls, x_px: float, y_px: float, side_px: int, small_image: SmallImage
    ) -> ImageBox:
        """Return a square side_px wide, centered on a point of the small image.

        Near an edge, the square slides back inside the image rather than
        getting smaller. Nothing is copied: this only decides where to look.
        """
        left_px = int(np.clip(x_px - side_px / 2, 0, small_image.width_px - side_px))
        top_px = int(np.clip(y_px - side_px / 2, 0, small_image.height_px - side_px))
        return cls(float(left_px), float(top_px), float(side_px), float(side_px))

    def crop_from(
        self, full_image: np.ndarray, step: int, target_px: int
    ) -> tuple[np.ndarray, float]:
        """Copy this box's pixels from the full image, shrunk to about target_px wide.

        The box is in small-image pixels; the copy comes from the full image,
        so it is sharper than the small image would give.

        Args:
            full_image: The camera's full image, `step` times as wide as the small image.
            step: How many full-image pixels make one small-image pixel.
            target_px: About how wide the crop should be, in its own pixels.

        Returns:
            The crop, and how many small-image pixels one crop pixel spans.
        """
        crop_step = max(1, int(self.width_px * step) // target_px)
        top, left = int(self.top_px) * step, int(self.left_px) * step
        bottom = top + int(self.height_px) * step
        right = left + int(self.width_px) * step
        crop = np.ascontiguousarray(full_image[top:bottom:crop_step, left:right:crop_step])
        return crop, crop_step / step

    def crop_to_image(self, point_px: tuple[float, float], scale: float) -> tuple[float, float]:
        """Return a point found in this box's crop, in small-image pixels.

        Args:
            point_px: The point, in crop pixels.
            scale: How many small-image pixels one crop pixel spans (from crop_from()).
        """
        return self.left_px + point_px[0] * scale, self.top_px + point_px[1] * scale


# --- What the SDK's face finder gives ---------------------------------------------------------


class FaceFinder(Protocol):
    """Finds the faces in one image: the SDK's FaceDetector, or a stand-in in tests."""

    def detect(self, frame_bgr: np.ndarray) -> list[SdkFace]:
        """Return every face found in a BGR image, in its pixels."""
        ...


class SdkFace(Protocol):
    """A face as the SDK's FaceDetector returns it (reachy_mini.vision.face_detector.Face)."""

    bbox: tuple[float, float, float, float]
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    score: float
