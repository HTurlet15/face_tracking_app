"""Vision: the faces in one camera image, searched in a crop around the face tracked.

What one image is enough for: the first three steps of the textbook tracking
loop (predict, search, detect). What needs several images, associating and
correcting, is tracker.py's job.

Ported from Reachy Alive v1.4.0 (perception/vision/vision_sense.py and
vision_measurements.py), without its Sense and settings machinery.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from face_tracking_app.frames import camera_to_image, world_to_camera
from face_tracking_app.settings import TrackingSettings

# The average width of a face, as the face finder boxes it (ears and hair
# included). A face's distance is computed from it; checked against a tape
# measure from 0.5 to 2.5 m. Faces differ by about 20 % in width, so the
# distance can be off by as much.
AVERAGE_FACE_WIDTH_M = 0.195


class FoundFace(Protocol):
    """A face as the SDK's FaceDetector returns it (reachy_mini.vision.face_detector.Face)."""

    bbox: tuple[float, float, float, float]
    right_eye: tuple[float, float]
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    score: float


class FaceFinder(Protocol):
    """Finds the faces in one image: the SDK's FaceDetector, or a stand-in in tests."""

    def detect(self, frame_bgr: np.ndarray) -> list[FoundFace]:
        """Return every face found in a BGR image, in its pixels."""
        ...


@dataclass(frozen=True)
class CameraInfo:
    """How the camera sees the image analysed: a pinhole camera.

    Attributes:
        width_px: Width of the image analysed.
        height_px: Its height.
        focal_px: The focal length, in pixels of that image.
    """

    width_px: int
    height_px: int
    focal_px: float

    def distance_of(self, width_px: float, real_width_m: float) -> float:
        """Return how far an object real_width_m wide is, if it spans width_px."""
        return self.focal_px * real_width_m / width_px


@dataclass(frozen=True)
class ImageBox:
    """A rectangle in the image analysed, in its pixels: a face's box, or a region searched."""

    left_px: float
    top_px: float
    width_px: float
    height_px: float

    @classmethod
    def whole(cls, camera: CameraInfo) -> "ImageBox":
        """Return the whole image analysed."""
        return cls(0.0, 0.0, float(camera.width_px), float(camera.height_px))

    @classmethod
    def square_around(
        cls, x_px: float, y_px: float, side_px: int, camera: CameraInfo
    ) -> "ImageBox":
        """Return a square side_px wide centred on a point, moved inside the image if needed."""
        left_px = int(np.clip(x_px - side_px / 2, 0, camera.width_px - side_px))
        top_px = int(np.clip(y_px - side_px / 2, 0, camera.height_px - side_px))
        return cls(float(left_px), float(top_px), float(side_px), float(side_px))

    def cut(self, image: np.ndarray, step: int, target_px: int) -> tuple[np.ndarray, float]:
        """Cut this box from the camera's whole image, shrunk to about target_px wide.

        Args:
            image: The camera's whole image, `step` times as wide as the image analysed.
            step: How many camera pixels make one pixel of the image analysed.
            target_px: About how wide the crop should be, in its own pixels.

        Returns:
            The crop, and how many pixels of the image analysed one crop pixel is.
        """
        crop_step = max(1, int(self.width_px * step) // target_px)
        top, left = int(self.top_px) * step, int(self.left_px) * step
        bottom = top + int(self.height_px) * step
        right = left + int(self.width_px) * step
        crop = np.ascontiguousarray(image[top:bottom:crop_step, left:right:crop_step])
        return crop, crop_step / step

    def crop_to_image(self, point_px: tuple[float, float], scale: float) -> tuple[float, float]:
        """Return a point of this box's crop, `scale` image pixels a crop pixel, in the image."""
        return self.left_px + point_px[0] * scale, self.top_px + point_px[1] * scale


@dataclass(frozen=True)
class FaceDetection:
    """A face found in one image, in pixels of the image analysed.

    Points are (x to the right, y downward), from the image's top-left corner.

    Attributes:
        box: Its box.
        nose_image_px: Its nose.
        score: How sure the face finder is that it is a face: 0 to 1.
    """

    box: ImageBox
    nose_image_px: tuple[float, float]
    score: float


@dataclass(frozen=True)
class ImageFaces:
    """What one image showed: the faces in it, and how to read their pixels.

    Attributes:
        perceived_at: When the camera took the image (time.monotonic()).
        camera: How the camera sees the image analysed.
        roi: The region searched: the crop around the face tracked, or the whole image.
        faces: Every face found, widest (nearest) first.
    """

    perceived_at: float
    camera: CameraInfo
    roi: ImageBox
    faces: tuple[FaceDetection, ...]


class FaceSearch:
    """Finds the faces in one image: in a crop around the face tracked, else the whole image."""

    def __init__(self, face_finder: FaceFinder) -> None:
        """Keep the face finder: the SDK's YuNet model on the robot, a stand-in in tests."""
        self._face_finder = face_finder

    def faces_in(
        self,
        image: np.ndarray,
        camera_matrix: np.ndarray,
        perceived_at: float,
        tracked_face_world_m: tuple[float, float, float] | None,
        T_world_head: np.ndarray | None,  # noqa: N803
        settings: TrackingSettings,
    ) -> ImageFaces:
        """Describe the faces in one image.

        Step 1 - Shrink: one pixel in `step` each way, about analysed_width_px wide.
        Step 2 - Predict: where the face tracked was last seen, in this image's camera frame.
        Step 3 - Search: a square crop around it, or the whole image.
        Step 4 - Detect: the faces in that region, nearest first.

        Args:
            image: The camera's whole image, BGR.
            camera_matrix: The camera's 3x3 intrinsics, for that image's size.
            perceived_at: When the camera took the image (time.monotonic()).
            tracked_face_world_m: Where the face tracked was last seen, in the
                world frame; None when no face is in view.
            T_world_head: The head pose measured when the image was taken;
                None if not known: then the whole image is searched.
            settings: The current tuning.
        """
        # Step 1 - Shrink
        full_width_px = image.shape[1]
        step = max(1, full_width_px // settings.analysed_width_px)
        small_image = image[::step, ::step]
        height_px, width_px = small_image.shape[:2]
        camera = CameraInfo(
            width_px=width_px,
            height_px=height_px,
            focal_px=float(camera_matrix[0, 0]) * width_px / full_width_px,
        )

        # Step 2 - Predict
        face_camera_m = self._predict(tracked_face_world_m, T_world_head)

        # Step 3 - Search
        roi = self._search(face_camera_m, camera, settings)

        # Step 4 - Detect
        faces, roi = self._detect(image, small_image, step, roi, camera, settings)
        return ImageFaces(
            perceived_at=perceived_at,
            camera=camera,
            roi=roi,
            faces=tuple(sorted(faces, key=lambda face: face.box.width_px, reverse=True)),
        )

    @staticmethod
    def _predict(
        tracked_face_world_m: tuple[float, float, float] | None,
        T_world_head: np.ndarray | None,  # noqa: N803
    ) -> np.ndarray | None:
        """Return where the face tracked is in this image's camera frame, or None.

        Where it was last seen: between two images, a face moves less than a
        crop. None if no face is tracked, the head pose isn't known, or the
        face is behind the camera.
        """
        if tracked_face_world_m is None or T_world_head is None:
            return None
        face_camera_m = world_to_camera(tracked_face_world_m, T_world_head)
        if face_camera_m[2] < 0.1:
            return None  # behind the camera
        return face_camera_m

    @staticmethod
    def _search(
        face_camera_m: np.ndarray | None, camera: CameraInfo, settings: TrackingSettings
    ) -> ImageBox:
        """Return where to look: a square around the face predicted, else the whole image."""
        if face_camera_m is None:
            return ImageBox.whole(camera)
        x_px, y_px = camera_to_image(
            face_camera_m, camera.width_px, camera.height_px, camera.focal_px
        )
        face_width_px = camera.focal_px * AVERAGE_FACE_WIDTH_M / face_camera_m[2]
        side_px = int(
            min(
                max(settings.crop_face_widths * face_width_px, settings.min_crop_side_px),
                camera.width_px,
                camera.height_px,
            )
        )
        return ImageBox.square_around(x_px, y_px, side_px, camera)

    def _detect(
        self,
        image: np.ndarray,
        small_image: np.ndarray,
        step: int,
        roi: ImageBox,
        camera: CameraInfo,
        settings: TrackingSettings,
    ) -> tuple[list[FaceDetection], ImageBox]:
        """Return the faces found in the region, in pixels of the analysed image, and the region.

        A crop is cut from the camera's whole image, sharper than the analysed
        one, and shrunk to about crop_px. A crop with no face, and the whole
        image is searched.
        """
        whole = ImageBox.whole(camera)
        if roi != whole:
            crop, scale = roi.cut(image, step, settings.crop_px)
            found = self._found_faces(crop, settings)
            if found:
                return [self._from_crop(face, roi, scale) for face in found], roi
        return [self._detection(face) for face in self._found_faces(small_image, settings)], whole

    def _found_faces(self, image: np.ndarray, settings: TrackingSettings) -> list[FoundFace]:
        """Return the faces the face finder sees, down to min_face_score."""
        return [
            face
            for face in self._face_finder.detect(image)
            if face.score >= settings.min_face_score
        ]

    @staticmethod
    def _detection(face: FoundFace) -> FaceDetection:
        """Describe a face found in the analysed image."""
        return FaceDetection(
            box=ImageBox(*(float(value) for value in face.bbox)),
            nose_image_px=(float(face.nose[0]), float(face.nose[1])),
            score=float(face.score),
        )

    @staticmethod
    def _from_crop(face: FoundFace, roi: ImageBox, scale: float) -> FaceDetection:
        """Describe a face found in a crop, in pixels of the analysed image."""
        left_px, top_px = roi.crop_to_image(face.bbox[:2], scale)
        return FaceDetection(
            box=ImageBox(left_px, top_px, face.bbox[2] * scale, face.bbox[3] * scale),
            nose_image_px=roi.crop_to_image(face.nose, scale),
            score=float(face.score),
        )
