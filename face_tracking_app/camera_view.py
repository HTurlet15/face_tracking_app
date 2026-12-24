"""The live camera on the app's page: off by default, because it costs the robot work.

When the page asks for it, the vision thread keeps a copy of the small image
(about 320 x 180, what the face model searches) and of what it found there.
The page then fetches them a few times a second and draws the square searched
and the faces found on top.

It turns itself off when the page stops asking for a few seconds, for
instance when the page is closed, so a forgotten tab doesn't keep the robot
busy. The image is sent as a PNG, made with Python's own zlib: no extra
library to install on the robot.
"""

import base64
import struct
import threading
import time
import zlib

import numpy as np

from face_tracking_app.tracking.search import FacesInImage


def png_bytes(rgb: np.ndarray) -> bytes:
    """Return an RGB image (height x width x 3, uint8) as a PNG file's bytes."""
    height, width = rgb.shape[:2]
    # Each row starts with a filter byte: 0, no filter. Level 1: fast, a bit bigger.
    rows = np.hstack([np.zeros((height, 1), np.uint8), rgb.reshape(height, width * 3)])
    data = zlib.compress(rows.tobytes(), 1)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    signature = b"\x89PNG\r\n\x1a\n"
    return signature + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


class CameraView:
    """The latest small image and what was found in it, kept only while the page asks."""

    # Off once the page hasn't asked for this long.
    STOP_AFTER_S = 3.0

    def __init__(self, clock=time.monotonic) -> None:
        """Start off."""
        self._lock = threading.Lock()
        self._clock = clock
        self._on = False
        self._asked_at = -float("inf")
        self._small_bgr: np.ndarray | None = None
        self._image: FacesInImage | None = None

    def switch(self, on: bool) -> None:
        """Turn the live camera on or off, from the page."""
        with self._lock:
            self._on = on
            self._asked_at = self._clock()
            if not on:
                self._small_bgr, self._image = None, None

    def is_on(self) -> bool:
        """Return whether the page wants the camera: switched on, and asked lately."""
        with self._lock:
            return self._on and self._clock() - self._asked_at <= self.STOP_AFTER_S

    def keep(self, full_bgr: np.ndarray, image: FacesInImage) -> None:
        """Keep a copy of the small image and what was found in it (the vision thread)."""
        step = max(1, full_bgr.shape[1] // image.small_image.width_px)
        small = np.ascontiguousarray(full_bgr[::step, ::step])
        with self._lock:
            self._small_bgr, self._image = small, image

    def latest(self) -> dict | None:
        """Return the latest image as a PNG in base64, with the square and the faces; None if none.

        Asking counts as the page still watching.
        """
        with self._lock:
            self._asked_at = self._clock()
            small, image = self._small_bgr, self._image
        if small is None or image is None:
            return None
        return {
            "width": int(small.shape[1]),
            "height": int(small.shape[0]),
            "roi": _box(image.roi),
            "faces": [
                {"box": _box(face.box), "score": round(face.score, 2)} for face in image.faces
            ],
            "png": base64.b64encode(png_bytes(small[:, :, ::-1])).decode("ascii"),
        }


def _box(box) -> list[float]:
    """Return a box as [left, top, width, height], in small-image pixels."""
    return [box.left_px, box.top_px, box.width_px, box.height_px]
