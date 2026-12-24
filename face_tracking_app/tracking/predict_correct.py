"""5. Predict and correct: the alpha-beta filter.

The camera sees a face that jitters from image to image, and it misses
images. The filter keeps a smoothed position and a speed, and for each image:

1. **predict** where the face should be now, from where it was and its speed;
2. **compare** with where the camera sees it: the gap is the surprise;
3. **correct**: move the position by `alpha` of the gap, and the speed by
   `beta` of it (per second).

With alpha = 0.5, the position goes halfway toward what the camera saw:
smooth, yet quick to follow. A face seen farther than `max_jump_m` from the
prediction is a glitch, ignored once; if it is seen there again, the filter
starts over from it.

The speed is what lets the head keep going along the face's path when the
face leaves the image (coasting, in move.py).

Needs only numpy. Positions are in meters, in any fixed frame (the app uses
the world frame of place.py).
"""

from dataclasses import dataclass

import numpy as np

Point = tuple[float, float, float]


@dataclass(frozen=True)
class FaceTrack:
    """A face tracked over several images: where it is, and how fast it moves.

    Attributes:
        perceived_at: When the latest image it was seen in was taken (time.monotonic()).
        position_world_m: Where it was then, smoothed: (x ahead, y left, z up).
        velocity_world_m_s: How fast it moves along x, y and z, in meters per second.
    """

    perceived_at: float
    position_world_m: Point
    velocity_world_m_s: Point

    @property
    def distance_m(self) -> float:
        """Return how far the face is from the origin (the neutral head)."""
        return float(np.linalg.norm(self.position_world_m))

    def position_world_m_at(self, at: float) -> Point:
        """Return where the face will be at `at` (time.monotonic()), if it keeps its speed."""
        elapsed_s = at - self.perceived_at
        return tuple(
            float(position_m + speed_m_s * elapsed_s)
            for position_m, speed_m_s in zip(
                self.position_world_m, self.velocity_world_m_s, strict=True
            )
        )


class AlphaBetaFilter:
    """An alpha-beta filter on one face's position.

    alpha, beta and max_jump_m can be changed at any time: the next image
    uses the new values (the app does so when its page changes them).
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.4, max_jump_m: float = 0.3) -> None:
        """Start with no face.

        Args:
            alpha: How far the position moves toward what is seen: 0 to 1.
            beta: How much of the gap goes into the speed.
            max_jump_m: The largest gap accepted between the prediction and
                what is seen; a bigger one is a glitch, ignored once.
        """
        self.alpha = alpha
        self.beta = beta
        self.max_jump_m = max_jump_m
        self.forget()

    def forget(self) -> None:
        """Forget the face tracked: the next one starts over."""
        self._track: FaceTrack | None = None
        self._skipped_previous = False

    def predict(self, at: float) -> Point | None:
        """1. Predict: where the face tracked should be at `at`; None if no face is tracked."""
        return None if self._track is None else self._track.position_world_m_at(at)

    def update(self, seen_world_m: Point, perceived_at: float) -> FaceTrack:
        """Take in the face seen in the image taken at perceived_at, and return its track."""
        predicted = self.predict(perceived_at)
        if predicted is None:
            return self._start(seen_world_m, perceived_at)
        # 2. Compare: the surprise.
        gap_m = np.array(seen_world_m) - np.array(predicted)
        if np.linalg.norm(gap_m) > self.max_jump_m:
            return self._skip_or_restart(seen_world_m, perceived_at)
        # 3. Correct.
        return self._correct(np.array(predicted), gap_m, perceived_at)

    def _start(self, seen_world_m: Point, perceived_at: float) -> FaceTrack:
        """Start tracking from the face seen, still."""
        self._track = FaceTrack(
            perceived_at=perceived_at,
            position_world_m=tuple(float(m) for m in seen_world_m),
            velocity_world_m_s=(0.0, 0.0, 0.0),
        )
        self._skipped_previous = False
        return self._track

    def _skip_or_restart(self, seen_world_m: Point, perceived_at: float) -> FaceTrack:
        """Skip a face far from the prediction once; start over from it the second time."""
        if self._skipped_previous:
            return self._start(seen_world_m, perceived_at)
        self._skipped_previous = True
        return self._track

    def _correct(
        self, predicted_m: np.ndarray, gap_m: np.ndarray, perceived_at: float
    ) -> FaceTrack:
        """Move the prediction and the speed toward the face seen, by alpha and beta."""
        dt_s = perceived_at - self._track.perceived_at
        if dt_s <= 0.0:
            # An image no newer than the track (the clock did not move):
            # nothing to learn, and no division by zero.
            return self._track
        position_m = predicted_m + self.alpha * gap_m
        velocity_m_s = np.array(self._track.velocity_world_m_s) + self.beta / dt_s * gap_m
        self._track = FaceTrack(
            perceived_at=perceived_at,
            position_world_m=tuple(float(m) for m in position_m),
            velocity_world_m_s=tuple(float(m_s) for m_s in velocity_m_s),
        )
        self._skipped_previous = False
        return self._track
