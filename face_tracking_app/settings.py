"""Every tuning value of the app, in one place, editable live from the app's page.

Each value says in its comment how it was chosen. Most were tuned on a
Reachy Mini Wireless for Reachy Alive (v1.4.0), where the same names live as
class constants; "on the robot" means there.
"""

import threading
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class TrackingSettings:
    """The values that shape how the robot finds, tracks and follows a face."""

    # --- Vision: finding faces in the image (vision.py) ---
    # Looking for a face: the whole image, 5 times a second.
    search_period_s: float = 0.2
    # Tracking a face in view: a crop around it, asked 15 times a second.
    # About 9 images a second on the robot, for the same CPU (21 ms a crop
    # against 40 ms the whole image).
    tracking_period_s: float = 0.067
    # The crop around the face, in face widths, and its smallest side.
    crop_face_widths: float = 2.5
    min_crop_side_px: int = 48
    # The crop is shrunk to about this width before the face finder.
    crop_px: int = 112
    # Wide enough to find a face up to about 2.5 m; each doubling costs about
    # twice the time to find faces.
    analysed_width_px: int = 320
    # Below this, what the face finder reports is noise, not a face it saw.
    min_face_score: float = 0.3
    # How long before it arrives the camera took an image. Tuned on the robot:
    # 0.05, 0.1 and 0.15 s tried.
    image_age_s: float = 0.05

    # --- Tracker: one face from image to image (tracker.py) ---
    # A face seen without a break for this long appears: long enough to
    # ignore a face imagined in a single image.
    appear_after_s: float = 0.4
    # A face unseen for this long is lost: long enough to bridge the images
    # where a far face is missed.
    disappear_after_s: float = 1.0
    # How sure the face finder must be to count a face as seen; once in view,
    # a face is kept down to end_score (half hidden or at the edge, its score
    # drops). Tuned on the robot.
    start_score: float = 0.6
    end_score: float = 0.35
    # Farther faces are ignored: beyond 2 m, the distance read from the face's
    # width is no longer reliable. Measured on the robot.
    max_face_distance_m: float = 2.0
    # How far from where the face in view is tracked a face can be and still
    # be it. Tested on the robot: a phone held nearer no longer steals it.
    same_face_deg: float = 20.0
    # The alpha-beta filter: how much of the gap to the face seen moves the
    # position, and the speed; a face farther than gate_m from the prediction
    # is skipped once. Chosen by simulation, then checked on the robot.
    alpha: float = 0.5
    beta: float = 0.4
    gate_m: float = 0.3

    # --- Aim: where to look (aim.py) ---
    # How long the head takes to turn to a face that appears, and back.
    turn_duration_s: float = 1.0
    # How far below the face it looks: it feels better than straight into
    # the eyes. Pollen's daemon aims at the mouth; on the robot 5° looked too
    # high, 10° right.
    look_below_face_deg: float = 10.0
    # Below this, the face's jitter: no re-aim. A still face jitters 0.3 to
    # 0.4° (median), under 1.2° 95 % of the time, measured on the robot.
    follow_threshold_deg: float = 2.0
    # How long a re-aim takes. On the robot, 0.3 s keeps up better than 0.5 s.
    follow_duration_s: float = 0.3
    # Coasting: a face unseen for coast_after_s is looked for along its path,
    # coast_s of it at most, never farther than coast_max_deg from where it
    # was last seen. On the robot, a face rising out of the image is found
    # again 10 to 13° away; a 12° cap was too short.
    coast_after_s: float = 0.25
    coast_s: float = 0.5
    coast_max_deg: float = 30.0

    # --- Motion: turning the head and the body (motion.py) ---
    # A head target beyond this from the body brings the body along, this many
    # times slower than the head, so the head leads. Checked on the robot.
    body_follow_dead_zone_deg: float = 30.0
    body_slower_than_head: float = 1.5


# What the page may set each value to: (lowest, highest). Outside, tracking
# breaks: a filter gain above 1 diverges, a period near 0 spins the vision
# thread and starves the control loop. Scores stop at 0.3, the face finder's
# own threshold (min_face_score when the app starts): lower would do nothing.
LIMITS: dict[str, tuple[float, float]] = {
    "search_period_s": (0.05, 2.0),
    "tracking_period_s": (0.03, 1.0),
    "crop_face_widths": (1.0, 6.0),
    "min_crop_side_px": (16, 320),
    "crop_px": (32, 320),
    "analysed_width_px": (160, 1280),
    "min_face_score": (0.3, 1.0),
    "image_age_s": (0.0, 0.5),
    "appear_after_s": (0.0, 5.0),
    "disappear_after_s": (0.0, 10.0),
    "start_score": (0.3, 1.0),
    "end_score": (0.3, 1.0),
    "max_face_distance_m": (0.3, 5.0),
    "same_face_deg": (1.0, 90.0),
    "alpha": (0.01, 1.0),
    "beta": (0.0, 1.0),
    "gate_m": (0.01, 2.0),
    "turn_duration_s": (0.1, 5.0),
    "look_below_face_deg": (-30.0, 30.0),
    "follow_threshold_deg": (0.0, 20.0),
    "follow_duration_s": (0.05, 3.0),
    "coast_after_s": (0.0, 2.0),
    "coast_s": (0.0, 3.0),
    "coast_max_deg": (0.0, 90.0),
    "body_follow_dead_zone_deg": (0.0, 90.0),
    "body_slower_than_head": (1.0, 5.0),
}


class SettingsStore:
    """Holds the current TrackingSettings, shared by the threads and the page.

    get() hands out a frozen TrackingSettings that never changes afterwards; a
    change builds a new one under the lock, so a reader never sees half of it.
    """

    def __init__(self, settings: TrackingSettings | None = None) -> None:
        """Start from the given settings, or the defaults."""
        self._lock = threading.Lock()
        self._settings = settings or TrackingSettings()

    def get(self) -> TrackingSettings:
        """Return the current settings, frozen."""
        with self._lock:
            return self._settings

    def update(self, changes: dict) -> TrackingSettings:
        """Apply changes by name, and return the new settings.

        Raises:
            ValueError: an unknown name, a value of the wrong kind, a value
                outside LIMITS, or an end_score above the start_score.
                Nothing is changed then.
        """
        known = {field.name: field.type for field in fields(TrackingSettings)}
        cleaned = {}
        for name, value in changes.items():
            if name not in known:
                raise ValueError(f"Unknown setting: {name}")
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} must be a number")
            kind = int if known[name] in (int, "int") else float
            if kind is int and float(value) != int(value):
                raise ValueError(f"{name} must be a whole number")
            lowest, highest = LIMITS[name]
            if not lowest <= value <= highest:
                raise ValueError(f"{name} must be between {lowest} and {highest}")
            cleaned[name] = kind(value)
        with self._lock:
            new_settings = replace(self._settings, **cleaned)
            if new_settings.end_score > new_settings.start_score:
                raise ValueError("end_score must not be above start_score")
            self._settings = new_settings
            return self._settings

    @staticmethod
    def limits() -> dict[str, tuple[float, float]]:
        """Return what each value may be set to, for the page."""
        return dict(LIMITS)

    def reset(self) -> TrackingSettings:
        """Go back to the default settings, and return them."""
        with self._lock:
            self._settings = TrackingSettings()
            return self._settings

    def as_dict(self) -> dict:
        """Return the current settings as a plain dict, for the page."""
        return asdict(self.get())
