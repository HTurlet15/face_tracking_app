"""Every tuning value of the app, in one place, editable live from the app's page.

Each value says in its comment how it was chosen. Most were tuned on a
Reachy Mini Wireless for Reachy Alive (v1.4.0), where they live as class
constants, some under other names; "on the robot" means there. The groups
follow the six chapters of the face tracking article: detect, place, search,
associate, predict and correct, move.
"""

import threading
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class TrackingSettings:
    """The values that shape how the robot finds, tracks and follows a face.

    Each comment says how the value was chosen. HELP, below, says in one line
    what each one does: the app's page shows it under the setting.
    """

    # The settings follow the face tracking article's six chapters.

    # --- 1. Detect: find the face (tracking/detect.py) ---
    # Wide enough to find a face up to about 2.5 m; each doubling costs about
    # twice the time to find faces.
    small_image_width_px: int = 320
    # Below this, what the face finder reports is noise, not a face it saw.
    min_face_score: float = 0.3
    # Looking for a face: the whole small image, 5 times a second (about
    # 40 ms of work each on the robot).
    search_period_s: float = 0.2

    # --- 2. Place: from a pixel to a place in the room (tracking/place.py) ---
    # How old an image is when it arrives. Tuned on the robot: 0.05, 0.1 and
    # 0.15 s tried.
    image_age_s: float = 0.05
    # Beyond 2 m, the distance read from the face's width is no longer
    # reliable. Measured on the robot.
    max_face_distance_m: float = 2.0

    # --- 3. Search: look faster by looking at less (tracking/search.py) ---
    # Following a face: only a small square around it, asked 15 times a
    # second. About 9 images a second on the robot, for the same CPU (21 ms
    # a square against 40 ms the whole small image).
    tracking_period_s: float = 0.067
    # The small square: 2.5 face widths, so it scales with distance, and
    # never smaller than 48 pixels.
    square_face_widths: float = 2.5
    min_square_px: int = 48
    # The square is shrunk to about this width before the face finder:
    # enough detail, still fast.
    square_target_width_px: int = 112

    # --- 4. Associate: which face is mine? (tracking/associate.py) ---
    # Two thresholds: harder to get in than to stay in. A new face must be
    # clear; a face already followed is kept even half hidden or turned away,
    # where its score drops. Tuned on the robot.
    enter_score: float = 0.6
    stay_score: float = 0.35
    # The same face is in the same place. Tested on the robot: a phone held
    # nearer no longer steals the face.
    same_face_within_deg: float = 20.0
    # Long enough to ignore a face imagined in a single image.
    face_present_after_s: float = 0.4
    # Long enough to bridge the images where a far face is missed.
    face_lost_after_s: float = 1.0

    # --- 5. Predict and correct: the alpha-beta filter (tracking/predict_correct.py) ---
    # alpha for the position, beta for the speed (standard names). Chosen by
    # simulation, then checked on the robot.
    alpha: float = 0.5
    beta: float = 0.4
    # The largest jump accepted by the filter between two images: a bigger
    # one is a glitch, ignored once.
    max_jump_m: float = 0.3

    # --- 6. Move: turn the head (aim.py, motion.py) ---
    turn_duration_s: float = 1.0
    # Not straight into the eyes. On the robot, 5° looked too high, 10° right.
    look_below_face_deg: float = 10.0
    # A still face jitters 0.3 to 0.4° (median), under 1.2° 95 % of the
    # time, measured on the robot: below 2°, it is noise.
    min_move_to_follow_deg: float = 2.0
    # Be less late rather than guess the future: on the robot, 0.3 s keeps up
    # better than 0.5 s.
    follow_turn_duration_s: float = 0.3
    # Coasting: when the face leaves the image, the head keeps going along
    # its path, at the speed the filter estimated. On the robot, a face
    # rising out of the image is found again 10 to 13° away; a 12° cap was
    # too short.
    coast_after_s: float = 0.25
    coast_s: float = 0.5
    coast_max_deg: float = 30.0
    # The body follows big turns only, more slowly, so the head leads.
    # Checked on the robot.
    body_follows_beyond_deg: float = 30.0
    body_slower_than_head: float = 1.5


# What each setting does, in one line: shown under it on the app's page.
HELP: dict[str, str] = {
    "search_period_s": "Seconds between two searches for a face, while none is followed.",
    "tracking_period_s": "Seconds between two looks at the face, while one is followed.",
    "square_face_widths": "Size of the small square searched around the face, in face widths.",
    "min_square_px": "Smallest size of that square, in small-image pixels.",
    "square_target_width_px": "The square is shrunk to about this width before searching it.",
    "small_image_width_px": "Width of the small image searched when no face is followed.",
    "min_face_score": "Faces the model is less sure about than this are ignored (0 to 1).",
    "image_age_s": "How old an image is when the app gets it, in seconds.",
    "face_present_after_s": "A face seen this long, without a break, counts as present.",
    "face_lost_after_s": "A face unseen for this long is considered gone.",
    "enter_score": "Threshold to enter: how sure the model must be of a new face (0 to 1).",
    "stay_score": "Threshold to stay: how sure it must stay of the face followed (0 to 1).",
    "max_face_distance_m": "Faces farther than this, in meters, are ignored.",
    "same_face_within_deg": "A face within this angle of the one followed is the same face.",
    "alpha": "Alpha-beta filter: share of each new measure taken into the position (0 to 1).",
    "beta": "Alpha-beta filter: share taken into the speed (0 to 1).",
    "max_jump_m": "Largest jump accepted by the filter between two images, in meters.",
    "turn_duration_s": "Seconds to turn to a new face, and back to the front when it leaves.",
    "look_below_face_deg": "How many degrees below the face the robot looks.",
    "min_move_to_follow_deg": "The head moves only when the face moved more than this.",
    "follow_turn_duration_s": "Seconds each small move of the head takes while following.",
    "coast_after_s": "Coasting: once the face is unseen this long, the head follows its path.",
    "coast_s": "Coasting: how many seconds of the face's path the head follows at most.",
    "coast_max_deg": "Coasting: how far, in degrees, the head goes along that path at most.",
    "body_follows_beyond_deg": "The body turns too when the head turns farther than this.",
    "body_slower_than_head": "How many times slower than the head the body turns.",
}


# What the page may set each value to: (lowest, highest). Outside, tracking
# breaks: a filter gain above 1 diverges, a period near 0 spins the vision
# thread and starves the control loop. Scores stop at 0.3, the face finder's
# own threshold (min_face_score when the app starts): lower would do nothing.
LIMITS: dict[str, tuple[float, float]] = {
    "search_period_s": (0.05, 2.0),
    "tracking_period_s": (0.03, 1.0),
    "square_face_widths": (1.0, 6.0),
    "min_square_px": (16, 320),
    "square_target_width_px": (32, 320),
    "small_image_width_px": (160, 1280),
    "min_face_score": (0.3, 1.0),
    "image_age_s": (0.0, 0.5),
    "face_present_after_s": (0.0, 5.0),
    "face_lost_after_s": (0.0, 10.0),
    "enter_score": (0.3, 1.0),
    "stay_score": (0.3, 1.0),
    "max_face_distance_m": (0.3, 5.0),
    "same_face_within_deg": (1.0, 90.0),
    "alpha": (0.01, 1.0),
    "beta": (0.0, 1.0),
    "max_jump_m": (0.01, 2.0),
    "turn_duration_s": (0.1, 5.0),
    "look_below_face_deg": (-30.0, 30.0),
    "min_move_to_follow_deg": (0.0, 20.0),
    "follow_turn_duration_s": (0.05, 3.0),
    "coast_after_s": (0.0, 2.0),
    "coast_s": (0.0, 3.0),
    "coast_max_deg": (0.0, 90.0),
    "body_follows_beyond_deg": (0.0, 90.0),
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
                outside LIMITS, or a stay_score above enter_score.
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
            if new_settings.stay_score > new_settings.enter_score:
                raise ValueError("stay_score must not be above enter_score")
            self._settings = new_settings
            return self._settings

    @staticmethod
    def help() -> dict[str, str]:
        """Return what each value does, in one line, for the page."""
        return dict(HELP)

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
