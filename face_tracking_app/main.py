"""Face Tracking App: the app as the SDK runs it. It builds every part, wires them, runs the loops.

Two threads share the work:
- the vision thread (vision_loop.py) finds and tracks the face, a few times a second;
- the control loop (control_loop.py), in run()'s thread, turns the head 50 times a second.
They meet in TrackingFacts (what the tracker knows) and PoseHistory (where
the head was), each written by one of them only.
"""

import logging
import threading

from fastapi import HTTPException
from pydantic import BaseModel
from reachy_mini import ReachyMini, ReachyMiniApp

from face_tracking_app.aim import FaceFollower
from face_tracking_app.control_loop import ControlLoop
from face_tracking_app.motion import Motion
from face_tracking_app.settings import SettingsStore
from face_tracking_app.tracker import FacePresence, TrackingFacts
from face_tracking_app.tracking.place import PoseHistory
from face_tracking_app.vision import FaceFinder, FaceSearch
from face_tracking_app.vision_loop import VisionLoop

logger = logging.getLogger(__name__)


class PauseRequest(BaseModel):
    """The page's pause switch."""

    paused: bool


class FaceTrackingApp(ReachyMiniApp):
    """Reachy Mini follows a face with its head."""

    # The app's page. Keep the host 0.0.0.0: with localhost the page only opens on the robot itself.
    custom_app_url: str | None = "http://0.0.0.0:8042"
    # The camera is needed: the default backend.
    request_media_backend: str | None = None

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Build every part, wire them, and run both loops until stop_event is set."""
        settings = SettingsStore()
        facts = TrackingFacts()
        poses = PoseHistory()
        paused = threading.Event()

        presence = FacePresence(facts, settings)
        vision_loop = VisionLoop(
            camera=self._camera(reachy_mini),
            face_search=FaceSearch(self._face_finder(settings)),
            presence=presence,
            facts=facts,
            poses=poses,
            settings=settings,
            paused=paused,
        )
        control_loop = ControlLoop(FaceFollower(settings), Motion(settings), facts, poses)

        if self.settings_app is not None:
            add_routes(self.settings_app, settings, facts, paused)

        ready = threading.Event()
        vision_thread = threading.Thread(
            target=vision_loop.run, args=(stop_event, ready), name="vision", daemon=True
        )
        vision_thread.start()
        try:
            control_loop.run(reachy_mini, stop_event, ready)
        finally:
            stop_event.set()
            vision_thread.join(timeout=2.0)

    def _face_finder(self, settings: SettingsStore) -> FaceFinder:
        """Return the face finder: the SDK's YuNet model. The simulator check replaces it.

        Built here, not at import: it downloads its model from Hugging Face the
        first time. Its own threshold is the lowest score the page can then ask for.
        """
        from reachy_mini.vision.face_detector import FaceDetector

        try:
            return FaceDetector(score_threshold=settings.get().min_face_score)
        except Exception:
            logger.error(
                "Could not load the face model (YuNet). The first start downloads it from "
                "Hugging Face: check that the robot is online."
            )
            raise

    def _camera(self, reachy_mini: ReachyMini):
        """Return what images are read from: the robot's media. The simulator check replaces it."""
        return reachy_mini.media


def add_routes(app, settings: SettingsStore, facts: TrackingFacts, paused: threading.Event) -> None:
    """Add the page's routes: what the tracker sees, the pause switch, and the tuning.

    They run in the web server's thread: they read the facts and change the
    settings, never touching the robot. The server starts before run(), so
    the page retries until they exist.
    """

    @app.get("/status")
    def status() -> dict:
        tracking = facts.snapshot()
        track = tracking.last_face_track
        return {
            "paused": paused.is_set(),
            "is_face_in_view": tracking.is_face_in_view,
            "distance_m": None if track is None else round(track.distance_m, 2),
            "face_world_m": None
            if track is None
            else [round(m, 3) for m in track.position_world_m],
            "images_per_s": round(tracking.images_per_s, 1),
        }

    @app.post("/pause")
    def pause(request: PauseRequest) -> dict:
        if request.paused:
            paused.set()
        else:
            paused.clear()
        return {"paused": paused.is_set()}

    @app.get("/settings")
    def get_settings() -> dict:
        return settings.as_dict()

    @app.post("/settings")
    def update_settings(changes: dict) -> dict:
        try:
            settings.update(changes)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return settings.as_dict()

    @app.get("/settings/limits")
    def get_limits() -> dict:
        return {name: list(limits) for name, limits in settings.limits().items()}

    @app.get("/settings/help")
    def get_help() -> dict:
        return settings.help()

    @app.post("/settings/reset")
    def reset_settings() -> dict:
        settings.reset()
        return settings.as_dict()


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("face_tracking_app").setLevel(logging.INFO)

    app = FaceTrackingApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
