import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from face_tracking_app.main import add_routes
from face_tracking_app.tracker import TrackingFacts
from face_tracking_app.tracking.predict_correct import FaceTrack


@pytest.fixture
def page(settings):
    app = FastAPI()
    facts, paused = TrackingFacts(), threading.Event()
    add_routes(app, settings, facts, paused)
    return TestClient(app), facts, paused


def test_status_says_what_the_tracker_sees(page):
    client, facts, _ = page
    assert client.get("/status").json()["is_face_in_view"] is False

    facts.write(
        is_face_in_view=True,
        last_face_track=FaceTrack(1.0, (1.2, 0.0, 0.0), (0.0, 0.0, 0.0)),
        images_per_s=8.94,
    )
    status = client.get("/status").json()
    assert status == {
        "paused": False,
        "is_face_in_view": True,
        "distance_m": 1.2,
        "face_world_m": [1.2, 0.0, 0.0],
        "images_per_s": 8.9,
    }


def test_the_pause_switch(page):
    client, _, paused = page
    assert client.post("/pause", json={"paused": True}).json() == {"paused": True}
    assert paused.is_set()
    client.post("/pause", json={"paused": False})
    assert not paused.is_set()


def test_settings_change_live_and_reset(page, settings):
    client, _, _ = page
    assert client.get("/settings").json()["look_below_face_deg"] == 10.0

    assert client.post("/settings", json={"look_below_face_deg": 12}).status_code == 200
    assert settings.get().look_below_face_deg == 12.0

    client.post("/settings/reset")
    assert settings.get().look_below_face_deg == 10.0


def test_a_wrong_setting_is_refused_and_changes_nothing(page, settings):
    client, _, _ = page
    response = client.post("/settings", json={"alpha": -1})
    assert response.status_code == 422
    assert "alpha" in response.json()["detail"]
    assert settings.get().alpha == 0.5


def test_the_page_gets_each_settings_limits_and_help(page):
    client, _, _ = page
    limits = client.get("/settings/limits").json()
    help_lines = client.get("/settings/help").json()
    assert limits["alpha"] == [0.01, 1.0]
    assert set(help_lines) == set(limits)
