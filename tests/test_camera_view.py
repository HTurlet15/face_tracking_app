"""The live camera on the app's page: off by default, and off again once the page stops asking."""

import base64
import struct
import threading
import zlib

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from face_tracking_app.camera_view import CameraView, png_bytes
from face_tracking_app.main import add_routes
from face_tracking_app.tracker import TrackingFacts
from face_tracking_app.tracking.detect import ImageBox
from face_tracking_app.tracking.search import FacesInImage
from tests.conftest import CAMERA, face_at

FULL = np.zeros((720, 1280, 3), dtype=np.uint8)
FOUND = FacesInImage(
    perceived_at=1.0, small_image=CAMERA, roi=ImageBox(100, 40, 82, 82), faces=(face_at(1.0),)
)


def test_a_png_holds_the_image_it_was_given():
    rgb = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(4, 3, 3)
    data = png_bytes(rgb)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (3, 4)
    idat_length = struct.unpack(">I", data[33:37])[0]
    rows = np.frombuffer(zlib.decompress(data[41 : 41 + idat_length]), np.uint8).reshape(4, 10)
    assert (rows[:, 1:].reshape(4, 3, 3) == rgb).all()


def test_it_is_off_until_the_page_switches_it_on():
    clock = {"now": 0.0}
    view = CameraView(clock=lambda: clock["now"])
    assert not view.is_on()
    view.switch(True)
    assert view.is_on()
    view.switch(False)
    assert not view.is_on()


def test_it_turns_itself_off_when_the_page_stops_asking():
    clock = {"now": 0.0}
    view = CameraView(clock=lambda: clock["now"])
    view.switch(True)
    clock["now"] = 2.0
    view.latest()  # the page still asks
    clock["now"] = 4.5
    assert view.is_on()
    clock["now"] = 6.0
    assert not view.is_on()


def test_the_latest_image_comes_with_the_square_and_the_faces():
    view = CameraView()
    view.switch(True)
    assert view.latest() is None
    view.keep(FULL, FOUND)
    latest = view.latest()
    assert (latest["width"], latest["height"]) == (320, 180)
    assert latest["roi"] == [100, 40, 82, 82]
    assert latest["faces"][0]["score"] == 0.9
    assert base64.b64decode(latest["png"]).startswith(b"\x89PNG")


def test_the_page_routes():
    app, view = FastAPI(), CameraView()
    add_routes(app, None, TrackingFacts(), threading.Event(), view)
    client = TestClient(app)
    assert client.get("/camera/latest").status_code == 404
    assert client.post("/camera", json={"on": True}).json() == {"on": True}
    view.keep(FULL, FOUND)
    assert client.get("/camera/latest").json()["width"] == 320
    assert client.post("/camera", json={"on": False}).json() == {"on": False}
