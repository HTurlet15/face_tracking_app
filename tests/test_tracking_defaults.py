"""The pieces in tracking/ have defaults of their own, to be used alone: they match the app's."""

from face_tracking_app.settings import TrackingSettings
from face_tracking_app.tracking.associate import FacePresence
from face_tracking_app.tracking.predict_correct import AlphaBetaFilter


def test_the_filter_defaults_match_the_settings():
    face_filter, settings = AlphaBetaFilter(), TrackingSettings()
    assert (face_filter.alpha, face_filter.beta, face_filter.max_jump_m) == (
        settings.alpha,
        settings.beta,
        settings.max_jump_m,
    )


def test_the_presence_defaults_match_the_settings():
    presence, settings = FacePresence(), TrackingSettings()
    assert (
        presence.enter_score,
        presence.stay_score,
        presence.face_present_after_s,
        presence.face_lost_after_s,
    ) == (
        settings.enter_score,
        settings.stay_score,
        settings.face_present_after_s,
        settings.face_lost_after_s,
    )
