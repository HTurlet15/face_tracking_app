from dataclasses import fields

import pytest

from face_tracking_app.settings import HELP, LIMITS, SettingsStore, TrackingSettings


def test_it_starts_from_the_defaults():
    assert SettingsStore().get() == TrackingSettings()


def test_a_change_builds_new_settings_and_leaves_the_old_ones_alone():
    store = SettingsStore()
    before = store.get()

    after = store.update({"look_below_face_deg": 12})

    assert after.look_below_face_deg == 12.0
    assert isinstance(after.look_below_face_deg, float)
    assert before.look_below_face_deg == 10.0


def test_a_whole_number_setting_stays_whole():
    assert SettingsStore().update({"crop_target_width_px": 128.0}).crop_target_width_px == 128
    with pytest.raises(ValueError, match="whole"):
        SettingsStore().update({"crop_target_width_px": 128.5})


@pytest.mark.parametrize(
    "changes",
    [
        {"no_such_setting": 1},
        {"alpha": "0.5"},
        {"alpha": True},
        {"alpha": 0},
        {"alpha": 1.5},
        {"tracking_period_s": 0.001},
        {"new_face_min_score": 0.1},
        {"kept_face_min_score": 0.7},  # above new_face_min_score: the hysteresis would be inverted
    ],
)
def test_a_wrong_change_changes_nothing(changes):
    store = SettingsStore()
    with pytest.raises(ValueError):
        store.update({"beta": 0.2, **changes})
    assert store.get() == TrackingSettings()


def test_reset_goes_back_to_the_defaults():
    store = SettingsStore()
    store.update({"alpha": 0.9})
    assert store.reset() == TrackingSettings()


def test_every_setting_has_limits_and_its_default_is_within_them():
    from dataclasses import asdict

    from face_tracking_app.settings import LIMITS

    defaults = asdict(TrackingSettings())
    assert set(LIMITS) == set(defaults)
    for name, value in defaults.items():
        lowest, highest = LIMITS[name]
        assert lowest <= value <= highest, name


def test_scores_can_change_together():
    settings = SettingsStore().update({"new_face_min_score": 0.8, "kept_face_min_score": 0.7})
    assert (settings.new_face_min_score, settings.kept_face_min_score) == (0.8, 0.7)


def test_every_setting_has_limits_and_a_line_of_help():
    names = {field.name for field in fields(TrackingSettings)}
    assert set(LIMITS) == names
    assert set(HELP) == names
