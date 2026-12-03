import pytest

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
    save_config,
    load_config,
    validate_config,
)


def make_config():
    return TrackerConfig(
        source_video="test.mp4",
        frame_index=0,
        image_size=[640, 480],
        primary=ClutchConfig(
            roi=[300, 40, 620, 380],
            fixed=CaliperConfig(
                line=[[340, 120], [580, 120]]
            ),
            movable=CaliperConfig(
                line=[[340, 250], [580, 250]]
            ),
        ),
        secondary=ClutchConfig(
            roi=[10, 40, 280, 380],
            fixed=CaliperConfig(
                line=[[40, 120], [250, 120]]
            ),
            movable=CaliperConfig(
                line=[[40, 250], [250, 250]]
            ),
        ),
    )


def test_config_roundtrip(tmp_path):
    original = make_config()
    path = tmp_path / "setup.json"

    save_config(original, path)
    restored = load_config(path)

    assert original == restored


def test_invalid_roi():
    config = make_config()
    config.primary.roi = [300, 40, 700, 380]

    with pytest.raises(ValueError):
        validate_config(config)


def test_invalid_reference_line():
    config = make_config()
    config.primary.fixed.line = [[340, 120], [340, 120]]

    with pytest.raises(ValueError):
        validate_config(config)


def test_caliper_outside_roi():
    config = make_config()
    config.primary.fixed.radius = 100

    with pytest.raises(ValueError):
        validate_config(config)


def test_independent_caliper_parameters(tmp_path):
    config = make_config()

    config.primary.fixed.polarity = -1
    config.primary.movable.polarity = 1
    config.secondary.fixed.min_strength = 6.0

    path = tmp_path / "setup.json"

    save_config(config, path)
    restored = load_config(path)

    assert restored.primary.fixed.polarity == -1
    assert restored.primary.movable.polarity == 1
    assert restored.secondary.fixed.min_strength == 6.0
    assert restored.secondary.movable.min_strength == 0.0
    
def test_gap_constraints_roundtrip(tmp_path):
    config = make_config()

    config.primary.min_gap_px = 50
    config.primary.max_gap_px = 200
    config.primary.max_gap_change_px = 15

    path = tmp_path / "setup.json"

    save_config(config, path)
    restored = load_config(path)

    assert restored == config


def test_invalid_gap_constraints():
    config = make_config()

    config.primary.min_gap_px = 200
    config.primary.max_gap_px = 100

    with pytest.raises(ValueError):
        validate_config(config)

def test_rim_parameters_roundtrip(tmp_path):
    config = make_config()

    config.secondary.fixed.rim_weight = 0.75
    config.secondary.fixed.rim_min_width_px = 4
    config.secondary.fixed.rim_max_width_px = 24

    path = tmp_path / "setup.json"

    save_config(config, path)
    restored = load_config(path)

    assert restored == config

def test_invalid_rim_parameters():
    config = make_config()

    config.primary.fixed.rim_min_width_px = 20
    config.primary.fixed.rim_max_width_px = 5

    with pytest.raises(ValueError):
        validate_config(config)

def test_partial_tracking_roundtrip(tmp_path):
    config = make_config()
    config.primary.partial_min_strength = 5.0

    path = tmp_path / "setup.json"

    save_config(config, path)
    restored = load_config(path)

    assert restored == config


def test_invalid_partial_tracking_threshold():
    config = make_config()
    config.primary.partial_min_strength = -1

    with pytest.raises(ValueError):
        validate_config(config)

def test_recovery_config_roundtrip(tmp_path):
    config = make_config()
    config.primary.recovery_max_radius = 60

    path = tmp_path / "setup.json"

    save_config(config, path)
    restored = load_config(path)

    assert restored == config


def test_invalid_recovery_radius():
    config = make_config()
    config.primary.recovery_max_radius = 10

    with pytest.raises(ValueError):
        validate_config(config)

def test_recovery_strength_roundtrip(tmp_path):
    config = make_config()
    config.primary.recovery_min_strength = 7.0

    path = tmp_path / "setup.json"

    save_config(config, path)

    assert load_config(path) == config


def test_invalid_recovery_strength():
    config = make_config()
    config.primary.recovery_min_strength = -1

    with pytest.raises(ValueError):
        validate_config(config)
    
def test_orientation_config_roundtrip(tmp_path):
    config = make_config()

    config.primary.fixed.orientation_max_change_deg = 6.0

    path = tmp_path / "setup.json"

    save_config(config, path)

    assert load_config(path) == config


def test_invalid_orientation_limit():
    config = make_config()

    config.primary.fixed.orientation_max_change_deg = -1

    with pytest.raises(ValueError):
        validate_config(config)