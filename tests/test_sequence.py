from dataclasses import replace
import pytest

import numpy as np

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
)

from sequence import track_step


def make_clutch():
    return ClutchConfig(
        roi=[10, 20, 190, 190],
        fixed=CaliperConfig(
            line=[[30, 68], [170, 68]],
            radius=15,
            polarity=1,
            min_strength=5,
        ),
        movable=CaliperConfig(
            line=[[30, 132], [170, 132]],
            radius=15,
            polarity=-1,
            min_strength=5,
        ),
    )


def make_setup():
    return TrackerConfig(
        source_video="test.mp4",
        frame_index=0,
        image_size=[200, 200],
        primary=make_clutch(),
        secondary=make_clutch(),
    )


def make_frame(fixed=70, movable=130):
    frame = np.full(
        (200, 200, 3), 30, dtype=np.uint8
    )

    frame[fixed:movable] = 200

    return frame


def test_tracking_follows_movement():
    original = make_setup()
    state = original

    for displacement in (0, 8, 16, 24, 32):
        frame = make_frame(
            movable=130 + displacement
        )

        measurements, state, blocked = track_step(
            frame,
            state,
        )

        assert not blocked

        assert np.isclose(
            measurements["primary"].gap_px,
            60 + displacement,
            atol=0.1,
        )

    assert original.primary.movable.line == [
        [30, 132], [170, 132]
    ]


def test_reference_line_does_not_shrink():
    state = make_setup()

    initial_line = np.asarray(
        state.primary.movable.line
    )

    initial_length = np.linalg.norm(
        initial_line[1] - initial_line[0]
    )

    for _ in range(20):
        _, state, _ = track_step(
            make_frame(),
            state,
        )

    final_line = np.asarray(
        state.primary.movable.line
    )

    final_length = np.linalg.norm(
        final_line[1] - final_line[0]
    )

    assert np.isclose(
        initial_length,
        final_length,
    )


def test_missing_measurement_preserves_state():
    state = make_setup()

    frame = np.full(
        (200, 200, 3), 30, dtype=np.uint8
    )

    measurements, next_state, blocked = track_step(
        frame,
        state,
    )

    assert measurements["primary"].gap_px is None
    assert measurements["secondary"].gap_px is None
    assert next_state == state
    assert not blocked


def test_roi_boundary_blocks_update():
    state = make_setup()

    state = replace(
        state,
        primary=replace(
            state.primary,
            roi=[10, 20, 190, 150],
        ),
    )

    measurements, next_state, blocked = track_step(
        make_frame(movable=140),
        state,
    )

    assert measurements["primary"].gap_px is not None
    assert "primary" in blocked
    assert "secondary" not in blocked

    assert next_state.primary == state.primary
    assert next_state.secondary != state.secondary
    
@pytest.mark.parametrize(
    "role, fixed, movable",
    [
        ("fixed", 74, 200),
        ("movable", 0, 126),
    ],
)
def test_independent_boundary_tracking(
    role, fixed, movable
):
    state = make_setup()
    state.primary.partial_min_strength = 5

    measurements, next_state, blocked = track_step(
        make_frame(fixed=fixed, movable=movable),
        state,
    )

    result = measurements["primary"]

    other = "movable" if role == "fixed" else "fixed"

    assert getattr(result, role) is not None
    assert getattr(result, other) is None
    assert result.gap_px is None
    assert result.segment is None
    assert not blocked

    assert (
        getattr(next_state.primary, role)
        != getattr(state.primary, role)
    )

    assert (
        getattr(next_state.primary, other)
        == getattr(state.primary, other)
    )
    
def test_recovery_finds_displaced_boundaries():
    state = make_setup()
    state.primary.recovery_max_radius = 40

    measurements, next_state, blocked = track_step(
        make_frame(fixed=100, movable=160),
        state,
    )

    result = measurements["primary"]

    assert result.fixed is not None
    assert result.movable is not None
    assert np.isclose(result.gap_px, 60, atol=0.1)
    assert not blocked

    assert next_state.primary.fixed.radius == 15
    assert next_state.primary.movable.radius == 15

    assert np.isclose(
        np.asarray(
            next_state.primary.fixed.line
        )[:, 1].mean(),
        99.5,
        atol=0.1,
    )

    assert np.isclose(
        np.asarray(
            next_state.primary.movable.line
        )[:, 1].mean(),
        159.5,
        atol=0.1,
    )

    measurements, _, blocked = track_step(
        make_frame(fixed=102, movable=162),
        next_state,
    )

    assert np.isclose(
        measurements["primary"].gap_px,
        60,
        atol=0.1,
    )
    assert not blocked


def test_recovery_disabled():
    state = make_setup()

    measurements, next_state, blocked = track_step(
        make_frame(fixed=100, movable=160),
        state,
    )

    assert measurements["primary"].gap_px is None
    assert next_state == state
    assert not blocked


def test_unsuccessful_recovery_preserves_state():
    state = make_setup()
    state.primary.recovery_max_radius = 40

    frame = np.full(
        (200, 200, 3), 30, dtype=np.uint8
    )

    measurements, next_state, blocked = track_step(
        frame,
        state,
    )

    assert measurements["primary"].gap_px is None
    assert next_state == state
    assert not blocked


def test_recovery_respects_roi():
    state = make_setup()
    state.primary.recovery_max_radius = 40
    state.primary.roi = [10, 20, 190, 150]

    measurements, next_state, blocked = track_step(
        make_frame(movable=160),
        state,
    )

    assert measurements["primary"].gap_px is None
    assert next_state.primary == state.primary


def test_recovery_respects_gap_constraints():
    state = make_setup()
    state.primary.recovery_max_radius = 40
    state.primary.max_gap_change_px = 5

    measurements, next_state, blocked = track_step(
        make_frame(movable=160),
        state,
    )

    assert measurements["primary"].gap_px is None
    assert next_state.primary == state.primary
    
@pytest.mark.parametrize(
    "threshold, recovered",
    [(2.5, True), (5.0, False)],
)
def test_recovery_rejects_weak_boundaries(
    threshold, recovered
):
    state = make_setup()
    state.primary.recovery_max_radius = 40
    state.primary.recovery_min_strength = threshold

    state.primary.fixed.min_strength = 2.5
    state.primary.movable.min_strength = 2.5

    frame = np.full(
        (200, 200, 3), 30, dtype=np.uint8
    )

    frame[100:160] = 42

    measurements, next_state, blocked = track_step(
        frame, state
    )

    result = measurements["primary"]

    assert (result.gap_px is not None) == recovered
    assert not blocked

    if recovered:
        assert np.isclose(result.gap_px, 60, atol=0.1)
    else:
        assert next_state.primary == state.primary