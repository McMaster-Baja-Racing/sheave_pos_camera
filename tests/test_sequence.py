from dataclasses import replace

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