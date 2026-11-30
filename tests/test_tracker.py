import numpy as np

from config import CaliperConfig, ClutchConfig
from tracker import (
    EdgeMeasurement,
    measure_clutch,
    measure_edge_candidates,
    select_pair,
)


def make_clutch():
    return ClutchConfig(
        roi=[10, 20, 190, 180],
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


def test_measure_known_gap():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    gray[70:130] = 200

    result = measure_clutch(
        gray, make_clutch()
    )

    assert result.fixed is not None
    assert result.movable is not None
    assert result.gap_px is not None
    assert np.isclose(
        result.gap_px, 60, atol=0.1
    )


def test_missing_boundaries():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    result = measure_clutch(
        gray, make_clutch()
    )

    assert result.fixed is None
    assert result.movable is None
    assert result.gap_px is None
    assert result.segment is None

def make_candidate(config, offset, gradient):
    line = np.asarray(config.line, dtype=np.float64)

    return EdgeMeasurement(
        line=line + np.array([0, offset]),
        offset_px=offset,
        gradient=gradient,
        candidate_count=1,
    )


def test_multiple_edge_candidates():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    gray[62:] = 100
    gray[74:] = 220

    candidates = measure_edge_candidates(
        gray,
        make_clutch().fixed,
        np.array([0, 0]),
    )

    assert len(candidates) == 2

    positions = sorted(
        edge.offset_px for edge in candidates
    )

    assert np.allclose(
        positions,
        [-6.5, 5.5],
        atol=0.1,
    )


def test_prefer_nearby_weaker_candidate():
    config = make_clutch()

    fixed_candidates = [
        make_candidate(config.fixed, 12, 40),
        make_candidate(config.fixed, 1, 10),
    ]

    movable_candidates = [
        make_candidate(config.movable, 0, -30),
    ]

    result = select_pair(
        fixed_candidates,
        movable_candidates,
        config,
    )

    assert result.fixed is not None
    assert result.fixed.offset_px == 1


def test_joint_gap_constraint():
    config = make_clutch()
    config.min_gap_px = 55
    config.max_gap_px = 70

    fixed_candidates = [
        make_candidate(config.fixed, 12, 40),
        make_candidate(config.fixed, 1, 10),
    ]

    movable_candidates = [
        make_candidate(config.movable, -12, -40),
        make_candidate(config.movable, -1, -10),
    ]

    result = select_pair(
        fixed_candidates,
        movable_candidates,
        config,
    )

    assert result.fixed is not None
    assert result.movable is not None

    assert result.fixed.offset_px == 1
    assert result.movable.offset_px == -1
    assert np.isclose(result.gap_px, 62)


def test_reject_excessive_gap_change():
    config = make_clutch()
    config.max_gap_change_px = 5

    fixed_candidates = [
        make_candidate(config.fixed, 12, 40),
    ]

    movable_candidates = [
        make_candidate(config.movable, -12, -40),
    ]

    result = select_pair(
        fixed_candidates,
        movable_candidates,
        config,
    )

    assert result.gap_px is None
    assert result.fixed is None
    assert result.movable is None

    assert result.reason == "No admissible candidate pair"