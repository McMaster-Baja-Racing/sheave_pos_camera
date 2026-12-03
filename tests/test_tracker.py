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

def test_rim_scoring_rejects_competing_edge():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    gray[64:72] = 180
    gray[80:130] = 200

    config = make_clutch()

    config.fixed.line = [
        [30, 79],
        [170, 79],
    ]

    config.fixed.radius = 25

    baseline = measure_clutch(gray, config)

    assert baseline.fixed is not None

    assert np.isclose(
        baseline.fixed.line[:, 1].mean(),
        79.5,
        atol=0.5,
    )

    config.fixed.rim_weight = 0.75
    config.fixed.rim_min_width_px = 3
    config.fixed.rim_max_width_px = 12

    result = measure_clutch(gray, config)

    assert result.fixed is not None

    assert np.isclose(
        result.fixed.line[:, 1].mean(),
        63.5,
        atol=0.5,
    )

    assert result.fixed.rim_score > 0.9

    assert np.isclose(
        result.gap_px, 66, atol=0.5
    )

def test_weak_rim_does_not_override_strong_edge():
    config = make_clutch()
    config.movable.radius = 25
    config.movable.rim_weight = 0.75

    fixed = make_candidate(config.fixed, 0, 25)

    strong = make_candidate(config.movable, -1, -25)
    strong.rim_score = 0.045

    weak = make_candidate(config.movable, -9, -2.5)
    weak.rim_score = 0.707

    result = select_pair(
        [fixed],
        [strong, weak],
        config,
    )

    assert result.movable is strong

def test_partial_tracking_disabled():
    config = make_clutch()

    fixed = make_candidate(config.fixed, 2, 20)

    result = select_pair([fixed], [], config)

    assert result.fixed is None
    assert result.gap_px is None


def test_partial_tracking_rejects_ambiguity():
    config = make_clutch()
    config.partial_min_strength = 5

    candidates = [
        make_candidate(config.fixed, 2, 20),
        make_candidate(config.fixed, 4, 18),
    ]

    result = select_pair(candidates, [], config)

    assert result.fixed is None
    assert result.movable is None
    assert result.gap_px is None


def test_partial_tracking_preserves_joint_constraints():
    config = make_clutch()
    config.partial_min_strength = 5
    config.max_gap_change_px = 5

    fixed = make_candidate(config.fixed, 12, 40)
    movable = make_candidate(config.movable, -12, -40)

    result = select_pair([fixed], [movable], config)

    assert result.fixed is None
    assert result.movable is None
    assert result.gap_px is None
    
def make_sloped_boundary(polarity=1):
    config = make_clutch().fixed

    y, x = np.indices((200, 200))

    edge = 72 + np.tan(
        np.radians(4)
    ) * (x - 100)

    gray = 30 + 170 * np.clip(
        y - edge + 0.5, 0, 1
    )

    if polarity == -1:
        gray = 230 - gray

    origin = np.array([10, 20])

    return gray[20:180, 10:190], config, origin


def test_orientation_disabled():
    gray, config, origin = make_sloped_boundary()

    candidates = measure_edge_candidates(
        gray, config, origin
    )

    assert candidates

    result = candidates[0]

    assert result.angle_change_deg is None

    assert np.isclose(
        result.line[0, 1],
        result.line[1, 1],
    )


def test_orientation_refines_boundary():
    gray, config, origin = make_sloped_boundary()

    config.orientation_max_change_deg = 6.0

    candidates = measure_edge_candidates(
        gray, config, origin
    )

    assert candidates

    result = candidates[0]

    assert result.angle_change_deg is not None

    assert np.isclose(
        result.angle_change_deg, 4, atol=0.3
    )

    assert np.isclose(
        result.offset_px, 4, atol=0.2
    )

    x = np.array([44, 156])

    expected = np.column_stack([
        x,
        72 + np.tan(np.radians(4)) * (x - 100),
    ])

    assert np.allclose(
        result.line, expected, atol=0.4
    )


def test_orientation_falls_back_when_angle_exceeds_limit():
    gray, config, origin = make_sloped_boundary()

    baseline = measure_edge_candidates(
        gray, config, origin
    )[0]

    config.orientation_max_change_deg = 1.0

    result = measure_edge_candidates(
        gray, config, origin
    )[0]

    assert result.angle_change_deg is None

    assert np.allclose(
        result.line, baseline.line
    )

    assert result.offset_px == baseline.offset_px


def test_orientation_infers_candidate_polarity():
    gray, config, origin = make_sloped_boundary(
        polarity=-1
    )

    config.polarity = 0
    config.orientation_max_change_deg = 6.0

    candidates = measure_edge_candidates(
        gray, config, origin
    )

    assert candidates

    result = candidates[0]

    assert result.gradient < 0
    assert result.angle_change_deg is not None

    assert np.isclose(
        result.angle_change_deg, 4, atol=0.3
    )