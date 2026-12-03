import numpy as np
import pytest

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
    refine_edge_positions,
    fit_caliper_boundary,
)

def test_known_edge():
    gray = np.full((120, 160), 30, dtype=np.uint8)
    gray[64:] = 200

    line = np.array([[20, 60], [140, 60]])

    offsets, patch, normal = sample_caliper(
        gray, line, radius=20
    )

    _, _, gradient = calculate_profile(patch)
    candidates = find_edge_candidates(gradient)

    assert patch.shape == (41, 100)
    assert np.allclose(normal, [0, 1])
    assert len(candidates) > 0
    assert abs(offsets[candidates[0]] - 3.5) <= 0.5


def test_localized_glare():
    gray = np.full((120, 160), 30, dtype=np.uint8)
    gray[64:] = 200
    gray[45:55, 65:85] = 255

    line = np.array([[20, 60], [140, 60]])

    offsets, patch, _ = sample_caliper(
        gray, line, radius=20
    )

    _, _, gradient = calculate_profile(patch)
    candidates = find_edge_candidates(gradient)

    assert len(candidates) > 0
    assert abs(offsets[candidates[0]] - 3.5) <= 0.5


def test_uniform_image():
    gray = np.full((120, 160), 30, dtype=np.uint8)
    line = np.array([[20, 60], [140, 60]])

    _, patch, _ = sample_caliper(
        gray, line, radius=20
    )

    _, _, gradient = calculate_profile(patch)

    assert len(find_edge_candidates(gradient)) == 0
    
def test_minimum_gradient_strength():
    gradient = np.array([0, 12, 0, -8, 0, 2, 0])

    candidates = find_edge_candidates(
        gradient, min_strength=5
    )

    assert np.array_equal(candidates, [1, 3])


def test_positive_polarity():
    gradient = np.array([0, 12, 0, -8, 0, 2, 0])

    candidates = find_edge_candidates(
        gradient, polarity=1
    )

    assert np.array_equal(candidates, [1, 5])


def test_negative_polarity():
    gradient = np.array([0, 12, 0, -8, 0, 2, 0])

    candidates = find_edge_candidates(
        gradient, polarity=-1
    )

    assert np.array_equal(candidates, [3])


def test_subpixel_localization():
    x = np.arange(5, dtype=np.float64)
    gradient = 10 - (x - 2.25) ** 2

    candidates = find_edge_candidates(gradient)
    refined = refine_edge_positions(gradient, candidates)

    assert candidates[0] == 2
    assert np.isclose(refined[0], 2.25)


def test_negative_subpixel_localization():
    x = np.arange(5, dtype=np.float64)
    gradient = -(10 - (x - 2.25) ** 2)

    candidates = find_edge_candidates(gradient)
    refined = refine_edge_positions(gradient, candidates)

    assert np.isclose(refined[0], 2.25)


def test_subpixel_known_edge():
    gray = np.full((120, 160), 30, dtype=np.uint8)
    gray[64:] = 200

    offsets, patch, _ = sample_caliper(
        gray, [[20, 60], [140, 60]], radius=20
    )

    _, _, gradient = calculate_profile(patch)

    candidates = find_edge_candidates(
        gradient, polarity=1
    )

    refined = refine_edge_positions(gradient, candidates)

    positions = np.interp(
        refined, np.arange(len(offsets)), offsets
    )

    assert np.isclose(positions[0], 3.5, atol=0.05)
    
def make_boundary_patch(angle_deg=4, polarity=1):
    line = np.array([
        [20., 60.],
        [140., 60.],
    ])

    y, x = np.indices((120, 160))

    slope = np.tan(np.radians(angle_deg))
    edge = 64 + slope * (x - 80)

    gray = 30 + 170 * np.clip(
        y - edge + 0.5, 0, 1
    )

    if polarity == -1:
        gray = 230 - gray

    offsets, patch, _ = sample_caliper(
        gray,
        line,
        radius=20,
    )

    return offsets, patch, line


@pytest.mark.parametrize(
    "angle, polarity",
    [(0, 1), (4, 1), (-6, -1)],
)
def test_fit_boundary_angle(angle, polarity):
    offsets, patch, line = make_boundary_patch(
        angle, polarity
    )

    result = fit_caliper_boundary(
        offsets, patch, line, 4, polarity
    )

    assert result is not None

    assert np.isclose(
        result.angle_change_deg, angle, atol=0.3
    )

    assert np.isclose(
        result.offset_px, 4, atol=0.2
    )

    assert result.inlier_fraction > 0.95
    assert result.rms_error_px < 0.5

    x = np.array([32, 128])

    expected = np.column_stack([
        x,
        64 + np.tan(np.radians(angle)) * (x - 80),
    ])

    assert np.allclose(
        result.line, expected, atol=0.4
    )


def test_fit_boundary_rejects_outliers():
    offsets, patch, line = make_boundary_patch()

    patch[:, 40:60] = np.where(
        offsets[:, None] >= -5,
        200,
        30,
    )

    result = fit_caliper_boundary(
        offsets, patch, line, 4, 1
    )

    assert result is not None

    assert np.isclose(
        result.angle_change_deg, 4, atol=0.3
    )

    assert np.isclose(
        result.offset_px, 4, atol=0.2
    )

    assert 0.75 <= result.inlier_fraction <= 0.85


def test_fit_boundary_rejects_uniform_patch():
    offsets, patch, line = make_boundary_patch()

    patch[:] = 30

    assert fit_caliper_boundary(
        offsets, patch, line, 4, 1
    ) is None


def test_fit_boundary_requires_spatial_coverage():
    offsets, patch, line = make_boundary_patch()

    patch[:, :20] = 30
    patch[:, 80:] = 30

    assert fit_caliper_boundary(
        offsets, patch, line, 4, 1
    ) is None


def test_fit_boundary_respects_polarity():
    offsets, patch, line = make_boundary_patch()

    assert fit_caliper_boundary(
        offsets, patch, line, 4, -1
    ) is None