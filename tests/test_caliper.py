import numpy as np

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
    refine_edge_positions,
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