import numpy as np

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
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