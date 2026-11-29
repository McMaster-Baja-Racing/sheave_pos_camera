import numpy as np
import pytest

from geometry import gap_segment


def test_parallel_gap():
    fixed = np.array([[10, 20], [100, 20]])
    movable = np.array([[10, 70], [100, 70]])

    start, end = gap_segment(fixed, movable)

    assert np.isclose(
        np.linalg.norm(end - start), 50
    )


def test_translation_invariance():
    fixed = np.array([[10, 20], [100, 20]])
    movable = np.array([[10, 70], [100, 70]])

    translation = np.array([25, -13])

    start, end = gap_segment(fixed, movable)

    shifted_start, shifted_end = gap_segment(
        fixed + translation,
        movable[::-1] + translation,
    )

    assert np.allclose(
        shifted_end - shifted_start,
        end - start,
    )


def test_nonparallel_boundaries():
    fixed = np.array([[0, 0], [10, 2]])
    movable = np.array([[0, 12], [10, 10]])

    start, end = gap_segment(fixed, movable)

    assert np.allclose(start, [5, 1])
    assert np.allclose(end, [5, 11])
    assert np.isclose(
        np.linalg.norm(end - start), 10
    )


def test_nonoverlapping_boundaries():
    fixed = np.array([[0, 0], [10, 0]])
    movable = np.array([[20, 50], [30, 50]])

    with pytest.raises(ValueError):
        gap_segment(fixed, movable)