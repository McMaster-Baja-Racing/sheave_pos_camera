import cv2
import numpy as np

from registration import (
    detect_landmarks,
    estimate_similarity,
    register_frame,
    stabilize_frame,
)


def make_points():
    return np.array([
        [x, y]
        for x in (40, 80, 120, 160)
        for y in (40, 80, 120, 160)
    ], dtype=np.float32)


def test_similarity_transform():
    reference = make_points()

    expected = cv2.getRotationMatrix2D(
        (100, 100), 5, 1.05
    )

    expected[:, 2] += [12, -8]

    current = cv2.transform(
        reference.reshape(-1, 1, 2),
        expected,
    ).reshape(-1, 2)

    result = estimate_similarity(reference, current)

    assert result is not None

    assert np.allclose(
        result.matrix, expected, atol=0.001
    )


def test_reject_outliers():
    reference = make_points()
    current = reference + np.array([12, -8])

    current[:3] += [80, 60]

    result = estimate_similarity(
        reference, current
    )

    assert result is not None
    assert len(result.reference_points) == 13

    assert np.allclose(
        result.matrix,
        [[1, 0, 12], [0, 1, -8]],
        atol=0.001,
    )


def test_insufficient_landmarks():
    reference = make_points()[:4]

    result = estimate_similarity(
        reference,
        reference + 10,
    )

    assert result is None


def test_uniform_image():
    gray = np.full(
        (200, 200), 100, dtype=np.uint8
    )

    points = detect_landmarks(
        gray, [[0, 0, 200, 200]]
    )

    assert len(points) == 0


def test_register_translated_frame():
    reference = np.zeros(
        (240, 320), dtype=np.uint8
    )

    rng = np.random.default_rng(42)

    for x, y in rng.integers(
        [40, 40], [280, 200], size=(80, 2)
    ):
        cv2.circle(
            reference,
            (int(x), int(y)),
            4,
            200,
            -1,
        )

    expected = np.array([
        [1, 0, 12],
        [0, 1, -8],
    ], dtype=np.float32)

    current = cv2.warpAffine(
        reference, expected, (320, 240)
    )

    points = detect_landmarks(
        reference, [[20, 20, 300, 220]]
    )

    result = register_frame(
        reference,
        current,
        points,
    )

    assert result is not None

    assert np.allclose(
        result.matrix, expected, atol=0.5
    )

    stabilized = stabilize_frame(
        current, result
    )

    error = np.abs(
        reference.astype(float)
        - stabilized.astype(float)
    )

    assert error.mean() < 2.0