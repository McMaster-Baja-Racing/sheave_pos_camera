from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    matrix: np.ndarray
    reference_points: np.ndarray
    current_points: np.ndarray


def detect_landmarks(
    gray: np.ndarray,
    regions: list[list[int]],
    max_corners: int = 200,
) -> np.ndarray:
    mask = np.zeros(gray.shape, dtype=np.uint8)

    for x1, y1, x2, y2 in regions:
        mask[y1:y2, x1:x2] = 255

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=12,
        mask=mask,
        blockSize=7,
    )

    if points is None:
        return np.empty((0, 2), dtype=np.float32)

    return points.reshape(-1, 2)


def estimate_similarity(
    reference: np.ndarray,
    current: np.ndarray,
    min_inliers: int = 8,
    min_inlier_ratio: float = 0.6,
) -> Registration | None:
    if len(reference) < min_inliers:
        return None

    matrix, inliers = cv2.estimateAffinePartial2D(
        reference,
        current,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )

    if matrix is None or inliers is None:
        return None

    if not np.isfinite(matrix).all():
        return None

    valid = inliers.ravel().astype(bool)

    if (
        valid.sum() < min_inliers
        or valid.mean() < min_inlier_ratio
    ):
        return None

    scale = np.hypot(
        matrix[0, 0],
        matrix[1, 0],
    )

    if not 0.8 <= scale <= 1.25:
        return None

    return Registration(
        matrix=matrix,
        reference_points=reference[valid],
        current_points=current[valid],
    )


def register_frame(
    reference_gray: np.ndarray,
    current_gray: np.ndarray,
    reference_points: np.ndarray,
    max_fb_error: float = 1.5,
) -> Registration | None:
    if len(reference_points) < 8:
        return None

    points = reference_points.reshape(-1, 1, 2)

    lk_params = {
        "winSize": (31, 31),
        "maxLevel": 3,
        "criteria": (
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    }

    forward, status, _ = cv2.calcOpticalFlowPyrLK(
        reference_gray,
        current_gray,
        points,
        None,
        **lk_params,
    )

    if forward is None or status is None:
        return None

    valid = status.ravel().astype(bool)
    valid &= np.isfinite(forward).all(axis=(1, 2))

    original = points[valid]
    tracked = forward[valid]

    if len(original) < 8:
        return None

    backward, status_back, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        reference_gray,
        tracked,
        None,
        **lk_params,
    )

    if backward is None or status_back is None:
        return None

    fb_error = np.linalg.norm(
        original - backward,
        axis=2,
    ).ravel()

    valid = status_back.ravel().astype(bool)
    valid &= fb_error <= max_fb_error

    return estimate_similarity(
        original[valid].reshape(-1, 2),
        tracked[valid].reshape(-1, 2),
    )


def stabilize_frame(
    frame: np.ndarray,
    registration: Registration,
) -> np.ndarray:
    height, width = frame.shape[:2]

    return cv2.warpAffine(
        frame,
        registration.matrix,
        (width, height),
        flags=(
            cv2.INTER_LINEAR
            | cv2.WARP_INVERSE_MAP
        ),
    )