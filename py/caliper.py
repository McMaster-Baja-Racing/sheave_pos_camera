import cv2
import numpy as np

def sample_caliper(
    gray: np.ndarray,
    line: np.ndarray,
    radius: int = 40,
    num_samples: int = 100,
):

    gray = np.asarray(gray)
    line = np.asarray(line, dtype=np.float32)

    if gray.ndim != 2 or line.shape != (2, 2):
        raise ValueError(
            "Expected grayscale image and two (x, y) endpoints"
        )

    if radius < 2 or num_samples < 2:
        raise ValueError("Caliper dimensions are too small")

    if not np.isfinite(line).all():
        raise ValueError("Line coordinates must be finite")

    start, end = line

    direction = end - start
    length = np.linalg.norm(direction)

    if length < 5:
        raise ValueError("Reference line is too short")

    tangent = direction / length

    normal = np.array(
        [-tangent[1], tangent[0]],
        dtype=np.float32,
    )

    along = np.linspace(
        0.1, 0.9, num_samples,
        dtype=np.float32,
    )

    offsets = np.arange(
        -radius, radius + 1,
        dtype=np.float32,
    )

    # Generate positions along the reference boundary.
    base = start + along[:, None] * direction

    # Extend each position perpendicular to the boundary.
    coords = (
        base[None, :, :]
        + offsets[:, None, None] * normal
    )

    map_x = coords[:, :, 0].copy()
    map_y = coords[:, :, 1].copy()

    height, width = gray.shape

    if (
        np.any(map_x < 0)
        or np.any(map_x > width - 1)
        or np.any(map_y < 0)
        or np.any(map_y > height - 1)
    ):
        raise ValueError("Caliper extends outside the image")

    patch = cv2.remap(
        gray.astype(np.float32, copy=False),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
    )

    return offsets, patch, normal

def calculate_profile(
    patch: np.ndarray,
    sigma: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate median intensity, smoothed intensity and gradient profiles."""

    profile = np.median(patch, axis=1).astype(np.float32)

    smoothed = cv2.GaussianBlur(
        profile[None, :],
        (0, 0),
        sigmaX=sigma,
    ).ravel()

    gradient = np.gradient(smoothed)

    return profile, smoothed, gradient

def find_edge_candidates(
    gradient: np.ndarray,
    max_candidates: int = 5,
) -> np.ndarray:
    """Return local gradient peak indices ranked by absolute strength."""

    strength = np.abs(gradient)

    peaks = np.flatnonzero(
        (strength[1:-1] > strength[:-2])
        & (strength[1:-1] >= strength[2:])
    ) + 1

    ranked = peaks[np.argsort(strength[peaks])[::-1]]

    return ranked[:max_candidates]