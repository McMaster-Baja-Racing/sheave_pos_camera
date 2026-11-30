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
    min_strength: float = 0.0,
    polarity: int = 0,
) -> np.ndarray:
    """Return gradient peaks satisfying strength and polarity constraints."""

    if polarity not in (-1, 0, 1):
        raise ValueError("Polarity must be -1, 0, or 1")

    if not np.isfinite(min_strength) or min_strength < 0:
        raise ValueError("Minimum strength must be finite and non-negative")

    if max_candidates < 1:
        raise ValueError("At least one candidate must be requested")

    strength = np.abs(gradient)

    peaks = np.flatnonzero(
        (strength[1:-1] > strength[:-2])
        & (strength[1:-1] >= strength[2:])
    ) + 1

    peaks = peaks[strength[peaks] >= min_strength]

    if polarity != 0:
        peaks = peaks[gradient[peaks] * polarity > 0]

    ranked = peaks[np.argsort(strength[peaks])[::-1]]

    return ranked[:max_candidates]

def refine_edge_positions(
    gradient: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    """Refine gradient peak indices using quadratic interpolation."""

    strength = np.abs(gradient).astype(np.float64)
    refined = np.asarray(candidates, dtype=np.float64).copy()

    for i, index in enumerate(candidates):
        if index <= 0 or index >= len(strength) - 1:
            continue

        left = strength[index - 1]
        center = strength[index]
        right = strength[index + 1]

        denominator = left - 2 * center + right

        if denominator >= -1e-8:
            continue

        delta = (left - right) / (2 * denominator)

        if abs(delta) <= 0.5:
            refined[i] += delta

    return refined

def rim_evidence(
    gradient: np.ndarray,
    index: int,
    min_width_px: float = 3.0,
    max_width_px: float = 20.0,
) -> float | None:
    strength = abs(float(gradient[index]))
    polarity = int(np.sign(gradient[index]))

    if strength == 0:
        return None

    partners = find_edge_candidates(
        gradient,
        max_candidates=len(gradient),
        polarity=-polarity,
    )

    best = None

    for partner in partners:
        distance = polarity * (partner - index)

        if not min_width_px <= distance <= max_width_px:
            continue

        partner_strength = abs(float(gradient[partner]))

        score = (
            min(strength, partner_strength)
            / max(strength, partner_strength)
        )

        if best is None or score > best:
            best = score

    if best is not None:
        return best

    search_end = index + polarity * max_width_px

    if not 1 <= search_end <= len(gradient) - 2:
        return None

    return 0.0