import numpy as np


def unit_vector(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)

    if length < 1e-8:
        raise ValueError("Cannot normalize a zero-length vector")

    return vector / length


def common_tangent(
    fixed: np.ndarray,
    movable: np.ndarray,
) -> np.ndarray:
    t_fixed = unit_vector(fixed[1] - fixed[0])
    t_movable = unit_vector(movable[1] - movable[0])

    if np.dot(t_fixed, t_movable) < 0:
        t_movable = -t_movable

    return unit_vector(t_fixed + t_movable)


def gap_segment(
    fixed: np.ndarray,
    movable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure separation along a common normal within overlapping segments."""

    fixed = np.asarray(fixed, dtype=np.float64)
    movable = np.asarray(movable, dtype=np.float64)

    tangent = common_tangent(fixed, movable)

    fixed_projection = fixed @ tangent
    movable_projection = movable @ tangent

    lower = max(
        fixed_projection.min(),
        movable_projection.min(),
    )

    upper = min(
        fixed_projection.max(),
        movable_projection.max(),
    )

    if upper <= lower:
        raise ValueError("Sheave boundaries do not overlap")

    station = (lower + upper) / 2

    def point_at_station(line):
        start, end = line
        direction = end - start

        fraction = (
            station - np.dot(start, tangent)
        ) / np.dot(direction, tangent)

        return start + fraction * direction

    return (
        point_at_station(fixed),
        point_at_station(movable),
    )

