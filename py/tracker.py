import argparse
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
    refine_edge_positions,
)

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
    load_config,
)

from geometry import gap_segment
from video import load_frame


@dataclass
class EdgeMeasurement:
    line: np.ndarray
    offset_px: float
    gradient: float
    candidate_count: int


@dataclass
class ClutchMeasurement:
    fixed: EdgeMeasurement | None
    movable: EdgeMeasurement | None
    gap_px: float | None
    segment: tuple[np.ndarray, np.ndarray] | None
    reason: str | None = None
    
def measure_edge(
    gray: np.ndarray,
    config: CaliperConfig,
    origin: np.ndarray,
) -> EdgeMeasurement | None:
    line = np.asarray(config.line, dtype=np.float64)
    local_line = line - origin

    offsets, patch, normal = sample_caliper(
        gray,
        local_line,
        radius=config.radius,
        num_samples=config.num_samples,
    )

    _, _, gradient = calculate_profile(
        patch,
        sigma=config.sigma,
    )

    candidates = find_edge_candidates(
        gradient,
        max_candidates=config.max_candidates,
        min_strength=config.min_strength,
        polarity=config.polarity,
    )

    if len(candidates) == 0:
        return None

    refined = refine_edge_positions(
        gradient,
        candidates,
    )

    candidate_offsets = np.interp(
        refined,
        np.arange(len(offsets)),
        offsets,
    )

    offset = float(candidate_offsets[0])

    start, end = line
    direction = end - start

    sampled_line = np.array([
        start + 0.1 * direction,
        start + 0.9 * direction,
    ])

    detected_line = sampled_line + offset * normal

    return EdgeMeasurement(
        line=detected_line,
        offset_px=offset,
        gradient=float(gradient[candidates[0]]),
        candidate_count=len(candidates),
    )
    
def measure_clutch(
    gray: np.ndarray,
    config: ClutchConfig,
) -> ClutchMeasurement:
    x1, y1, x2, y2 = config.roi

    cropped = gray[y1:y2, x1:x2]
    origin = np.array([x1, y1])

    fixed = measure_edge(
        cropped, config.fixed, origin
    )

    movable = measure_edge(
        cropped, config.movable, origin
    )

    if fixed is None or movable is None:
        return ClutchMeasurement(
            fixed=fixed,
            movable=movable,
            gap_px=None,
            segment=None,
            reason="Missing sheave boundary",
        )

    try:
        segment = gap_segment(
            fixed.line,
            movable.line,
        )
    except ValueError as error:
        return ClutchMeasurement(
            fixed=fixed,
            movable=movable,
            gap_px=None,
            segment=None,
            reason=str(error),
        )

    displacement = segment[1] - segment[0]

    expected_direction = (
        np.mean(config.movable.line, axis=0)
        - np.mean(config.fixed.line, axis=0)
    )

    if np.dot(displacement, expected_direction) <= 0:
        return ClutchMeasurement(
            fixed=fixed,
            movable=movable,
            gap_px=None,
            segment=None,
            reason="Invalid sheave ordering",
        )

    return ClutchMeasurement(
        fixed=fixed,
        movable=movable,
        gap_px=float(np.linalg.norm(displacement)),
        segment=segment,
    )
    
def measure_frame(
    frame: np.ndarray,
    config: TrackerConfig,
) -> dict[str, ClutchMeasurement]:
    height, width = frame.shape[:2]

    if [width, height] != config.image_size:
        raise ValueError(
            "Frame dimensions do not match configuration"
        )

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    return {
        "primary": measure_clutch(
            gray, config.primary
        ),
        "secondary": measure_clutch(
            gray, config.secondary
        ),
    }
    
def show_measurements(
    frame: np.ndarray,
    config: TrackerConfig,
    measurements: dict[str, ClutchMeasurement],
) -> None:
    fig, ax = plt.subplots(figsize=(14, 9))

    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    for name, color in (
        ("primary", "red"),
        ("secondary", "deepskyblue"),
    ):
        clutch = getattr(config, name)
        result = measurements[name]

        for edge in (clutch.fixed, clutch.movable):
            line = np.asarray(edge.line)

            ax.plot(
                line[:, 0],
                line[:, 1],
                color=color,
                linestyle="--",
                alpha=0.5,
            )

        for edge in (result.fixed, result.movable):
            if edge is None:
                continue

            ax.plot(
                edge.line[:, 0],
                edge.line[:, 1],
                color=color,
                linewidth=2,
            )

        if result.segment is None:
            continue

        start, end = result.segment
        midpoint = (start + end) / 2

        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="yellow",
            linewidth=2,
            marker="o",
            markersize=3,
        )

        ax.text(
            midpoint[0],
            midpoint[1],
            f"{name}: {result.gap_px:.2f} px",
            color="yellow",
            bbox={"facecolor": "black", "alpha": 0.7},
        )

    ax.set_title("CVT sheave gap measurements")

    plt.tight_layout()
    plt.show()
    
def main():
    parser = argparse.ArgumentParser(
        description="Measure CVT sheave gaps on a reference frame"
    )

    parser.add_argument("video")
    parser.add_argument("--config", required=True)

    args = parser.parse_args()

    config = load_config(args.config)

    frame = load_frame(
        args.video,
        config.frame_index,
    )

    measurements = measure_frame(frame, config)

    for name, result in measurements.items():
        print(f"\n{name.upper()}")

        for role, edge in (
            ("Fixed", result.fixed),
            ("Movable", result.movable),
        ):
            if edge is None:
                print(f"{role}: not detected")
                continue

            print(
                f"{role}: "
                f"offset={edge.offset_px:.3f}px, "
                f"gradient={edge.gradient:.2f}, "
                f"candidates={edge.candidate_count}"
            )

        if result.gap_px is None:
            print(f"Gap: unavailable ({result.reason})")
        else:
            print(f"Gap: {result.gap_px:.3f}px")

    show_measurements(
        frame,
        config,
        measurements,
    )


if __name__ == "__main__":
    main()