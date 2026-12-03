import argparse
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt

import logging

from geometry import gap_segment
from video import load_frame

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
    refine_edge_positions,
    rim_evidence,
    fit_caliper_boundary,
)

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
    load_config,
)

@dataclass
class EdgeMeasurement:
    line: np.ndarray
    offset_px: float
    gradient: float
    candidate_count: int
    rim_score: float | None = None
    angle_change_deg: float | None = None

@dataclass
class ClutchMeasurement:
    fixed: EdgeMeasurement | None
    movable: EdgeMeasurement | None
    gap_px: float | None
    segment: tuple[np.ndarray, np.ndarray] | None
    reason: str | None = None
    
def sampled_segment(line: np.ndarray) -> np.ndarray:
    start, end = line
    direction = end - start

    return np.array([
        start + 0.1 * direction,
        start + 0.9 * direction,
    ])


def measure_edge_candidates(
    gray: np.ndarray,
    config: CaliperConfig,
    origin: np.ndarray,
) -> list[EdgeMeasurement]:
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

    refined = refine_edge_positions(
        gradient,
        candidates,
    )

    candidate_offsets = np.interp(
        refined,
        np.arange(len(offsets)),
        offsets,
    )

    reference = sampled_segment(line)

    results = []

    for index, offset in zip(candidates, candidate_offsets):
        score = None

        if config.rim_weight > 0:
            score = rim_evidence(
                gradient,
                int(index),
                config.rim_min_width_px,
                config.rim_max_width_px,
            )

        boundary = reference + offset * normal
        measured_offset = float(offset)
        angle_change = None

        if config.orientation_max_change_deg is not None:
            fit = fit_caliper_boundary(
                offsets,
                patch,
                line,
                seed_offset=float(offset),
                polarity=int(np.sign(gradient[index])),
                sigma=config.sigma,
                min_strength=config.min_strength,
            )

            if fit is not None:
                endpoint_offsets = (
                    fit.line - line.mean(axis=0)
                ) @ normal

                if (
                    abs(fit.angle_change_deg)
                    <= config.orientation_max_change_deg
                    and abs(fit.offset_px - offset) <= 3.0
                    and np.all(
                        np.abs(endpoint_offsets)
                        <= config.radius
                    )
                ):
                    boundary = fit.line
                    measured_offset = fit.offset_px
                    angle_change = fit.angle_change_deg

                    logging.debug(
                        "Boundary fit: angle=%+.3f "
                        "inliers=%.3f rms=%.3f",
                        angle_change,
                        fit.inlier_fraction,
                        fit.rms_error_px,
                    )

        results.append(
            EdgeMeasurement(
                line=boundary,
                offset_px=measured_offset,
                gradient=float(gradient[index]),
                candidate_count=len(candidates),
                rim_score=score,
                angle_change_deg=angle_change,
            )
        )

        logging.debug(
            "Candidate: offset=%+.3f gradient=%.3f rim=%s",
            measured_offset,
            gradient[index],
            score,
        )

    return results
        
def score_pair(
    fixed: EdgeMeasurement,
    movable: EdgeMeasurement,
    gap_px: float,
    predicted_gap: float,
    config: ClutchConfig,
    fixed_max_strength: float,
    movable_max_strength: float,
) -> float:
    position_cost = (
        (fixed.offset_px / config.fixed.radius) ** 2
        + (movable.offset_px / config.movable.radius) ** 2
    )

    gradient_cost = (
        1 - abs(fixed.gradient) / fixed_max_strength
        + 1 - abs(movable.gradient) / movable_max_strength
    )

    gap_scale = (
        config.fixed.radius + config.movable.radius
    )

    gap_cost = (
        (gap_px - predicted_gap) / gap_scale
    ) ** 2
    
    fixed_rim = (
        fixed.rim_score
        if fixed.rim_score is not None
        else 0.0
    )

    movable_rim = (
        movable.rim_score
        if movable.rim_score is not None
        else 0.0
    )

    rim_bonus = (
        config.fixed.rim_weight
        * fixed_rim
        * abs(fixed.gradient) / fixed_max_strength
        + config.movable.rim_weight
        * movable_rim
        * abs(movable.gradient) / movable_max_strength
    )

    return (
        position_cost
        + 0.25 * gradient_cost
        + gap_cost
        - rim_bonus
    )

def select_single_edge(
    candidates: list[EdgeMeasurement],
    config: CaliperConfig,
    min_strength: float,
) -> EdgeMeasurement | None:
    eligible = [
        edge for edge in candidates
        if abs(edge.gradient) >= min_strength
        and abs(edge.offset_px) <= 0.5 * config.radius
    ]

    if len(eligible) != 1:
        return None

    return eligible[0]

def select_partial(
    fixed_candidates: list[EdgeMeasurement],
    movable_candidates: list[EdgeMeasurement],
    config: ClutchConfig,
) -> ClutchMeasurement:
    missing = ClutchMeasurement(
        fixed=None,
        movable=None,
        gap_px=None,
        segment=None,
        reason="Missing sheave boundary",
    )

    if config.partial_min_strength is None:
        return missing

    if bool(fixed_candidates) == bool(movable_candidates):
        return missing

    fixed = select_single_edge(
        fixed_candidates,
        config.fixed,
        config.partial_min_strength,
    )

    movable = select_single_edge(
        movable_candidates,
        config.movable,
        config.partial_min_strength,
    )

    if fixed is None and movable is None:
        return missing

    reference_fixed = sampled_segment(
        np.asarray(config.fixed.line)
    )

    reference_movable = sampled_segment(
        np.asarray(config.movable.line)
    )

    try:
        previous = gap_segment(
            reference_fixed,
            reference_movable,
        )

        proposed = gap_segment(
            fixed.line if fixed is not None
            else reference_fixed,
            movable.line if movable is not None
            else reference_movable,
        )
    except ValueError:
        return missing

    if np.dot(
        previous[1] - previous[0],
        proposed[1] - proposed[0],
    ) <= 0:
        return missing

    role = "fixed" if fixed is not None else "movable"

    logging.debug(
        "ROI %s: partial tracking (%s boundary only)",
        config.roi,
        role,
    )

    return ClutchMeasurement(
        fixed=fixed,
        movable=movable,
        gap_px=None,
        segment=None,
        reason=f"Partial tracking: {role} boundary only",
    )

def select_pair(
    fixed_candidates: list[EdgeMeasurement],
    movable_candidates: list[EdgeMeasurement],
    config: ClutchConfig,
) -> ClutchMeasurement:
    if not fixed_candidates or not movable_candidates:
        return select_partial(
            fixed_candidates,
            movable_candidates,
            config,
        )

    reference_fixed = sampled_segment(
        np.asarray(config.fixed.line)
    )

    reference_movable = sampled_segment(
        np.asarray(config.movable.line)
    )

    try:
        predicted_segment = gap_segment(
            reference_fixed,
            reference_movable,
        )
    except ValueError as error:
        return ClutchMeasurement(
            fixed=None,
            movable=None,
            gap_px=None,
            segment=None,
            reason=str(error),
        )

    expected_direction = (
        predicted_segment[1] - predicted_segment[0]
    )

    predicted_gap = float(
        np.linalg.norm(expected_direction)
    )

    fixed_max_strength = max(
        max(abs(edge.gradient) for edge in fixed_candidates),
        1e-8,
    )

    movable_max_strength = max(
        max(abs(edge.gradient) for edge in movable_candidates),
        1e-8,
    )

    best_cost = float("inf")
    best_result = None

    logging.debug(
        "ROI %s: predicted gap=%.3f, candidate pairs=%d",
        config.roi,
        predicted_gap,
        len(fixed_candidates) * len(movable_candidates),
    )

    for fixed in fixed_candidates:
        for movable in movable_candidates:
            try:
                segment = gap_segment(
                    fixed.line,
                    movable.line,
                )
            except ValueError:
                continue

            displacement = segment[1] - segment[0]

            if np.dot(displacement, expected_direction) <= 0:
                continue

            gap_px = float(np.linalg.norm(displacement))

            if (
                config.min_gap_px is not None
                and gap_px < config.min_gap_px
            ):
                continue

            if (
                config.max_gap_px is not None
                and gap_px > config.max_gap_px
            ):
                continue

            if (
                config.max_gap_change_px is not None
                and abs(gap_px - predicted_gap)
                > config.max_gap_change_px
            ):
                continue

            cost = score_pair(
                fixed,
                movable,
                gap_px,
                predicted_gap,
                config,
                fixed_max_strength,
                movable_max_strength,
            )

            logging.debug(
                "Pair: fixed=%+.3f movable=%+.3f "
                "gap=%.3f cost=%.4f",
                fixed.offset_px,
                movable.offset_px,
                gap_px,
                cost,
            )

            if cost < best_cost:
                best_cost = cost

                best_result = ClutchMeasurement(
                    fixed=fixed,
                    movable=movable,
                    gap_px=gap_px,
                    segment=segment,
                )

    if best_result is None:
        return ClutchMeasurement(
            fixed=None,
            movable=None,
            gap_px=None,
            segment=None,
            reason="No admissible candidate pair",
        )

    logging.debug(
        "Selected pair: fixed=%+.3f movable=%+.3f "
        "gap=%.3f cost=%.4f",
        best_result.fixed.offset_px,
        best_result.movable.offset_px,
        best_result.gap_px,
        best_cost,
    )

    return best_result

def measure_clutch(
    gray: np.ndarray,
    config: ClutchConfig,
) -> ClutchMeasurement:
    x1, y1, x2, y2 = config.roi

    cropped = gray[y1:y2, x1:x2]
    origin = np.array([x1, y1])

    fixed_candidates = measure_edge_candidates(
        cropped,
        config.fixed,
        origin,
    )

    movable_candidates = measure_edge_candidates(
        cropped,
        config.movable,
        origin,
    )

    return select_pair(
        fixed_candidates,
        movable_candidates,
        config,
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
                f"candidates={edge.candidate_count},"
                f"rim={edge.rim_score}"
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