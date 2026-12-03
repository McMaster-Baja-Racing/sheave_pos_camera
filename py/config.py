import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class CaliperConfig:
    line: list[list[float]]
    radius: int = 40
    num_samples: int = 100
    sigma: float = 1.2
    min_strength: float = 0.0
    polarity: int = 0
    max_candidates: int = 5
    rim_weight: float = 0.0
    rim_min_width_px: float = 3.0
    rim_max_width_px: float = 20.0
    orientation_max_change_deg: float | None = None


@dataclass
class ClutchConfig:
    roi: list[int]
    fixed: CaliperConfig
    movable: CaliperConfig
    min_gap_px: float | None = None
    max_gap_px: float | None = None
    max_gap_change_px: float | None = None
    partial_min_strength: float | None = None
    recovery_max_radius: int | None = None
    recovery_min_strength: float = 5.0


@dataclass
class TrackerConfig:
    source_video: str
    frame_index: int
    image_size: list[int]
    primary: ClutchConfig
    secondary: ClutchConfig
    
def validate_config(config: TrackerConfig) -> None:
    width, height = config.image_size

    if width <= 0 or height <= 0 or config.frame_index < 0:
        raise ValueError("Invalid reference frame")

    for clutch in (config.primary, config.secondary):
        x1, y1, x2, y2 = clutch.roi
                
        for limit in (
            clutch.min_gap_px,
            clutch.max_gap_px,
            clutch.max_gap_change_px,
        ):
            if limit is not None and (
                not np.isfinite(limit) or limit < 0
            ):
                raise ValueError("Invalid clutch gap constraint")
        
        if clutch.partial_min_strength is not None and (
            not np.isfinite(clutch.partial_min_strength)
            or clutch.partial_min_strength <= 0
        ):
            raise ValueError("Invalid partial tracking threshold")

        if clutch.max_gap_px == 0:
            raise ValueError("Maximum gap must be positive")

        if (
            clutch.min_gap_px is not None
            and clutch.max_gap_px is not None
            and clutch.min_gap_px > clutch.max_gap_px
        ):
            raise ValueError("Minimum gap exceeds maximum gap")
        
        if clutch.recovery_max_radius is not None:
            if (
                not isinstance(clutch.recovery_max_radius, int)
                or isinstance(clutch.recovery_max_radius, bool)
                or clutch.recovery_max_radius < max(
                    clutch.fixed.radius,
                    clutch.movable.radius,
                )
            ):
                raise ValueError("Invalid recovery radius")

        if (
            not np.isfinite(clutch.recovery_min_strength)
            or clutch.recovery_min_strength < 0
        ):
            raise ValueError("Invalid recovery strength threshold")

        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Invalid clutch ROI")

        for edge in (clutch.fixed, clutch.movable):
            line = np.asarray(edge.line, dtype=np.float64)

            if line.shape != (2, 2) or not np.isfinite(line).all():
                raise ValueError("Invalid reference line")

            if (
                edge.radius < 2
                or edge.num_samples < 2
                or not np.isfinite(edge.sigma)
                or edge.sigma <= 0
                or edge.polarity not in (-1, 0, 1)
                or not np.isfinite(edge.min_strength)
                or edge.min_strength < 0
                or edge.max_candidates < 1
            ):
                raise ValueError("Invalid caliper parameters")
        
            if (
                not np.isfinite(edge.rim_weight)
                or edge.rim_weight < 0
                or not np.isfinite(edge.rim_min_width_px)
                or not np.isfinite(edge.rim_max_width_px)
                or edge.rim_min_width_px <= 0
                or edge.rim_max_width_px < edge.rim_min_width_px
            ):
                raise ValueError("Invalid rim appearance parameters")
            
            if edge.orientation_max_change_deg is not None and (
                not np.isfinite(edge.orientation_max_change_deg)
                or not 0 < edge.orientation_max_change_deg < 90
            ):
                raise ValueError("Invalid orientation limit")

            start, end = line
            direction = end - start
            length = np.linalg.norm(direction)

            if length < 5:
                raise ValueError("Reference line is too short")

            normal = np.array(
                [-direction[1], direction[0]]
            ) / length

            base = start + np.array([[0.1], [0.9]]) * direction

            corners = np.concatenate([
                base - edge.radius * normal,
                base + edge.radius * normal,
                line,
            ])

            if (
                np.any(corners[:, 0] < x1)
                or np.any(corners[:, 0] > x2 - 1)
                or np.any(corners[:, 1] < y1)
                or np.any(corners[:, 1] > y2 - 1)
            ):
                raise ValueError("Caliper extends outside its clutch ROI")
            
def save_config(config: TrackerConfig, path: str | Path) -> None:
    validate_config(config)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(asdict(config), indent=4),
        encoding="utf-8",
    )


def load_config(path: str | Path) -> TrackerConfig:
    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    def load_clutch(clutch_data):
        return ClutchConfig(
            roi=clutch_data["roi"],
            fixed=CaliperConfig(**clutch_data["fixed"]),
            movable=CaliperConfig(**clutch_data["movable"]),
            min_gap_px=clutch_data.get("min_gap_px"),
            max_gap_px=clutch_data.get("max_gap_px"),
            max_gap_change_px=clutch_data.get(
                "max_gap_change_px"
            ),
            partial_min_strength=clutch_data.get(
                "partial_min_strength"
            ),
            recovery_max_radius=clutch_data.get(
                "recovery_max_radius"
            ),
            recovery_min_strength=clutch_data.get(
                "recovery_min_strength", 5.0
            ),
        )

    config = TrackerConfig(
        source_video=data["source_video"],
        frame_index=data["frame_index"],
        image_size=data["image_size"],
        primary=load_clutch(data["primary"]),
        secondary=load_clutch(data["secondary"]),
    )

    validate_config(config)

    return config