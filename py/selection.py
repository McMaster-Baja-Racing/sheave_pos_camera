import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
    save_config,
)

from video import load_frame


def select_points(frame: np.ndarray, title: str) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(12, 8))

    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title(title)

    points = plt.ginput(2, timeout=0)
    plt.close(fig)

    if len(points) != 2:
        raise ValueError("Two points are required")

    return np.asarray(points, dtype=np.float64)

def select_roi(frame: np.ndarray, name: str) -> list[int]:
    points = select_points(
        frame,
        f"{name}: select opposite corners of the clutch ROI",
    )

    height, width = frame.shape[:2]

    x1, y1 = np.floor(points.min(axis=0)).astype(int)
    x2, y2 = np.ceil(points.max(axis=0)).astype(int) + 1

    return [
        max(0, int(x1)),
        max(0, int(y1)),
        min(width, int(x2)),
        min(height, int(y2)),
    ]
    
def select_line(
    frame: np.ndarray,
    roi: list[int],
    title: str,
) -> list[list[float]]:
    x1, y1, x2, y2 = roi

    cropped = frame[y1:y2, x1:x2]

    if cropped.size == 0:
        raise ValueError("Empty clutch ROI")

    points = select_points(cropped, title)

    points += np.array([x1, y1])

    return sorted(
        points.tolist(),
        key=lambda point: (point[0], point[1]),
    )

def select_clutch(
    frame: np.ndarray,
    name: str,
    radius: int = 40,
) -> ClutchConfig:
    roi = select_roi(frame, name)

    fixed = select_line(
        frame,
        roi,
        f"{name}: select FIXED sheave boundary",
    )

    movable = select_line(
        frame,
        roi,
        f"{name}: select MOVABLE sheave boundary",
    )

    return ClutchConfig(
        roi=roi,
        fixed=CaliperConfig(line=fixed, radius=radius),
        movable=CaliperConfig(line=movable, radius=radius),
    )
    
def show_setup(
    frame: np.ndarray,
    config: TrackerConfig,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 9))

    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    for name, clutch, color in (
        ("Primary", config.primary, "red"),
        ("Secondary", config.secondary, "deepskyblue"),
    ):
        x1, y1, x2, y2 = clutch.roi

        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linestyle="--",
                linewidth=2,
            )
        )

        for role, edge, linestyle in (
            ("Fixed", clutch.fixed, "-"),
            ("Movable", clutch.movable, ":"),
        ):
            line = np.asarray(edge.line)

            ax.plot(
                line[:, 0],
                line[:, 1],
                color=color,
                linestyle=linestyle,
                linewidth=2,
                label=f"{name} {role}",
            )

    ax.set_title("CVT measurement configuration")
    ax.legend()

    plt.tight_layout()
    plt.show()
    
def main():
    parser = argparse.ArgumentParser(
        description="Configure CVT measurement regions"
    )

    parser.add_argument("video")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--radius", type=int, default=40)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    if args.frame < 0:
        parser.error("Frame index must be non-negative")

    if args.radius < 2:
        parser.error("Radius must be at least 2")

    frame = load_frame(args.video, args.frame)

    height, width = frame.shape[:2]

    primary = select_clutch(frame, "Primary", args.radius)
    secondary = select_clutch(frame, "Secondary", args.radius)

    config = TrackerConfig(
        source_video=Path(args.video).name,
        frame_index=args.frame,
        image_size=[width, height],
        primary=primary,
        secondary=secondary,
    )

    save_config(config, args.output)

    print(f"Configuration saved to {args.output}")

    show_setup(frame, config)


if __name__ == "__main__":
    main()