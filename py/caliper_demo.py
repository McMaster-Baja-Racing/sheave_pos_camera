import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt

from caliper import (
    sample_caliper,
    calculate_profile,
    find_edge_candidates,
    refine_edge_positions,
)

def load_frame(
    video_path: str,
    frame_index: int = 0,
) -> np.ndarray:
    """Read a video frame at native resolution."""

    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open {video_path}")

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()

        if not ret:
            raise ValueError(f"Could not read frame {frame_index}")

        return frame

    finally:
        cap.release()
        
def select_line(frame: np.ndarray) -> np.ndarray:
    """Select a reference line using two mouse clicks."""

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.set_title("Select two points along a sheave boundary")

    points = plt.ginput(2, timeout=0)

    plt.close(fig)

    if len(points) != 2:
        raise ValueError("Two endpoints are required")

    return np.asarray(points, dtype=np.float32)

def show_results(
    frame,
    line,
    offsets,
    patch,
    normal,
    profile,
    smoothed,
    gradient,
    candidates,
    candidate_offsets,
):
    """Display the sampled region and detected edge candidates."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    start, end = line
    direction = end - start

    sampled_line = np.array([
        start + 0.1 * direction,
        start + 0.9 * direction,
    ])

    lower = sampled_line + offsets[0] * normal
    upper = sampled_line + offsets[-1] * normal

    region = np.array([
        lower[0],
        lower[1],
        upper[1],
        upper[0],
        lower[0],
    ])

    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    ax.plot(
        line[:, 0], line[:, 1],
        color="lime",
        label="Reference",
    )

    ax.plot(
        region[:, 0], region[:, 1],
        color="cyan",
        linestyle="--",
        label="Sampling region",
    )

    for rank, offset in enumerate(candidate_offsets):
        candidate = sampled_line + offset * normal

        ax.plot(
            candidate[:, 0], candidate[:, 1],
            color="red" if rank == 0 else "orange",
            linewidth=1.5,
            label=f"Candidate {rank + 1}",
        )

    ax.set_title("Edge candidates")
    ax.legend()

    ax = axes[0, 1]
    ax.imshow(
        patch,
        cmap="gray",
        aspect="auto",
        vmin=0,
        vmax=255,
        extent=[
            -0.5, patch.shape[1] - 0.5,
            offsets[-1] + 0.5,
            offsets[0] - 0.5,
        ],
    )

    ax.axhline(0, color="lime")

    for rank, offset in enumerate(candidate_offsets):
        ax.axhline(
            offset,
            color="red" if rank == 0 else "orange",
            linestyle="--",
        )

    ax.set_title("Caliper patch")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Perpendicular offset (px)")

    ax = axes[1, 0]
    ax.plot(offsets, profile, label="Raw")
    ax.plot(offsets, smoothed, label="Smoothed")

    ax.set_title("Intensity profile")
    ax.set_xlabel("Offset (px)")
    ax.set_ylabel("Intensity")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    ax.plot(offsets, gradient)

    ax.scatter(
        offsets[candidates],
        gradient[candidates],
        color="red",
    )

    ax.axhline(0, color="gray")
    ax.set_title("Signed gradient")
    ax.set_xlabel("Offset (px)")
    ax.set_ylabel("Intensity change per pixel")
    ax.grid(alpha=0.2)

    for rank, (index, offset) in enumerate(
        zip(candidates, candidate_offsets)
    ):
        ax.annotate(
            f"#{rank + 1}: {offset:.2f}px",
            (offsets[index], gradient[index]),
        )

    plt.tight_layout()
    plt.show()
    
def main():
    parser = argparse.ArgumentParser(
        description="Inspect caliper edge detection on a video frame"
    )

    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--radius", type=int, default=40)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--min-strength", type=float, default=0.0)
    parser.add_argument("--polarity", type=int, choices=[-1, 0, 1], default=0)

    args = parser.parse_args()

    if args.frame < 0:
        parser.error("Frame index must be non-negative")

    if args.sigma <= 0:
        parser.error("Sigma must be positive")

    if args.candidates < 1:
        parser.error("At least one candidate must be requested")

    frame = load_frame(args.video, args.frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    line = select_line(frame)

    offsets, patch, normal = sample_caliper(
        gray,
        line,
        radius=args.radius,
        num_samples=args.samples,
    )

    profile, smoothed, gradient = calculate_profile(
        patch,
        sigma=args.sigma,
    )

    candidates = find_edge_candidates(
        gradient,
        max_candidates=args.candidates,
        min_strength=args.min_strength,
        polarity=args.polarity,
    )
    
    refined = refine_edge_positions(gradient, candidates)

    candidate_offsets = np.interp(
        refined,
        np.arange(len(offsets)),
        offsets,
    )

    print(f"Frame: {args.frame}")
    print(f"Caliper patch: {patch.shape}")

    if len(candidates) == 0:
        print("No edge candidates found")

    for rank, (index, offset) in enumerate(
        zip(candidates, candidate_offsets),
        start=1,
    ):
        print(
            f"Candidate {rank}: "
            f"integer={offsets[index]:.0f}px, "
            f"refined={offset:.3f}px, "
            f"gradient={gradient[index]:.2f}"
        )

    show_results(
        frame,
        line,
        offsets,
        patch,
        normal,
        profile,
        smoothed,
        gradient,
        candidates,
        candidate_offsets,
    )

if __name__ == "__main__":
    main()