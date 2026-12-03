import argparse
from dataclasses import replace

import cv2
import numpy as np
import matplotlib.pyplot as plt

import logging
from pathlib import Path
from datetime import datetime

from export import export_csv

from config import (
    CaliperConfig,
    ClutchConfig,
    TrackerConfig,
    load_config,
    validate_config,
    save_config
)

from tracker import (
    EdgeMeasurement,
    ClutchMeasurement,
    measure_frame,
    measure_clutch,
)

def advance_edge(
    config: CaliperConfig,
    measurement: EdgeMeasurement,
) -> CaliperConfig:
    reference = np.asarray(
        config.line, dtype=np.float64
    )

    displacement = (
        measurement.line.mean(axis=0)
        - reference.mean(axis=0)
    )

    updated_line = reference + displacement

    return replace(
        config,
        line=updated_line.tolist(),
    )
    
def advance_clutch(
    config: ClutchConfig,
    measurement: ClutchMeasurement,
) -> ClutchConfig:
    fixed = config.fixed
    movable = config.movable

    if measurement.fixed is not None:
        fixed = advance_edge(
            fixed,
            measurement.fixed,
        )

    if measurement.movable is not None:
        movable = advance_edge(
            movable,
            measurement.movable,
        )

    return replace(
        config,
        fixed=fixed,
        movable=movable,
    )
    
def advance_state(
    state: TrackerConfig,
    measurements: dict[str, ClutchMeasurement],
) -> tuple[TrackerConfig, list[str]]:
    updated = state
    blocked = []

    for name in ("primary", "secondary"):
        clutch = getattr(state, name)

        proposed = advance_clutch(
            clutch,
            measurements[name],
        )

        candidate = replace(
            updated,
            **{name: proposed},
        )

        try:
            validate_config(candidate)
        except ValueError as error:
            logging.warning(f"{name}: {error}")

            for role in ("fixed", "movable"):
                edge = getattr(proposed, role)
                logging.debug(f"  {role}: {edge.line}")

            blocked.append(name)
            continue

        updated = candidate

    return updated, blocked

def recover_clutch(
    frame: np.ndarray,
    state: TrackerConfig,
    name: str,
) -> ClutchMeasurement | None:
    clutch = getattr(state, name)
    max_radius = clutch.recovery_max_radius

    if max_radius is None:
        return None

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    for fraction in (0.5, 1.0):
        fixed_radius = int(np.ceil(
            clutch.fixed.radius
            + fraction * (
                max_radius - clutch.fixed.radius
            )
        ))

        movable_radius = int(np.ceil(
            clutch.movable.radius
            + fraction * (
                max_radius - clutch.movable.radius
            )
        ))

        if (
            fixed_radius == clutch.fixed.radius
            and movable_radius == clutch.movable.radius
        ):
            continue

        search = replace(
            clutch,
            fixed=replace(
                clutch.fixed,
                radius=fixed_radius,
                min_strength=max(
                    clutch.fixed.min_strength,
                    clutch.recovery_min_strength,
                ),
            ),
            movable=replace(
                clutch.movable,
                radius=movable_radius,
                min_strength=max(
                    clutch.movable.min_strength,
                    clutch.recovery_min_strength,
                ),
            ),
            partial_min_strength=None,
        )
        candidate = replace(
            state,
            **{name: search},
        )

        try:
            validate_config(candidate)
        except ValueError as error:
            logging.debug(
                "%s recovery search blocked: %s",
                name,
                error,
            )
            continue

        logging.debug(
            "%s recovery attempt: fixed radius=%d, "
            "movable radius=%d",
            name,
            fixed_radius,
            movable_radius,
        )

        result = measure_clutch(gray, search)

        if result.gap_px is None:
            continue

        proposed = advance_clutch(clutch, result)

        try:
            validate_config(
                replace(state, **{name: proposed})
            )
        except ValueError as error:
            logging.debug(
                "%s recovery update blocked: %s",
                name,
                error,
            )
            continue

        logging.info(
            "%s recovered: gap=%.3f, "
            "fixed radius=%d, movable radius=%d",
            name,
            result.gap_px,
            fixed_radius,
            movable_radius,
        )

        return result

    logging.debug("%s recovery unsuccessful", name)

    return None

def track_step(
    frame: np.ndarray,
    state: TrackerConfig,
) -> tuple[
    dict[str, ClutchMeasurement],
    TrackerConfig,
    list[str],
]:
    measurements = measure_frame(frame, state)

    for name in ("primary", "secondary"):
        result = measurements[name]

        if result.gap_px is not None:
            continue

        if result.reason != "Missing sheave boundary":
            continue

        recovered = recover_clutch(
            frame,
            state,
            name,
        )

        if recovered is not None:
            measurements[name] = recovered

    next_state, blocked = advance_state(
        state,
        measurements,
    )

    return measurements, next_state, blocked

def draw_preview(
    frame: np.ndarray,
    state: TrackerConfig,
    measurements: dict[str, ClutchMeasurement],
    frame_index: int,
) -> np.ndarray:
    preview = frame.copy()

    for name, color in (
        ("primary", (0, 0, 255)),
        ("secondary", (255, 180, 0)),
    ):
        clutch = getattr(state, name)
        result = measurements[name]

        x1, y1, x2, y2 = clutch.roi

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            2,
        )

        for edge in (result.fixed, result.movable):
            if edge is None:
                continue

            start, end = np.rint(
                edge.line
            ).astype(int)

            cv2.line(
                preview,
                tuple(start),
                tuple(end),
                color,
                3,
            )

        if result.segment is not None:
            start, end = np.rint(
                result.segment
            ).astype(int)

            cv2.line(
                preview,
                tuple(start),
                tuple(end),
                (0, 255, 255),
                3,
            )

        if result.gap_px is not None:
            label = f"{name}: {result.gap_px:.2f} px"
        elif result.fixed is not None:
            label = f"{name}: FIXED ONLY"
        elif result.movable is not None:
            label = f"{name}: MOVABLE ONLY"
        else:
            label = f"{name}: LOST"

        cv2.putText(
            preview,
            label,
            (x1 + 10, y1 + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

    cv2.putText(
        preview,
        f"Frame {frame_index}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),
        2,
    )

    return cv2.resize(
        preview,
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv2.INTER_AREA,
    )
    
def track_video(
    video_path: str,
    config: TrackerConfig,
    max_frames: int | None = None,
    preview: bool = False,
    record_path: Path | None = None,
):
    cap = cv2.VideoCapture(video_path)
    writer = None

    state = config
    history = []
    blocked_count = 0
    frame_index = config.frame_index

    try:
        if not cap.isOpened():
            raise ValueError(
                f"Could not open {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video frame rate")

        if frame_index > 0:
            if not cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index,
            ):
                raise ValueError(
                    "Could not seek to reference frame"
                )

        while (
            max_frames is None
            or len(history) < max_frames
        ):
            ret, frame = cap.read()

            if not ret:
                break
            
            logging.debug("Frame %d", frame_index)

            measurements, next_state, blocked = (
                track_step(frame, state)
            )
            
            for name, result in measurements.items():
                if result.gap_px is None:
                    logging.warning(
                        f"Frame {frame_index}: "
                        f"{name} measurement unavailable "
                        f"({result.reason})"
                    )

            blocked_count += len(blocked)

            primary = measurements["primary"].gap_px
            secondary = measurements["secondary"].gap_px

            history.append([
                frame_index,
                primary if primary is not None else np.nan,
                secondary if secondary is not None else np.nan,
            ])

            if blocked:
                logging.warning(
                    f"Frame {frame_index}: "
                    f"ROI update blocked for "
                    f"{', '.join(blocked)}"
                )

            if preview or record_path is not None:
                display = draw_preview(
                    frame,
                    state,
                    measurements,
                    frame_index,
                )

                if record_path is not None:
                    if writer is None:
                        height, width = display.shape[:2]

                        writer = cv2.VideoWriter(
                            str(record_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height),
                        )

                        if not writer.isOpened():
                            raise ValueError(
                                "Could not open recording writer"
                            )

                    writer.write(display)

                if preview:
                    cv2.imshow("CVT Tracker", display)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            state = next_state
            frame_index += 1

        if not history:
            raise ValueError("No frames processed")

        logging.info(f"Processed {len(history)} frames")
        logging.info(f"Blocked ROI updates: {blocked_count}")

        return fps, np.asarray(history)

    finally:
        cap.release()

        if writer is not None:
            writer.release()

        if preview:
            cv2.destroyAllWindows()
            
def plot_history(
    fps: float,
    history: np.ndarray,
    output_path: Path,
    show: bool = True,
) -> None:
    time = history[:, 0] / fps

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        time,
        history[:, 1],
        color="red",
        label="Primary gap",
    )

    ax.plot(
        time,
        history[:, 2],
        color="deepskyblue",
        label="Secondary gap",
    )

    ax.set_xlabel("Video time (s)")
    ax.set_ylabel("Projected sheave gap (px)")
    ax.set_title("CVT sheave gap over time")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()

    plt.close(fig)
    
def setup_logging(
    run_dir: Path,
    debug: bool = False,
):
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

    log_path = run_dir / "tracking.log"

    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    logging.info(f"Logging to {log_path}")
    
def main():
    parser = argparse.ArgumentParser(
        description="Track CVT sheaves through a video"
    )

    parser.add_argument("video")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--record", action="store_true")

    args = parser.parse_args()

    if (
        args.max_frames is not None
        and args.max_frames < 1
    ):
        parser.error("Max frames must be positive")
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    video_name = Path(args.video).stem

    run_dir = Path("results/runs") / f"{video_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    setup_logging(run_dir, args.debug)

    config = load_config(args.config)
    
    save_config(config, run_dir / "config.json")
    
    logging.info(f"Video: {args.video}")
    logging.info(f"Configuration: {args.config}")
    logging.info(f"Starting frame: {config.frame_index}")
    logging.info(f"Maximum frames: {args.max_frames}")
    logging.debug(f"Configuration contents: {config}")

    fps, history = track_video(
        args.video,
        config,
        max_frames=args.max_frames,
        preview=args.preview,
        record_path=(
            run_dir / "tracking.mp4"
            if args.record else None
        ),
    )

    for name, column in (
        ("Primary", 1),
        ("Secondary", 2),
    ):
        valid = np.count_nonzero(
            np.isfinite(history[:, column])
        )

        logging.info(
            f"{name}: {valid}/{len(history)} "
            f"available measurements"
        )
        
    csv_path = run_dir / "measurements.csv"
    plot_path = run_dir / "sheave_gaps.png"

    export_csv(csv_path, fps, history)
    logging.info(f"Measurements exported to {csv_path}")

    if args.csv is not None:
        export_csv(args.csv, fps, history)
        logging.info(f"Additional CSV exported to {args.csv}")

    logging.info(f"Results directory: {run_dir}")

    plot_history(
        fps,
        history,
        plot_path,
        show=not args.no_plot,
    )


if __name__ == "__main__":
    main()