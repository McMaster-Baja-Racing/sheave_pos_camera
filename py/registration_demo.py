import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from selection import select_roi
from registration import (
    detect_landmarks,
    register_frame,
    stabilize_frame,
)


def region_counts(points, regions):
    x, y = points.T

    return [
        int(((x >= x1) & (x < x2) &
             (y >= y1) & (y < y2)).sum())
        for x1, y1, x2, y2 in regions
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Test chassis-based video registration"
    )

    parser.add_argument("video")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--roi", nargs=4, type=int, action="append"
    )

    args = parser.parse_args()

    if args.frame < 0:
        parser.error("Frame index must be non-negative")

    if args.max_frames is not None and args.max_frames < 1:
        parser.error("Max frames must be positive")

    cap = cv2.VideoCapture(args.video)

    try:
        if not cap.isOpened():
            raise ValueError("Could not open video")

        if args.frame > 0 and not cap.set(
            cv2.CAP_PROP_POS_FRAMES, args.frame
        ):
            raise ValueError("Could not seek to reference frame")

        ret, reference = cap.read()
        
        if not ret:
            raise ValueError("Could not load reference frame")

        regions = args.roi

        if not regions:
            regions = [
                select_roi(reference, f"Chassis region {i + 1}")
                for i in range(2)
            ]

        height, width = reference.shape[:2]

        for x1, y1, x2, y2 in regions:
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("Invalid registration ROI")

        print(f"Registration regions: {regions}")

        reference_gray = cv2.cvtColor(
            reference, cv2.COLOR_BGR2GRAY
        )

        points = detect_landmarks(reference_gray, regions)
        initial_counts = region_counts(points, regions)

        print(f"Detected {len(points)} landmarks")
        print(f"Initial region counts: {initial_counts}")

        if len(points) < 8:
            raise ValueError("Insufficient chassis landmarks")

        frame = reference
        frame_index = args.frame
        processed = 0
        successful = 0
        stabilized = False
        previous_status = None

        log_dir = Path("results/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = log_dir / f"registration_{timestamp}.csv"

        print(f"Diagnostics: {log_path}")

        with log_path.open("w", newline="", encoding="utf-8") as log:
            writer = csv.writer(log)
            writer.writerow([
                "frame", "registered", "inliers", "reference_landmarks",
                "tx_px", "ty_px", "rotation_deg", "scale", "rmse_px",
                *[f"region_{i + 1}_inliers" for i in range(len(regions))],
                *[f"region_{i + 1}_reference_count" for i in range(len(regions))],
            ])

            while (
                args.max_frames is None
                or processed < args.max_frames
            ):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                result = register_frame(reference_gray, gray, points)
                registered = result is not None

                if not registered:
                    display = frame.copy()
                    label = "REGISTRATION LOST (raw frame)"
                    details = "No accepted transformation"
                    color = (0, 0, 255)

                    writer.writerow([
                        frame_index, 0, "", len(points),
                        "", "", "", "", "",
                        *([""] * len(regions)), *initial_counts,
                    ])
                else:
                    successful += 1
                    matrix = result.matrix

                    predicted = cv2.transform(
                        result.reference_points.reshape(-1, 1, 2),
                        matrix,
                    ).reshape(-1, 2)

                    residuals = result.current_points - predicted
                    rmse = float(np.sqrt(np.mean(
                        np.sum(residuals ** 2, axis=1)
                    )))

                    counts = region_counts(result.reference_points, regions)

                    if stabilized:
                        display = stabilize_frame(frame, result)
                        inverse = cv2.invertAffineTransform(matrix)
                        landmarks = cv2.transform(
                            result.current_points.reshape(-1, 1, 2),
                            inverse,
                        ).reshape(-1, 2)
                        expected = result.reference_points
                    else:
                        display = frame.copy()
                        landmarks = result.current_points
                        expected = predicted

                    for observed, predicted_point in zip(landmarks, expected):
                        observed = tuple(np.rint(observed).astype(int))
                        predicted_point = tuple(np.rint(predicted_point).astype(int))

                        cv2.line(display, predicted_point, observed, (0, 165, 255), 2)
                        cv2.circle(display, predicted_point, 6, (0, 165, 255), 1)
                        cv2.circle(display, observed, 4, (0, 255, 0), -1)

                    tx, ty = matrix[:, 2]
                    scale = np.hypot(matrix[0, 0], matrix[1, 0])
                    angle = np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))

                    label = (
                        f"Inliers: {len(landmarks)}/{len(points)} "
                        f"dx={tx:.1f} dy={ty:.1f} "
                        f"rot={angle:.2f} scale={scale:.3f}"
                    )

                    coverage = " ".join(
                        f"R{i + 1}: {count}/{initial_counts[i]}"
                        for i, count in enumerate(counts)
                    )
                    details = f"{coverage} | RMSE: {rmse:.2f} px"
                    color = (0, 255, 0) if all(counts) else (0, 165, 255)

                    writer.writerow([
                        frame_index, 1, len(landmarks), len(points),
                        tx, ty, angle, scale, rmse,
                        *counts, *initial_counts,
                    ])

                if processed % 60 == 0 or registered != previous_status:
                    print(f"Frame {frame_index}: {label} | {details}")
                    log.flush()

                previous_status = registered

                mode = "STABILIZED" if stabilized and registered else "RAW"

                cv2.putText(
                    display, f"Frame {frame_index} [{mode}]: {label}",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
                )
                cv2.putText(
                    display, details,
                    (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
                )

                display = cv2.resize(
                    display, None, fx=0.5, fy=0.5,
                    interpolation=cv2.INTER_AREA,
                )

                cv2.imshow("Camera Registration", display)
                processed += 1

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("s"):
                    stabilized = not stabilized

                ret, frame = cap.read()

                if not ret:
                    break

                frame_index += 1

        print(f"Registration available: {successful}/{processed} frames")
        print(f"Diagnostics saved to {log_path}")

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()