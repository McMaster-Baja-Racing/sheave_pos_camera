import csv
from pathlib import Path

import numpy as np


def export_csv(
    path: str | Path,
    fps: float,
    history: np.ndarray,
) -> None:
    history = np.asarray(history)

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid frame rate")

    if (
        history.ndim != 2
        or history.shape[1] != 3
        or len(history) == 0
    ):
        raise ValueError("Invalid measurement history")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)

        writer.writerow([
            "frame_index",
            "time_s",
            "primary_gap_px",
            "secondary_gap_px",
        ])

        for frame, primary, secondary in history:
            writer.writerow([
                int(frame),
                f"{frame / fps:.6f}",
                f"{primary:.6f}",
                f"{secondary:.6f}",
            ])