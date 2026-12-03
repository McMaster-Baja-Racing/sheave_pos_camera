import csv

import numpy as np
import pytest

from export import export_csv


def test_export_csv(tmp_path):
    history = np.array([
        [780, 360.5, 230.2],
        [781, 359.2, 231.0],
        [782, np.nan, 232.4],
    ])

    path = tmp_path / "results" / "test.csv"

    export_csv(path, 60, history)

    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3

    assert int(rows[0]["frame_index"]) == 780

    assert np.isclose(
        float(rows[0]["time_s"]), 13
    )

    assert np.isclose(
        float(rows[1]["time_s"]), 781 / 60
    )

    assert np.isclose(
        float(rows[0]["primary_gap_px"]), 360.5
    )

    assert np.isclose(
        float(rows[1]["secondary_gap_px"]), 231
    )

    assert np.isnan(
        float(rows[2]["primary_gap_px"])
    )


@pytest.mark.parametrize("fps", [0, -1, np.nan])
def test_export_invalid_fps(tmp_path, fps):
    with pytest.raises(ValueError):
        export_csv(
            tmp_path / "test.csv",
            fps,
            np.array([[0, 100, 200]]),
        )


def test_export_invalid_history(tmp_path):
    with pytest.raises(ValueError):
        export_csv(
            tmp_path / "test.csv",
            60,
            np.array([[0, 100]]),
        )