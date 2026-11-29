import numpy as np

from config import CaliperConfig, ClutchConfig
from tracker import measure_clutch


def make_clutch():
    return ClutchConfig(
        roi=[10, 20, 190, 180],
        fixed=CaliperConfig(
            line=[[30, 68], [170, 68]],
            radius=15,
            polarity=1,
            min_strength=5,
        ),
        movable=CaliperConfig(
            line=[[30, 132], [170, 132]],
            radius=15,
            polarity=-1,
            min_strength=5,
        ),
    )


def test_measure_known_gap():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    gray[70:130] = 200

    result = measure_clutch(
        gray, make_clutch()
    )

    assert result.fixed is not None
    assert result.movable is not None
    assert result.gap_px is not None
    assert np.isclose(
        result.gap_px, 60, atol=0.1
    )


def test_missing_boundaries():
    gray = np.full(
        (200, 200), 30, dtype=np.float32
    )

    result = measure_clutch(
        gray, make_clutch()
    )

    assert result.fixed is None
    assert result.movable is None
    assert result.gap_px is None
    assert result.segment is None