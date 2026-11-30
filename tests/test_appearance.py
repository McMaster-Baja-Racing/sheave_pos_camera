import numpy as np
import pytest

from caliper import rim_evidence


@pytest.mark.parametrize("reverse", [False, True])
def test_bright_rim(reverse):
    gradient = np.zeros(50)

    gradient[8] = 20
    gradient[15] = -18

    index = 8

    if reverse:
        gradient = -gradient[::-1]
        index = len(gradient) - 1 - index

    score = rim_evidence(gradient, index, 3, 12)

    assert np.isclose(score, 0.9)


def test_isolated_edge():
    gradient = np.zeros(50)
    gradient[20] = 25

    assert rim_evidence(
        gradient, 20, 3, 12
    ) == 0.0


def test_incomplete_rim_coverage():
    gradient = np.zeros(50)
    gradient[46] = 20

    assert rim_evidence(
        gradient, 46, 3, 12
    ) is None