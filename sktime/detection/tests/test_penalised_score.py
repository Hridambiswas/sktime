# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for penalising interval scores."""

__author__ = ["Hridambiswas"]

import numpy as np
import pytest

from sktime.detection._compose import (
    _penalise_scores_linear,
    _penalise_scores_nonlinear,
)
from sktime.detection._penalties import make_linear_penalty
from sktime.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
def test_linear_penalty_known_values():
    """The intercept is subtracted once, the slope once per affected column."""
    penalty = make_linear_penalty(intercept=10.0, slope=2.0, p=5)
    scores = np.array(
        [
            [30.0, 1.0, 0.0, 0.0, 0.0],  # one affected column: 30 - 2 - 10
            [30.0, 20.0, 0.0, 0.0, 0.0],  # two affected columns: 50 - 4 - 10
            [1.0, 1.0, 1.0, 1.0, 1.0],  # no column above the slope: -10
        ]
    )

    penalised = _penalise_scores_linear(scores, penalty)

    np.testing.assert_allclose(penalised, [18.0, 36.0, -10.0])


@pytest.mark.skipif(
    not run_test_module_changed("sktime.detection"),
    reason="Test only runs when detection module has changed",
)
@pytest.mark.parametrize("p", [2, 5, 20])
def test_linear_penalty_agrees_with_general_penalty(p):
    """The linear shortcut equals the search over the number of columns.

    Both optimise over the number of affected columns, so they have to agree
    if at least one score is above the slope.
    """
    slope = 3.0
    penalty = make_linear_penalty(intercept=8.0, slope=slope, p=p)
    scores = np.random.default_rng(0).exponential(scale=5.0, size=(200, p))
    scores[:, 0] += slope

    np.testing.assert_allclose(
        _penalise_scores_linear(scores, penalty),
        _penalise_scores_nonlinear(scores, penalty),
    )
