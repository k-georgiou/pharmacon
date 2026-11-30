"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

The ``components`` key of the PCA free-energy and probability maps.

The example INIs document ``components = 1 2, 3 4`` for two pairs. The INI reader
hands that over as ``['1 2', '3 4']``, which the plotter rejected, failing every map;
``components = 3`` arrived as a bare number and crashed with "'int' object is not
iterable". The documented forms now work, and anything else warns and plots all pairs.
"""

from __future__ import annotations

from typing import Any

import pytest

from pharmacon.constants.plots import (
    PCAPlotFESHeatmapSettings,
    PCAPlotProbabilityHeatmapSettings,
)

CLASSES = [PCAPlotFESHeatmapSettings, PCAPlotProbabilityHeatmapSettings]


@pytest.mark.parametrize("cls", CLASSES, ids=[c.__name__ for c in CLASSES])
@pytest.mark.parametrize("raw, expected", [
    (["1 2", "3 4"], [(1, 2), (3, 4)]),   # components = 1 2, 3 4
    ("1 2, 3 4", [(1, 2), (3, 4)]),       # components = "1 2, 3 4"
    ([1, 2, 3], [1, 2, 3]),               # components = 1, 2, 3
    ((1, 2), (1, 2)),                     # a pair given from Python
    (None, None),                         # components = none -> every pair
])
def test_documented_forms_are_accepted(cls: type, raw: Any, expected: Any) -> None:
    """Every form the example INIs and the plotter document is read as written."""
    settings = cls.from_dict({"components": raw})
    assert settings.components == expected
    assert settings._current_warnings == 0


@pytest.mark.parametrize("cls", CLASSES, ids=[c.__name__ for c in CLASSES])
@pytest.mark.parametrize("raw", [3, "1 2 3", ["a", "b"], [0, 1], "1"])
def test_unusable_forms_warn_and_plot_every_pair(cls: type, raw: Any) -> None:
    """A single component, a triple or a non-number warns and falls back to all pairs."""
    settings = cls.from_dict({"components": raw})
    assert settings.components is None
    assert settings._current_warnings == 1
