"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

``renumber = True`` with ``renumber_int = n`` adds ``n`` to every residue number, so a
structure numbered from 1 can be labelled with its sequence numbering (N242 → N250 with
``n = 8``).

Every residue plot did that except two groups. PLI stacked column 1 renumbered the
residues 1, 2, 3, ... from ``renumber_int`` in the order they appeared in the data,
closing every gap, so its numbers matched neither the structure nor the sequence. PLI
pie charts, H-bond occupancy, H-bond network and RMSF had no ``renumber`` at all.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
import pytest
from matplotlib.figure import Figure

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers.mock_pta import (  # noqa: E402
    build_hbonds_frames_pta,
    build_pli_frames_pta,
    build_pli_merged_pta,
    build_pli_pta,
    build_rmsf_pta,
)

from pharmacon.constants.plots import (  # noqa: E402
    HBondsNetwork,
    HBondsOccupancy,
    ProteinLigandInteractionsPieCharts1PlotSettings,
    RMSFPlotSettings,
)
from pharmacon.fileio.pta import PharmaconPTAFile  # noqa: E402
from pharmacon.plotter import hbonds as hb_plot  # noqa: E402
from pharmacon.plotter import interactions as ia_plot  # noqa: E402
from pharmacon.plotter import universal as uni_plot  # noqa: E402

OFFSET: int = 8


@pytest.fixture
def saved(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    """
    Records every figure at the moment it is saved, and still writes it.

    :param monkeypatch: pytest's monkeypatch fixture.
    :return: The list the saved figures are appended to.
    """
    figures: list[Figure] = []
    original: Callable[..., Any] = Figure.savefig

    def _record(self: Figure, *args: Any, **kwargs: Any) -> Any:
        """Keeps the figure, then saves it as usual."""
        figures.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", _record)
    return figures


def _draw(plotter: Callable[..., None], source: Path, **kwargs: Any) -> None:
    """
    Opens a PTA file and calls a plotter on it.

    :param plotter: The plotting function.
    :param source: The PTA file.
    :param kwargs: The plotter's keyword arguments, except ``pta_file``.
    """
    with PharmaconPTAFile(source, mode="r") as pta:
        plotter(pta_file=pta, **kwargs)


def _numbers(texts: list[str]) -> list[list[int]]:
    """
    Pulls the integers out of each label.

    :param texts: The labels.
    :return: One list of integers per label.
    """
    return [[int(n) for n in re.findall(r"-?\d+", text)] for text in texts]


def _shifted(texts: list[str]) -> list[list[int]]:
    """
    The integers of each label, each moved by ``OFFSET``.

    :param texts: The labels drawn without renumbering.
    :return: What the renumbered labels must contain.
    """
    return [[n + OFFSET for n in numbers] for numbers in _numbers(texts)]


class TestStackedColumn1IsAnOffset:
    """Stacked column 1 adds ``renumber_int`` like every other residue plot."""

    @pytest.mark.parametrize("merged", [False, True], ids=["single", "merged"])
    def test_every_residue_moves_by_the_offset(self, tmp_path: Path, merged: bool) -> None:
        """Gaps and order are kept; each number is the original plus the offset."""
        if merged:
            source = build_pli_merged_pta(tmp_path / "pli.pta", n_files=3)
            builder, extra = ia_plot.build_pli_merged_stacked_data, {}
        else:
            source = build_pli_pta(tmp_path / "pli.pta", n_frames=50)
            builder, extra = ia_plot.build_pli_normal_data, {}
        common = dict(group_name="pl_interactions", mode_name="mode1", threshold=0.0,
                      aa3_to_aa1=False, **extra)
        with PharmaconPTAFile(source, mode="r") as pta:
            plain = builder(pta, renumber=False, renumber_int=None, **common)[0]
            moved = builder(pta, renumber=True, renumber_int=OFFSET, **common)[0]
        assert [r[1] for r in moved] == [r[1] + OFFSET for r in plain]
        assert [(r[0], r[2], r[3]) for r in moved] == [(r[0], r[2], r[3]) for r in plain]


class TestPieCharts:
    """Each pie is titled with its residue, renumbered when asked."""

    def _titles(self, tmp_path: Path, saved: list[Figure], overrides: dict) -> list[str]:
        """
        Draws the pie charts and returns every pie's title.

        :param tmp_path: Scratch directory.
        :param saved: The figure recorder.
        :param overrides: Settings overrides.
        :return: The titles, in drawing order.
        """
        source = build_pli_frames_pta(tmp_path / "pli.pta", n_frames=20)
        settings = ProteinLigandInteractionsPieCharts1PlotSettings.from_dict(
            {"x_axis_representation": "resid", **overrides})
        saved.clear()
        _draw(ia_plot.plot_protein_ligand_interactions_pie_charts_from_file, source,
              group_name="pl_interactions", settings=settings,
              out_dir=tmp_path / f"out{len(overrides)}")
        return [ax.get_title() for fig in saved for ax in fig.axes if ax.get_title()]

    def test_titles_move_by_the_offset(self, tmp_path: Path, saved: list[Figure]) -> None:
        """Residue titles ("45 (n=16)") move; the ``n=`` counts and the overall pie do not."""
        plain = self._titles(tmp_path, saved, {})
        moved = self._titles(tmp_path, saved, {"renumber": True, "renumber_int": OFFSET})
        expected = [re.sub(r"^\d+", lambda m: str(int(m.group()) + OFFSET), title)
                    for title in plain]
        assert any(title[0].isdigit() for title in plain)
        assert moved == expected


class TestHBonds:
    """H-bond occupancy and network label residues the same way as the PPI plots."""

    def test_occupancy_labels_move_by_the_offset(self, tmp_path: Path,
                                                 saved: list[Figure]) -> None:
        """Both residues of every pair are renumbered."""
        source = build_hbonds_frames_pta(tmp_path / "hb.pta")

        def labels(overrides: dict) -> list[str]:
            """Draws the occupancy plot and returns its pair labels."""
            settings = HBondsOccupancy.from_dict({"representation": "resid", **overrides})
            saved.clear()
            _draw(hb_plot.plot_hbonds_occupancy_from_file, source, group_name="hbonds",
                  mode_name="mode2", settings=settings,
                  out_dir=tmp_path / f"out{len(overrides)}")
            return [t.get_text() for t in saved[-1].axes[0].get_yticklabels()]

        plain = labels({})
        moved = labels({"renumber": True, "renumber_int": OFFSET})
        assert plain
        assert _numbers(moved) == _shifted(plain)

    def test_network_node_labels_move_by_the_offset(self) -> None:
        """A node is labelled with the renumbered residue."""
        residue = ("ASN", 242, "A", "PROA")
        plain = HBondsNetwork.from_dict({"representation": "resnameresid"})
        moved = HBondsNetwork.from_dict({"representation": "resnameresid",
                                         "renumber": True, "renumber_int": OFFSET})
        plain.validate()
        moved.validate()
        assert hb_plot._residue_label(residue, plain) == "N242"
        assert hb_plot._residue_label(residue, moved) == "N250"


class TestRMSF:
    """RMSF moves both the residue axis and the ``{resid}`` tick labels."""

    def test_residue_axis_and_ticks_move_by_the_offset(self, tmp_path: Path,
                                                       saved: list[Figure]) -> None:
        """Residues 1-3 are drawn at 9-11 and labelled 9-11."""
        source = build_rmsf_pta(tmp_path / "rmsf.pta")

        def draw(overrides: dict) -> tuple[list[float], list[str]]:
            """Draws the RMSF plot and returns the x data and the tick labels."""
            settings = RMSFPlotSettings.from_dict({"x_axis": "resid",
                                                   "xtick_format": "{resid}", **overrides})
            saved.clear()
            _draw(uni_plot.plot_pta_rmsf_from_file, source, group_name="rmsf",
                  settings=settings, out_dir=tmp_path / f"out{len(overrides)}")
            ax = saved[-1].axes[0]
            xs = sorted({float(x) for line in ax.get_lines() for x in line.get_xdata()})
            return xs, [t.get_text() for t in ax.get_xticklabels()]

        plain_x, plain_ticks = draw({})
        moved_x, moved_ticks = draw({"renumber": True, "renumber_int": OFFSET})
        assert moved_x == [x + OFFSET for x in plain_x]
        assert _numbers(moved_ticks) == _shifted(plain_ticks)


@pytest.mark.parametrize("cls", [ProteinLigandInteractionsPieCharts1PlotSettings,
                                 HBondsOccupancy, HBondsNetwork, RMSFPlotSettings],
                         ids=lambda c: c.__name__)
def test_renumber_is_a_setting(cls: type) -> None:
    """The four plots accept ``renumber`` and ``renumber_int`` like the others."""
    settings = cls.from_dict({"renumber": "True", "renumber_int": "8"})
    settings.validate()
    assert settings.renumber is True
    assert settings.renumber_int == OFFSET
    assert settings._current_warnings == 0
