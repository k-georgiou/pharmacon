"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Tests for figures that were drawn wrong, drawn blank, reported but never written, or
drawn without settings the INI documents.

Each test draws the figure through the real plotter and inspects the matplotlib figure
at the moment it is saved.
"""

from __future__ import annotations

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
    build_pca_pta,
    build_pli_frames_pta,
    build_ppi_frames_pta,
    build_rmsf_pta,
    build_universal_pta,
)

from pharmacon.constants.plots import (  # noqa: E402
    HBondsCountPerFrame,
    HBondsOccupancy,
    HBondsTimelinePairs,
    PCAPlotScatterSettings,
    PCAPlotTimeSeriesSettings,
    PlotUniversalSettings,
    ProteinLigandInteractionsHeatmap2PlotSettings,
    ProteinLigandInteractionsStackedColumn1PlotSettings,
    ProteinLigandInteractionsStackedColumn2PlotSettings,
    ProteinProteinInteractionsHeatmap,
    ProteinProteinInteractionsStackedColumnSettings,
    ProteinProteinInteractionsTimelinePairs,
    RMSFPlotSettings,
)
from pharmacon.fileio.pta import PharmaconPTAFile  # noqa: E402
from pharmacon.plotter import hbonds as hb_plot  # noqa: E402
from pharmacon.plotter import interactions as ia_plot  # noqa: E402
from pharmacon.plotter import universal as uni_plot  # noqa: E402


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


def _rmsd(path: Path, values: list[float]) -> Path:
    """
    Writes a single-run RMSD artifact with one selection.

    :param path: Where to write it.
    :param values: One value per frame.
    :return: The path.
    """
    return build_universal_pta(path, group="rmsd", series={"a": values})


class TestAxisLabels:
    """A default axis label must describe what is actually on the axis."""

    @pytest.mark.parametrize("x_axis, label", [
        ("frame_index", "Frame"), ("time_ps", "Time (ps)"),
        ("time_us", "Time (µs)"), ("time_ns", "Time (ns)"),
    ])
    def test_timeseries_label_follows_x_axis(self, tmp_path: Path, saved: list[Figure],
                                             x_axis: str, label: str) -> None:
        """The default "Time (ns)" used to stay on an axis of frames or picoseconds."""
        source = _rmsd(tmp_path / "rmsd.pta", [1.0, 2.0, 3.0])
        settings = PlotUniversalSettings.from_dict({"x_axis": x_axis})
        _draw(uni_plot.plot_pta_timeseries_from_file, source, group_name="rmsd",
              settings=settings, out_dir=tmp_path / "out")
        assert saved[-1].axes[0].get_xlabel() == label

    def test_timeseries_explicit_label_is_kept(self, tmp_path: Path,
                                               saved: list[Figure]) -> None:
        """A label the user wrote is never replaced."""
        source = _rmsd(tmp_path / "rmsd.pta", [1.0, 2.0, 3.0])
        settings = PlotUniversalSettings.from_dict({"x_axis": "frame_index",
                                                    "x_label": "Snapshot"})
        _draw(uni_plot.plot_pta_timeseries_from_file, source, group_name="rmsd",
              settings=settings, out_dir=tmp_path / "out")
        assert saved[-1].axes[0].get_xlabel() == "Snapshot"

    def test_pca_scatter_labels_follow_components(self, tmp_path: Path,
                                                  saved: list[Figure]) -> None:
        """Plotting PC3 against PC1 used to be labelled PC1/PC2."""
        source = build_pca_pta(tmp_path / "pca.pta", group="pca_a")
        settings = PCAPlotScatterSettings.from_dict({"pc_x": 3, "pc_y": 1})
        _draw(uni_plot.plot_pca_scatter_from_file, source, group_name="pca_a",
              settings=settings, out_dir=tmp_path / "out")
        axes = saved[-1].axes[0]
        assert (axes.get_xlabel(), axes.get_ylabel()) == ("PC3", "PC1")

    def test_rmsf_label_follows_x_axis(self, tmp_path: Path, saved: list[Figure]) -> None:
        """The default "Residue" used to stay on an axis of atoms."""
        source = build_rmsf_pta(tmp_path / "rmsf.pta")
        settings = RMSFPlotSettings.from_dict({"x_axis": "atom_name"})
        _draw(uni_plot.plot_pta_rmsf_from_file, source, group_name="rmsf",
              settings=settings, out_dir=tmp_path / "out")
        assert saved[-1].axes[0].get_xlabel() == "Atom"


class TestRMSFAtomTicks:
    """Every overlaid selection is labelled at every position it occupies."""

    def test_overlaid_selections_are_all_labelled(self, tmp_path: Path,
                                                  saved: list[Figure]) -> None:
        """Three CA atoms over six backbone atoms: six ticks, each naming every atom there,
        in the order the selections are drawn (calpha first, as the file lists it)."""
        source = build_rmsf_pta(tmp_path / "rmsf.pta")
        settings = RMSFPlotSettings.from_dict({"x_axis": "atom_name"})
        _draw(uni_plot.plot_pta_rmsf_from_file, source, group_name="rmsf",
              settings=settings, out_dir=tmp_path / "out")
        labels = [t.get_text() for t in saved[-1].axes[0].get_xticklabels()]
        assert labels == ["CA/N", "CA", "CA/C", "N", "CA", "C"]


class TestNothingDrawnInvisibly:
    """A figure must show its data, or fail."""

    def test_single_frame_series_is_visible(self, tmp_path: Path,
                                            saved: list[Figure]) -> None:
        """A one-point line has no length; it is drawn with a marker."""
        source = _rmsd(tmp_path / "rmsd.pta", [1.5])
        _draw(uni_plot.plot_pta_timeseries_from_file, source, group_name="rmsd",
              settings=PlotUniversalSettings.from_dict({}), out_dir=tmp_path / "out")
        line = saved[-1].axes[0].get_lines()[0]
        assert line.get_marker() not in (None, "None", "", " ")

    def test_pca_timeseries_without_any_requested_component_fails(self, tmp_path: Path) -> None:
        """``pcs = 7`` on a four-component file used to draw empty axes."""
        source = build_pca_pta(tmp_path / "pca.pta", group="pca_a", n_components=4)
        settings = PCAPlotTimeSeriesSettings.from_dict({"pcs": [7]})
        with pytest.raises(RuntimeError, match="PC7"):
            _draw(uni_plot.plot_pca_timeseries_from_file, source, group_name="pca_a",
                  settings=settings, out_dir=tmp_path / "out")

    def test_pca_timeseries_draws_the_components_that_exist(self, tmp_path: Path,
                                                            saved: list[Figure]) -> None:
        """``pcs = 1, 7`` draws PC1 and says that PC7 is missing."""
        source = build_pca_pta(tmp_path / "pca.pta", group="pca_a", n_components=4)
        settings = PCAPlotTimeSeriesSettings.from_dict({"pcs": [1, 7]})
        _draw(uni_plot.plot_pca_timeseries_from_file, source, group_name="pca_a",
              settings=settings, out_dir=tmp_path / "out")
        assert [line.get_label() for line in saved[-1].axes[0].get_lines()] == ["PC1"]


class TestReportedButNotWritten:
    """A plot that has nothing to draw raises, so the run lists it as failed."""

    def test_ppi_timeline_with_everything_filtered(self, tmp_path: Path) -> None:
        """A threshold above every pair used to return quietly, counted as Rendered."""
        source = build_ppi_frames_pta(tmp_path / "ppi.pta", n_frames=20)
        settings = ProteinProteinInteractionsTimelinePairs.from_dict({"threshold": 1.0})
        with pytest.raises(RuntimeError):
            _draw(ia_plot.plot_protein_protein_timeline_pairs_from_file, source,
                  group_name="pp_interactions", settings=settings,
                  out_dir=tmp_path / "out", is_merged=False)

    def test_hbonds_timeline_with_everything_filtered(self, tmp_path: Path) -> None:
        """Same for the H-bond timeline, which shares the plotter."""
        source = build_hbonds_frames_pta(tmp_path / "hb.pta", n_frames=20)
        settings = HBondsTimelinePairs.from_dict({"threshold": 1.0})
        with pytest.raises(RuntimeError):
            _draw(ia_plot.plot_protein_protein_timeline_pairs_from_file, source,
                  group_name="hbonds", settings=settings,
                  out_dir=tmp_path / "out", is_merged=False)

    def test_ppi_stacked_column_with_everything_filtered(self, tmp_path: Path) -> None:
        """A threshold above every residue used to return quietly."""
        source = build_ppi_frames_pta(tmp_path / "ppi.pta", n_frames=20)
        settings = ProteinProteinInteractionsStackedColumnSettings.from_dict({"threshold": 1.0})
        with pytest.raises(RuntimeError):
            _draw(ia_plot.plot_protein_protein_interactions_stacked_column_from_file, source,
                  group_name="pp_interactions", mode_name="mode1", settings=settings,
                  out_dir=tmp_path / "out", attach_to_name="mode1", is_merged=False)

    def test_ppi_heatmap_with_everything_filtered(self, tmp_path: Path) -> None:
        """A ``min_total`` above every pair used to return quietly."""
        source = build_ppi_frames_pta(tmp_path / "ppi.pta", n_frames=20)
        settings = ProteinProteinInteractionsHeatmap.from_dict({"min_total": 1000})
        with pytest.raises(RuntimeError):
            _draw(ia_plot.plot_protein_protein_heatmap_freq_from_file, source,
                  group_name="pp_interactions", mode_name="mode1", settings=settings,
                  out_dir=tmp_path / "out", attach_to_name="mode1", is_merged=False)


class TestLegendMargin:
    """A large bottom margin is kept below the top of the plot instead of crashing."""

    @pytest.mark.parametrize("settings_cls, plotter, kwargs", [
        (ProteinLigandInteractionsStackedColumn1PlotSettings,
         "plot_protein_ligand_interactions_stacked_column_1_from_file",
         {"mode_name": "mode1", "attach_to_name": "mode1"}),
        (ProteinLigandInteractionsStackedColumn2PlotSettings,
         "plot_protein_ligand_interactions_stacked_column_2_from_file", {}),
    ])
    def test_pli_stacked_columns(self, tmp_path: Path, saved: list[Figure], settings_cls: type,
                                 plotter: str, kwargs: dict) -> None:
        """0.95 used to raise "bottom cannot be >= top"."""
        source = build_pli_frames_pta(tmp_path / "pli.pta", n_frames=20)
        settings = settings_cls.from_dict({"legend_margin_bottom": 0.95})
        _draw(getattr(ia_plot, plotter), source, group_name="pl_interactions",
              settings=settings, out_dir=tmp_path / "out", is_merged=False, **kwargs)
        assert saved

    def test_ppi_stacked_column(self, tmp_path: Path, saved: list[Figure]) -> None:
        """0.9 with the legend on used to raise "bottom cannot be >= top"."""
        source = build_ppi_frames_pta(tmp_path / "ppi.pta", n_frames=20)
        settings = ProteinProteinInteractionsStackedColumnSettings.from_dict(
            {"legend_margin_bottom": 0.9, "disable_legend": False})
        _draw(ia_plot.plot_protein_protein_interactions_stacked_column_from_file, source,
              group_name="pp_interactions", mode_name="mode1", settings=settings,
              out_dir=tmp_path / "out", attach_to_name="mode1", is_merged=False)
        assert saved


class TestSettingsThatWereIgnored:
    """Documented settings now reach the figure."""

    def test_hbonds_count_axis_limits_and_thinning(self, tmp_path: Path,
                                                   saved: list[Figure]) -> None:
        """x_min/x_max/y_min/y_max and plot_every_n were never read by this plot."""
        source = build_hbonds_frames_pta(tmp_path / "hb.pta", n_frames=20)
        settings = HBondsCountPerFrame.from_dict({"x_min": 2, "x_max": 12, "y_min": 0,
                                                  "y_max": 9, "plot_every_n": 5})
        _draw(hb_plot.plot_hbonds_count_per_frame_from_file, source, group_name="hbonds",
              settings=settings, out_dir=tmp_path / "out")
        axes = saved[-1].axes[0]
        assert axes.get_xlim() == (2.0, 12.0)
        assert axes.get_ylim() == (0.0, 9.0)
        assert len(axes.get_lines()[0].get_xdata()) == 4

    def test_pca_timeseries_fonts_and_legend(self, tmp_path: Path,
                                             saved: list[Figure]) -> None:
        """Tick size, title weight and legend frame/alpha were never applied."""
        source = build_pca_pta(tmp_path / "pca.pta", group="pca_a")
        settings = PCAPlotTimeSeriesSettings.from_dict({
            "font_size_ticks": 21, "font_weight_title": "light",
            "legend_frame": False, "legend_alpha": 0.3})
        _draw(uni_plot.plot_pca_timeseries_from_file, source, group_name="pca_a",
              settings=settings, out_dir=tmp_path / "out")
        axes = saved[-1].axes[0]
        assert axes.get_xticklabels()[0].get_fontsize() == 21
        assert axes.title.get_fontweight() in ("light", 300)
        assert axes.get_legend().get_frame_on() is False

    def test_hbonds_font_family(self, tmp_path: Path, saved: list[Figure]) -> None:
        """The font was set after the figure existed, so its text kept the old one."""
        source = build_hbonds_frames_pta(tmp_path / "hb.pta", n_frames=20)
        settings = HBondsOccupancy.from_dict({"font_family": "dejavu serif"})
        _draw(hb_plot.plot_hbonds_occupancy_from_file, source, group_name="hbonds",
              mode_name="mode2", settings=settings, out_dir=tmp_path / "out")
        assert saved[-1].axes[0].title.get_fontname() == "DejaVu Serif"

    def test_pli_heatmap_2_x_limits(self, tmp_path: Path, saved: list[Figure]) -> None:
        """x_limit_min / x_limit_max select the frames shown; they were never applied."""
        source = build_pli_frames_pta(tmp_path / "pli.pta", n_frames=20)
        settings = ProteinLigandInteractionsHeatmap2PlotSettings.from_dict(
            {"x_limit_min": 5, "x_limit_max": 9})
        _draw(ia_plot.plot_protein_ligand_interactions_heatmap_2_from_file, source,
              group_name="pl_interactions", settings=settings, out_dir=tmp_path / "out")
        image = saved[-1].axes[0].get_images()[0]
        assert image.get_array().shape[1] == 5
