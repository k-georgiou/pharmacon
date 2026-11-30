"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Generic numbering in the plots: the INI names the table once, at the top of the file,
and every plot that labels amino-acid residues uses it.

Each residue plot is drawn twice from the same data, without and with a table that
covers every residue in it, and every label must have changed exactly as the table says
and nothing else: ``A:F45`` becomes ``A:F 2.45``, ``A:I175`` becomes ``A:I (ECL2) 175``.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import matplotlib
import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers.mock_pta import (  # noqa: E402
    build_hbonds_frames_pta,
    build_pli_frames_pta,
    build_ppi_frames_pta,
    build_rmsf_pta,
)

from pharmacon.command_line.exceptions import ValidationError  # noqa: E402
from pharmacon.constants.plots import (  # noqa: E402
    HBondsHeatmap,
    HBondsNetwork,
    HBondsOccupancy,
    HBondsTimelinePairs,
    ProteinLigandInteractionsHeatmap1PlotSettings,
    ProteinLigandInteractionsLigandMonitorSettings,
    ProteinLigandInteractionsPieCharts1PlotSettings,
    ProteinLigandInteractionsStackedColumn1PlotSettings,
    ProteinLigandInteractionsStackedColumn2PlotSettings,
    ProteinProteinInteractionsHeatmap,
    ProteinProteinInteractionsStackedColumnSettings,
    ProteinProteinInteractionsTimelinePairs,
    RMSFPlotSettings,
)
from pharmacon.constants.smarts import AA3_to_AA1  # noqa: E402
from pharmacon.fileio.pta import PharmaconPTAFile  # noqa: E402
from pharmacon.plotter import hbonds as H  # noqa: E402
from pharmacon.plotter import interactions as I  # noqa: E402
from pharmacon.plotter import universal as U  # noqa: E402
from pharmacon.utils.generic_numbering import (  # noqa: E402
    GenericNumbering,
    use_generic_numbering,
)

#: Every residue in the mock interaction files, with a helix number, a GPCRdb number or
#: a region name, so all three kinds of label are drawn.
GENERIC: dict[tuple[str, str, int], str] = {
    ("A", "F", 45): "2.45", ("A", "I", 175): "ECL2", ("A", "D", 102): "3.32",
    ("A", "N", 184): "6x55", ("A", "R", 150): "4.50", ("A", "Y", 77): "2.60",
    ("A", "W", 32): "1.32", ("A", "E", 68): "ICL1", ("A", "H", 90): "2.50",
    ("A", "Q", 92): "2.52",
    ("B", "V", 200): "5.50", ("B", "K", 215): "ICL3", ("B", "E", 220): "6.30",
    ("B", "W", 230): "6.40",
}

# Pairs are joined with "_" or "-" ("A:PHE45_B:VAL200"), so word boundaries will not do.
_LABEL = re.compile(r"(?<![A-Za-z0-9])(?P<chain>[AB]):(?P<resname>[A-Z]{1,3})(?P<resid>\d+)(?!\d)")


def _write_table(path: Path) -> Path:
    """
    Writes the table above as the CSV a user would.

    :param path: Where to write it.
    :return: The path.
    """
    rows = [f"{c},{aa},{rid},{g}" for (c, aa, rid), g in GENERIC.items()]
    path.write_text("chain,resname,resid,generic\n" + "\n".join(rows) + "\n")
    return path


def _expected(text: str) -> str:
    """
    Rewrites every residue in a label the way the table says.

    :param text: A label drawn without the table.
    :return: The label the table must produce.
    """
    def one(match: re.Match) -> str:
        """Rewrites one ``chain:resnameresid``."""
        name = match["resname"]
        aa = AA3_to_AA1.get(name, name)
        generic = GENERIC.get((match["chain"], aa, int(match["resid"])))
        if generic is None:
            return match.group()
        if re.fullmatch(r"\d+(\.\d+x\d+|\.\d+|x\d+)", generic):
            return f"{match['chain']}:{name} {generic}"
        return f"{match['chain']}:{name} ({generic}) {match['resid']}"
    return _LABEL.sub(one, text)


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


def _texts(figures: list[Figure]) -> Counter:
    """
    Every piece of text drawn on the figures.

    :param figures: The saved figures.
    :return: The texts, counted.
    """
    return Counter(t.get_text() for fig in figures for t in fig.findobj(Text) if t.get_text())


PLI = ("pli", build_pli_frames_pta, "pl_interactions")
PPI = ("ppi", build_ppi_frames_pta, "pp_interactions")
HB = ("hb", build_hbonds_frames_pta, "hbonds")

CASES: list[tuple[str, tuple, type, Callable[..., None]]] = [
    ("pli_stacked_column_1", PLI, ProteinLigandInteractionsStackedColumn1PlotSettings,
     lambda f, g, o, s: I.plot_protein_ligand_interactions_stacked_column_1_from_file(
         f, group_name=g, mode_name="mode1", settings=s, out_dir=o, is_merged=False)),
    ("pli_stacked_column_2", PLI, ProteinLigandInteractionsStackedColumn2PlotSettings,
     lambda f, g, o, s: I.plot_protein_ligand_interactions_stacked_column_2_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("pli_heatmap_1", PLI, ProteinLigandInteractionsHeatmap1PlotSettings,
     lambda f, g, o, s: I.plot_protein_ligand_interactions_heatmap_1_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("pli_pie_charts", PLI, ProteinLigandInteractionsPieCharts1PlotSettings,
     lambda f, g, o, s: I.plot_protein_ligand_interactions_pie_charts_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("pli_ligand_monitor", PLI, ProteinLigandInteractionsLigandMonitorSettings,
     lambda f, g, o, s: I.plot_protein_ligand_interactions_ligand_monitor_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("ppi_heatmap", PPI, ProteinProteinInteractionsHeatmap,
     lambda f, g, o, s: I.plot_protein_protein_heatmap_freq_from_file(
         f, group_name=g, mode_name="mode1", settings=s, out_dir=o, is_merged=False)),
    ("ppi_stacked_column", PPI, ProteinProteinInteractionsStackedColumnSettings,
     lambda f, g, o, s: I.plot_protein_protein_interactions_stacked_column_from_file(
         f, group_name=g, mode_name="mode1", settings=s, out_dir=o, is_merged=False)),
    ("ppi_timeline_pairs", PPI, ProteinProteinInteractionsTimelinePairs,
     lambda f, g, o, s: I.plot_protein_protein_timeline_pairs_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("hbonds_heatmap", HB, HBondsHeatmap,
     lambda f, g, o, s: I.plot_protein_protein_heatmap_freq_from_file(
         f, group_name=g, mode_name="mode1", settings=s, out_dir=o, is_merged=False)),
    ("hbonds_timeline_pairs", HB, HBondsTimelinePairs,
     lambda f, g, o, s: I.plot_protein_protein_timeline_pairs_from_file(
         f, group_name=g, settings=s, out_dir=o, is_merged=False)),
    ("hbonds_occupancy", HB, HBondsOccupancy,
     lambda f, g, o, s: H.plot_hbonds_occupancy_from_file(
         f, group_name=g, mode_name="mode2", settings=s, out_dir=o)),
    ("hbonds_network", HB, HBondsNetwork,
     lambda f, g, o, s: H.plot_hbonds_network_from_file(
         f, group_name=g, settings=s, out_dir=o)),
]


@pytest.mark.parametrize("name, source, cls, draw", CASES, ids=[c[0] for c in CASES])
def test_every_residue_plot_uses_the_table(tmp_path: Path, saved: list[Figure], name: str,
                                           source: tuple, cls: type,
                                           draw: Callable[..., None]) -> None:
    """Every residue label changes as the table says; every other text stays the same."""
    _, build, group = source
    data = build(tmp_path / f"{name}.pta")
    table = GenericNumbering.from_csv(_write_table(tmp_path / "gpcr.csv"))

    def render(numbering: GenericNumbering | None, out: str) -> Counter:
        """Draws the plot and returns its texts."""
        settings = cls.from_dict({"fig_dpi": 60, "label_top_n": -1}
                                 if cls is HBondsNetwork else {"fig_dpi": 60})
        use_generic_numbering(settings, numbering)
        saved.clear()
        with PharmaconPTAFile(data, mode="r") as pta:
            draw(pta, group, tmp_path / out, settings)
        return _texts(saved)

    plain = render(None, "plain")
    numbered = render(table, "numbered")
    assert any(_LABEL.search(text) for text in plain), "no residue label was drawn"
    assert numbered == Counter({_expected(t): n for t, n in plain.items()})


def test_rmsf_ticks_take_the_generic_field(tmp_path: Path, saved: list[Figure]) -> None:
    """``{generic}`` in xtick_format is the helix number, the region or the residue number."""
    data = build_rmsf_pta(tmp_path / "rmsf.pta")
    (tmp_path / "t.csv").write_text("resname,resid,generic\nA,1,1.30\nG,2,ICL1\n")
    settings = RMSFPlotSettings.from_dict({"x_axis": "resid",
                                           "xtick_format": "{resname} {generic}"})
    assert settings._current_warnings == 0
    use_generic_numbering(settings, GenericNumbering.from_csv(tmp_path / "t.csv"))
    with PharmaconPTAFile(data, mode="r") as pta:
        U.plot_pta_rmsf_from_file(pta, group_name="rmsf", settings=settings,
                                  out_dir=tmp_path / "out")
    ticks = [t.get_text() for t in saved[-1].axes[0].get_xticklabels()]
    assert ticks == ["ALA 1.30", "GLY (ICL1) 2", "SER 3"]


# ------------------------------------------------------------------ the plot command

def _parse(argv: list[str]) -> argparse.Namespace:
    """
    Parses a ``plot pta`` command line through the real parser.

    :param argv: The arguments after ``pta``.
    :return: The parsed namespace, not yet validated.
    """
    module = importlib.import_module("pharmacon.command_line.plot.pta")
    root = argparse.ArgumentParser()
    module.build_parser(root.add_subparsers(dest="command"))
    return root.parse_args(["pta", *argv])


def _validate(tmp_path: Path, ini_text: str) -> argparse.Namespace:
    """
    Validates ``plot pta`` with an INI file, the way the command does.

    :param tmp_path: Scratch directory.
    :param ini_text: The INI file's text.
    :return: The validated namespace.
    """
    data = build_ppi_frames_pta(tmp_path / "ppi.pta")
    folder = tmp_path / "configs"
    folder.mkdir(exist_ok=True)
    ini = folder / "plots.ini"
    ini.write_text(ini_text)
    args = _parse(["-i", str(data), "-o", str(tmp_path / "out"), "-c", str(ini),
                   "-l", str(tmp_path / "plot.log")])
    importlib.import_module("pharmacon.command_line.plot.pta").validate(args)
    return args


class TestPlotCommand:
    """The INI names the table once, before the first section."""

    def test_table_is_read_relative_to_the_ini(self, tmp_path: Path) -> None:
        """A relative path is taken from the INI's own folder, not the working directory."""
        (tmp_path / "configs").mkdir()
        _write_table(tmp_path / "configs" / "gpcr.csv")
        args = _validate(tmp_path, "generic_numbering = gpcr.csv\n\n[PPI-HEATMAP]\nfig_dpi = 60\n")
        assert isinstance(args.generic_numbering, GenericNumbering)
        assert args.generic_numbering.lookup("F", 45, "A", "PROA") == "2.45"

    def test_no_key_means_no_table(self, tmp_path: Path) -> None:
        """Without the key nothing changes."""
        args = _validate(tmp_path, "[PPI-HEATMAP]\nfig_dpi = 60\n")
        assert args.generic_numbering is None

    @pytest.mark.parametrize("csv_text, message", [
        (None, "not found"),
        ("resname,resid\nN,250\n", "generic"),
    ], ids=["missing-file", "bad-table"])
    def test_a_bad_table_stops_the_command(self, tmp_path: Path, csv_text: str | None,
                                           message: str) -> None:
        """The command refuses to run rather than drawing figures without the numbering."""
        if csv_text is not None:
            (tmp_path / "configs").mkdir()
            (tmp_path / "configs" / "gpcr.csv").write_text(csv_text)
        with pytest.raises(ValidationError, match=message):
            _validate(tmp_path, "generic_numbering = gpcr.csv\n")

    def test_every_plot_of_the_run_is_relabelled(self, tmp_path: Path,
                                                 saved: list[Figure]) -> None:
        """End to end: the PPI plots of a run all carry the generic numbers."""
        (tmp_path / "configs").mkdir()
        _write_table(tmp_path / "configs" / "gpcr.csv")
        args = _validate(tmp_path, "generic_numbering = gpcr.csv\n")
        importlib.import_module("pharmacon.command_line.plot.pta").run(args)
        texts = _texts(saved)
        assert any(re.search(r"A:(F|PHE) 2\.45", t) for t in texts)
        assert not any(re.search(r"(?<![A-Za-z0-9])A:(F|PHE)45(?!\d)", t) for t in texts)
