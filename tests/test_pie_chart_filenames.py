"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Each PLI pie chart is saved under its residue label. The label was used as it is, so
the files carried a colon (``001_A:PHE45.png``), which Windows does not allow, and with
generic numbering spaces and brackets as well (``003_A:ILE (ECL2) 175.png``). File names
now keep only letters, digits, dots and hyphens; the titles on the pies are unchanged.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers.mock_pta import build_pli_frames_pta  # noqa: E402

from pharmacon.constants.plots import ProteinLigandInteractionsPieCharts1PlotSettings  # noqa: E402
from pharmacon.fileio.pta import PharmaconPTAFile  # noqa: E402
from pharmacon.plotter import interactions as ia_plot  # noqa: E402
from pharmacon.utils.generic_numbering import (  # noqa: E402
    GenericNumbering,
    use_generic_numbering,
)

_SAFE = re.compile(r"\d{3}_[A-Za-z0-9.\-]+(_[A-Za-z0-9.\-]+)*\.png")


def _pie_files(tmp_path: Path, numbering: GenericNumbering | None) -> list[str]:
    """
    Draws the pie charts and returns the names of the per-residue files.

    :param tmp_path: Scratch directory.
    :param numbering: A generic-numbering table, or None.
    :return: The per-residue file names, sorted.
    """
    source = build_pli_frames_pta(tmp_path / "pli.pta", n_frames=20)
    settings = ProteinLigandInteractionsPieCharts1PlotSettings.from_dict({"fig_dpi": 50})
    use_generic_numbering(settings, numbering)
    out = tmp_path / ("numbered" if numbering else "plain")
    with PharmaconPTAFile(source, mode="r") as pta:
        ia_plot.plot_protein_ligand_interactions_pie_charts_from_file(
            pta, group_name="pl_interactions", settings=settings, out_dir=out)
    return sorted(p.name for p in out.glob("[0-9][0-9][0-9]_*"))


def test_default_labels_give_portable_names(tmp_path: Path) -> None:
    """``A:PHE45`` is saved as ``001_A_PHE45.png``."""
    names = _pie_files(tmp_path, None)
    assert names and all(_SAFE.fullmatch(name) for name in names), names
    assert "001_A_PHE45.png" in names


def test_generic_labels_give_portable_names(tmp_path: Path) -> None:
    """``A:PHE 2.45`` and ``A:ILE (ECL2) 175`` lose their spaces and brackets."""
    table_path = tmp_path / "gpcr.csv"
    table_path.write_text("chain,resname,resid,generic\nA,F,45,2.45\nA,I,175,ECL2\n")
    names = _pie_files(tmp_path, GenericNumbering.from_csv(table_path))
    assert names and all(_SAFE.fullmatch(name) for name in names), names
    assert any(name.endswith("_A_PHE_2.45.png") for name in names), names
    assert any(name.endswith("_A_ILE_ECL2_175.png") for name in names), names


@pytest.mark.parametrize("label, expected", [
    ("A:PHE45", "A_PHE45"),
    ("A:ILE (ECL2) 175", "A_ILE_ECL2_175"),
    ("A:N 6.55x55", "A_N_6.55x55"),
    ("45-PHE", "45-PHE"),
    ("PROA_PHE45", "PROA_PHE45"),
])
def test_label_to_file_name(label: str, expected: str) -> None:
    """Runs of anything but letters, digits, dots and hyphens become one underscore."""
    assert ia_plot._file_safe(label) == expected
