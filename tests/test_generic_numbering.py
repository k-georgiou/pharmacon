"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Generic residue numbering (Ballesteros-Weinstein, GPCRdb) for residue labels.

A CSV gives the generic number of each residue::

    chain,resname,resid,generic
    A,N,250,6.55
    A,E,172,ECL2

A residue is relabelled only when its amino acid and its number (after ``renumber``)
both match a row, and its chain or segment too when the table has a ``chain`` column.
A helix number replaces the residue number (``N 6.55``); a region name is shown beside
it (``E (ECL2) 172``). Anything else keeps its usual label, and each plot reports the
residues that were missing from the table or did not match it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from pharmacon.utils.generic_numbering import (
    GenericNumbering,
    residue_label,
    use_generic_numbering,
)


def _table(tmp_path: Path, text: str, name: str = "gpcr.csv") -> GenericNumbering:
    """
    Writes a CSV and loads it.

    :param tmp_path: Scratch directory.
    :param text: The CSV text.
    :param name: The file name.
    :return: The loaded table.
    """
    path = tmp_path / name
    path.write_text(text)
    return GenericNumbering.from_csv(path)


class _Settings:
    """The two attributes a plot's settings carry that ``residue_label`` reads."""

    def __init__(self, numbering: GenericNumbering | None) -> None:
        """
        Attaches a table the way the plot command does.

        :param numbering: The table, or None.
        """
        use_generic_numbering(self, numbering)


GPCR = """chain,resname,resid,generic
A,N,250,6.55
A,E,172,ECL2
A,D,113,3x32
A,W,286,6.48x48
A,H,90,2.50
"""


class TestLoading:
    """The table is checked when it is read, so a bad table never reaches a plot."""

    def test_rows_without_a_chain_column(self, tmp_path: Path) -> None:
        """``chain`` is optional; three-letter names are accepted."""
        table = _table(tmp_path, "resname,resid,generic\nASN,250,6.55\nE,172,ECL2\n")
        assert table.lookup("N", 250, "A", "PROA") == "6.55"
        assert table.lookup("GLU", 172, "B", "PROB") == "ECL2"

    def test_comments_blank_lines_and_spaces_are_ignored(self, tmp_path: Path) -> None:
        """``#`` lines, empty lines and spaces around the values are allowed."""
        table = _table(tmp_path, "# receptor X\n Resname , resid , Generic \n\n N , 250 , 6.55 \n")
        assert table.lookup("N", 250) == "6.55"

    @pytest.mark.parametrize("text, message", [
        ("", "empty"),
        ("resname,generic\nN,6.55\n", "resid"),
        ("resname,resid,generic,colour\nN,250,6.55,red\n", "colour"),
        ("resname,resid,generic\nN,two-fifty,6.55\n", "line 2"),
        ("resname,resid,generic\nXYZ,250,6.55\n", "XYZ"),
        ("resname,resid,generic\nN,250,\n", "line 2"),
        ("resname,resid,generic\nN,250,6.55\nD,250,6.56\n", "twice"),
        ("chain,resname,resid,generic\nA,N,250,6.55\nA,N,250,6.55\n", "twice"),
        ("resname,resid,generic\n", "no rows"),
    ], ids=["empty", "missing-column", "unknown-column", "bad-resid", "unknown-aa",
            "empty-generic", "duplicate", "duplicate-chain", "no-rows"])
    def test_bad_tables_are_refused(self, tmp_path: Path, text: str, message: str) -> None:
        """Each problem is reported with what is wrong and where."""
        with pytest.raises(ValueError, match=message):
            _table(tmp_path, text)

    def test_the_same_number_on_two_chains_is_allowed(self, tmp_path: Path) -> None:
        """A dimer lists each chain separately."""
        table = _table(tmp_path, "chain,resname,resid,generic\nA,N,250,6.55\nB,N,250,6.55\n")
        assert table.lookup("N", 250, "B", "PROB") == "6.55"


class TestLabels:
    """How a matched residue is written."""

    @pytest.mark.parametrize("template, resname, resid, expected", [
        ("resnameresid", "N", 250, "N 6.55"),
        ("chainid:resnameresid", "N", 250, "A:N 6.55"),
        ("resnameresid", "ASN", 250, "ASN 6.55"),
        ("resnameresid", "E", 172, "E (ECL2) 172"),
        ("chainid:resnameresid", "E", 172, "A:E (ECL2) 172"),
        ("resnameresid", "D", 113, "D 3x32"),
        ("resnameresid", "W", 286, "W 6.48x48"),
        ("resid", "N", 250, "6.55"),
        ("resname-resid", "N", 250, "N-6.55"),
        ("resnameresid", "HSD", 90, "HSD 2.50"),
    ])
    def test_matched_residues(self, tmp_path: Path, template: str, resname: str,
                              resid: int, expected: str) -> None:
        """Helix numbers replace the residue number, as written; regions sit beside it."""
        settings = _Settings(_table(tmp_path, GPCR))
        assert residue_label(template, resname, resid, "A", "PROA", settings) == expected

    def test_without_a_table_nothing_changes(self) -> None:
        """No table: the label is exactly what it was before this feature."""
        for settings in (_Settings(None), object()):
            assert residue_label("chainid:resnameresid", "N", 250, "A", "PROA",
                                 settings) == "A:N250"

    def test_unmatched_residues_keep_their_label(self, tmp_path: Path) -> None:
        """Missing, mismatched and non-protein residues are left as they are."""
        settings = _Settings(_table(tmp_path, GPCR))
        assert residue_label("resnameresid", "G", 48, "A", "PROA", settings) == "G48"
        assert residue_label("resnameresid", "D", 250, "A", "PROA", settings) == "D250"
        assert residue_label("resnameresid", "LIG", 1, "A", "LIGA", settings) == "LIG1"

    def test_chain_or_segment_must_match(self, tmp_path: Path) -> None:
        """With a ``chain`` column, the row applies to that chain or segment only."""
        settings = _Settings(_table(tmp_path, GPCR))
        assert residue_label("resnameresid", "N", 250, "B", "PROB", settings) == "N250"
        assert residue_label("resnameresid", "N", 250, "X", "A", settings) == "N 6.55"

    def test_residue_text_for_tick_formats(self, tmp_path: Path) -> None:
        """``residue_text`` is the number part alone, used by RMSF's ``{generic}``."""
        table = _table(tmp_path, GPCR)
        assert table.residue_text("ASN", 250) == "6.55"
        assert table.residue_text("GLU", 172) == "(ECL2) 172"
        assert table.residue_text("GLY", 48) == "48"


class TestReport:
    """Each plot says once which residues were missing or did not match."""

    def test_missing_and_mismatched_are_reported_once(self, tmp_path: Path,
                                                      caplog: pytest.LogCaptureFixture) -> None:
        """One line each, naming the residues; the record is then cleared."""
        table = _table(tmp_path, GPCR)
        settings = _Settings(table)
        for _ in range(3):
            residue_label("resnameresid", "G", 48, "A", "PROA", settings)
            residue_label("resnameresid", "D", 250, "A", "PROA", settings)
            residue_label("resnameresid", "N", 250, "A", "PROA", settings)
        with caplog.at_level(logging.WARNING):
            table.report("pli/heatmap")
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        assert "A:G48" in warnings[0] and "pli/heatmap" in warnings[0]
        assert "A:D250" in warnings[1] and "N250" in warnings[1]

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            table.report("pli/heatmap")
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_other_chains_and_non_protein_are_not_reported(
            self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """A G protein on chain B, the ligand and water are not expected in a chain-A table."""
        table = _table(tmp_path, GPCR)
        settings = _Settings(table)
        residue_label("resnameresid", "K", 215, "B", "PROB", settings)
        residue_label("resnameresid", "LIG", 1, "A", "LIGA", settings)
        residue_label("resnameresid", "HOH", 7, "W", "SOLV", settings)
        with caplog.at_level(logging.WARNING):
            table.report("ppi/heatmap")
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
