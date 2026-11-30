"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

In an INI file a ``#`` starts a comment, so ``bg_color = #000000`` used to reach the
plot as an empty value: the colour the user chose was dropped without a word and the
default was drawn instead. For colour keys the loader now reads such a value back.
"""

from __future__ import annotations

from pathlib import Path

from pharmacon.utils.ini import namespace_to_dict, read_ini


def _read(tmp_path: Path, body: str) -> dict:
    """
    Writes a one-section INI and reads it back the way ``plot pta`` does.

    :param tmp_path: A temporary directory.
    :param body: The lines under the section header.
    :return: The section as a dictionary.
    """
    path = tmp_path / "plot.ini"
    path.write_text("[PTA-UNIFIED]\n" + body, encoding="utf-8")
    return namespace_to_dict(read_ini(path))["PTA-UNIFIED"]


def test_unquoted_hex_colour_is_read(tmp_path: Path) -> None:
    """A single unquoted hex colour is the colour, not an empty value."""
    assert _read(tmp_path, "bg_color = #000000\n")["bg_color"] == "#000000"


def test_unquoted_hex_colour_list_is_read(tmp_path: Path) -> None:
    """A list of unquoted hex colours is the list."""
    section = _read(tmp_path, "line_colors = #d62728, #2ca02c\n")
    assert section["line_colors"] == ["#d62728", "#2ca02c"]


def test_unquoted_hex_colour_followed_by_a_comment(tmp_path: Path) -> None:
    """A real comment after the colour is still a comment."""
    section = _read(tmp_path, "grid_color = #cccccc   # grid colour\n")
    assert section["grid_color"] == "#cccccc"


def test_quoted_hex_colour_is_unchanged(tmp_path: Path) -> None:
    """The documented, quoted form keeps working exactly as before."""
    section = _read(tmp_path, 'line_colors = "#1f77b4", "#ff7f0e"  # two series\n')
    assert section["line_colors"] == ["#1f77b4", "#ff7f0e"]


def test_comment_on_an_empty_colour_key_stays_empty(tmp_path: Path) -> None:
    """``grid_color =   # leave empty`` is still an empty value: the default."""
    section = _read(tmp_path, "grid_color =   # leave empty for the default\n")
    assert section["grid_color"] == ""


def test_non_colour_key_is_not_touched(tmp_path: Path) -> None:
    """Only colour keys are read back; a hex-looking comment elsewhere stays a comment."""
    assert _read(tmp_path, "fig_title = #bad\n")["fig_title"] == ""
