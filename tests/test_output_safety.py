"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Tests for what `plot pta`, `export pta` and `export psa` do to the output directory.

``--overwrite`` used to delete the whole output directory before anything else was
checked: every unrelated file in it, the input file when it lived there, and the INI
passed with ``-c``. With a bad input the directory was emptied and then the command
failed, so nothing was produced and everything was gone. It now replaces only the
files the command writes.

``export pta`` also replaced an existing ``metadata.json`` even when it then refused
to run because another output already existed, and ``plot pta`` exited 0 when figures
failed. (Exporting a PCA artifact is tested on a real one in test_trajectory_inputs.)
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers.mock_pta import build_pli_frames_pta, build_universal_pta  # noqa: E402

from pharmacon.command_line.exceptions import ValidationError  # noqa: E402


def _parse(module_name: str, argv: list[str]) -> argparse.Namespace:
    """
    Parses a command line through the real parser of one Pharmacon subcommand.

    :param module_name: Module under ``pharmacon.command_line``, e.g. ``"plot.pta"``.
    :param argv: The arguments, starting with the subcommand name.
    :return: The parsed namespace, not yet validated.
    """
    module = importlib.import_module(f"pharmacon.command_line.{module_name}")
    root = argparse.ArgumentParser()
    module.build_parser(root.add_subparsers(dest="command"))
    return root.parse_args(argv)


def _module(module_name: str):
    """
    Imports one Pharmacon subcommand module.

    :param module_name: Module under ``pharmacon.command_line``.
    :return: The module.
    """
    return importlib.import_module(f"pharmacon.command_line.{module_name}")


def _bystanders(directory: Path) -> dict[Path, str]:
    """
    Fills a directory with files that belong to the user, not to Pharmacon.

    :param directory: The directory to fill; created if needed.
    :return: Each file mapped to the text it holds.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sub").mkdir(exist_ok=True)
    files = {
        directory / "notes.txt": "my notes",
        directory / ".hidden": "hidden",
        directory / "sub" / "data.dat": "nested data",
    }
    for path, text in files.items():
        path.write_text(text)
    return files


def _assert_untouched(files: dict[Path, str]) -> None:
    """
    Requires every bystander file to still exist with its original text.

    :param files: The files written by ``_bystanders``.
    """
    for path, text in files.items():
        assert path.is_file(), f"{path.name} was deleted"
        assert path.read_text() == text


def _rmsd(path: Path) -> Path:
    """
    Writes a small single-run RMSD artifact.

    :param path: Where to write it.
    :return: The path.
    """
    return build_universal_pta(path, group="rmsd", series={"a": [1.0, 2.0, 3.0]})


class TestOverwriteKeepsOtherFiles:
    """``--overwrite`` replaces the command's own outputs and nothing else."""

    @pytest.mark.parametrize("module_name, suffix, extra", [
        ("plot.pta", ".pta", []),
        ("export.pta", ".pta", ["-f", "csv"]),
        ("export.psa", ".psa", ["-f", "csv"]),
    ])
    def test_bad_input_leaves_the_directory_alone(self, tmp_path: Path, module_name: str,
                                                  suffix: str, extra: list[str]) -> None:
        """Validation that fails must not have emptied the output directory first."""
        out = tmp_path / "out"
        files = _bystanders(out)
        bad = out / f"broken{suffix}"
        bad.write_text("not an HDF5 file")
        files[bad] = "not an HDF5 file"
        log = ["-l", str(tmp_path / "x.log")] if module_name == "plot.pta" else []
        args = _parse(module_name, [module_name.split(".")[1], "-i", str(bad), "-o", str(out),
                                    "--overwrite", *log, *extra])
        with pytest.raises(Exception):
            _module(module_name).validate(args)
        _assert_untouched(files)

    def test_plot_keeps_input_ini_and_other_files(self, tmp_path: Path) -> None:
        """Plotting into the folder that holds the input and the INI keeps both."""
        out = tmp_path / "work"
        files = _bystanders(out)
        source = _rmsd(out / "rmsd.pta")
        ini = out / "my.ini"
        ini.write_text("[PTA-UNIFIED]\nfig_title = Mine\n")
        files[ini] = ini.read_text()
        module = _module("plot.pta")
        args = _parse("plot.pta", ["pta", "-i", str(source), "-o", str(out), "-c", str(ini),
                                   "--overwrite", "-l", str(tmp_path / "plot.log")])
        module.validate(args)
        module.run(args)
        _assert_untouched(files)
        assert source.is_file()
        assert list(out.glob("*.png")), "no figure was written"

    def test_plot_still_refuses_a_non_empty_directory_without_overwrite(
            self, tmp_path: Path) -> None:
        """Without the flag nothing changes: a non-empty directory is refused."""
        out = tmp_path / "out"
        _bystanders(out)
        source = _rmsd(tmp_path / "rmsd.pta")
        args = _parse("plot.pta", ["pta", "-i", str(source), "-o", str(out),
                                   "-l", str(tmp_path / "plot.log")])
        with pytest.raises(ValidationError):
            _module("plot.pta").validate(args)

    def test_export_keeps_input_and_other_files(self, tmp_path: Path) -> None:
        """Exporting next to the input with --overwrite keeps every other file."""
        out = tmp_path / "work"
        files = _bystanders(out)
        source = _rmsd(out / "rmsd.pta")
        (out / "rmsd.csv").write_text("stale")
        module = _module("export.pta")
        args = _parse("export.pta", ["pta", "-i", str(source), "-f", "csv", "-o", str(out),
                                     "--overwrite"])
        module.validate(args)
        module.run(args)
        _assert_untouched(files)
        assert source.is_file()
        assert (out / "rmsd.csv").read_text() != "stale"


class TestExportMetadata:
    """``metadata.json`` follows the same overwrite rule as every other output."""

    def test_existing_metadata_is_not_replaced_without_overwrite(self, tmp_path: Path) -> None:
        """Without --overwrite an existing metadata.json is refused, not clobbered."""
        out = tmp_path / "out"
        out.mkdir()
        mine = out / "metadata.json"
        mine.write_text('{"mine": true}')
        source = _rmsd(tmp_path / "rmsd.pta")
        module = _module("export.pta")
        args = _parse("export.pta", ["pta", "-i", str(source), "-f", "csv", "-o", str(out)])
        module.validate(args)
        with pytest.raises(ValidationError):
            module.run(args)
        assert mine.read_text() == '{"mine": true}'


class TestPlotExitCode:
    """A figure that could not be drawn makes the command fail, after drawing the rest."""

    def test_failed_figure_fails_the_command(self, tmp_path: Path) -> None:
        """Every residue filtered away fails that figure; the run must not report success."""
        source = build_pli_frames_pta(tmp_path / "pli.pta", n_frames=20)
        ini = tmp_path / "strict.ini"
        ini.write_text("[PLI-HEATMAP-1]\nthreshold = 1.0\n")
        out = tmp_path / "out"
        module = _module("plot.pta")
        args = _parse("plot.pta", ["pta", "-i", str(source), "-o", str(out), "-c", str(ini),
                                   "-l", str(tmp_path / "plot.log")])
        module.validate(args)
        with pytest.raises(RuntimeError, match="not drawn"):
            module.run(args)
        assert list(out.glob("*.png")), "the figures that could be drawn were not written"
