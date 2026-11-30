"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Tests for trajectory-command inputs that used to be accepted and then gave wrong
numbers, or crashed only after the whole trajectory had been processed.

- The PCA explained-variance ratio was divided by the variance of the computed
  components only, so it changed with ``-c`` and always summed to 1.
- Two selections given the same ``-n`` name were pooled into one row (rmsd) or one
  silently replaced the other (pca); a ``/`` in a name split the HDF5 group.
- Empty or out-of-range frame windows, a single-frame PCA and a ``-c`` larger than the
  selection allows were refused only after the computation, leaving a half-written file.
- An upper-case ``.PTA`` output passed validation and was rejected when writing.
- ``-prt`` is required by pl-interactions but was not marked so.
- ``distances`` checked for empty selections at frame 0 instead of the first frame
  analysed, refusing a valid window.
- The statistics tables recorded the exclusive end of the window as the last frame.
- ``dump pta --disable-file-metadata`` printed the file metadata it was told to hide.

The tests run the real commands on the small adenylate-kinase system shipped with
MDAnalysisTests.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from pharmacon.command_line.exceptions import ValidationError

datafiles = pytest.importorskip("MDAnalysisTests.datafiles")
PSF: str = datafiles.PSF
DCD: str = datafiles.DCD

FEW_CA: str = "name CA and resid 1:12"
OTHER_CA: str = "name CA and resid 13:24"


def _module(module_name: str):
    """
    Imports one Pharmacon subcommand module.

    :param module_name: Module under ``pharmacon.command_line``.
    :return: The module.
    """
    return importlib.import_module(f"pharmacon.command_line.{module_name}")


def _parse(module_name: str, argv: list[str]) -> argparse.Namespace:
    """
    Parses a command line through the real parser of one Pharmacon subcommand.

    :param module_name: Module under ``pharmacon.command_line``, e.g. ``"trajectory.rmsd"``.
    :param argv: The arguments, starting with the subcommand name.
    :return: The parsed namespace, not yet validated.
    """
    root = argparse.ArgumentParser()
    _module(module_name).build_parser(root.add_subparsers(dest="command"))
    return root.parse_args(argv)


def _command(module_name: str, tmp_path: Path, extra: list[str],
             output: str = "out.pta") -> argparse.Namespace:
    """
    Builds a trajectory command line on the adenylate-kinase test system.

    :param module_name: Module under ``pharmacon.command_line``.
    :param tmp_path: Directory for the output and log.
    :param extra: Selection, name and frame arguments.
    :param output: Output file name.
    :return: The parsed namespace.
    """
    sub = module_name.split(".")[1].replace("_", "-")
    argv = [sub, "-p", PSF, "-x", DCD, *extra,
            "-o", str(tmp_path / output), "-l", str(tmp_path / "run.log")]
    return _parse(module_name, argv)


def _run(module_name: str, tmp_path: Path, extra: list[str],
         output: str = "out.pta") -> Path:
    """
    Validates and runs a trajectory command.

    :param module_name: Module under ``pharmacon.command_line``.
    :param tmp_path: Directory for the output and log.
    :param extra: Selection, name and frame arguments.
    :param output: Output file name.
    :return: The output file.
    """
    args = _command(module_name, tmp_path, extra, output)
    module = _module(module_name)
    module.validate(args)
    module.run(args)
    return Path(args.output)


SELECTION_ARGS: dict[str, list[str]] = {
    "trajectory.rmsd": ["-sel", FEW_CA, OTHER_CA, "-f", "name CA"],
    "trajectory.rmsf": ["-sel", FEW_CA, OTHER_CA, "-f", "name CA"],
    "trajectory.pca": ["-sel", FEW_CA, OTHER_CA],
    "trajectory.angles": ["-sel", "index 0 or index 4 or index 8",
                          "index 12 or index 16 or index 20"],
    "trajectory.distances": ["-sel1", "resid 1", "resid 3", "-sel2", "resid 2", "resid 4",
                             "-m", "COG", "COG"],
}


class TestSelectionNames:
    """Names identify the stored series, so they must be unique and must not split groups."""

    @pytest.mark.parametrize("module_name", sorted(SELECTION_ARGS))
    def test_repeated_name_is_refused(self, tmp_path: Path, module_name: str) -> None:
        """``-n a a`` would pool or overwrite two series; it is refused up front."""
        args = _command(module_name, tmp_path, [*SELECTION_ARGS[module_name], "-n", "a", "a"])
        with pytest.raises(ValidationError, match="'a'"):
            _module(module_name).validate(args)

    @pytest.mark.parametrize("module_name", sorted(SELECTION_ARGS))
    def test_slash_in_name_is_refused(self, tmp_path: Path, module_name: str) -> None:
        """A ``/`` would nest HDF5 groups and leave an unusable file."""
        args = _command(module_name, tmp_path, [*SELECTION_ARGS[module_name], "-n", "a/b", "c"])
        with pytest.raises(ValidationError, match="/"):
            _module(module_name).validate(args)


class TestFrameWindow:
    """An empty or out-of-range window is refused before any frame is processed."""

    def test_end_equal_to_begin_is_refused(self, tmp_path: Path) -> None:
        """``-e`` is exclusive, so ``-b 5 -e 5`` selects no frame at all."""
        args = _command("trajectory.rmsd", tmp_path,
                        ["-sel", FEW_CA, "-n", "a", "-f", "name CA", "-b", "5", "-e", "5"])
        with pytest.raises(ValidationError):
            _module("trajectory.rmsd").validate(args)

    @pytest.mark.parametrize("module_name", sorted(SELECTION_ARGS))
    def test_begin_past_the_last_frame_is_refused_before_writing(
            self, tmp_path: Path, module_name: str) -> None:
        """``-b`` beyond the trajectory used to crash late and leave a stub file."""
        names = ["-n", "a", "b"]
        with pytest.raises(Exception, match="frame"):
            _run(module_name, tmp_path, [*SELECTION_ARGS[module_name], *names, "-b", "500"])
        assert not (tmp_path / "out.pta").exists()


class TestPCA:
    """Explained-variance ratios and the component count."""

    @staticmethod
    def _ratios(path: Path) -> list[float]:
        """
        Reads the stored explained-variance ratio of every component.

        :param path: A PCA artifact.
        :return: The ratios, first component first.
        """
        with h5py.File(path, "r") as handle:
            rows = handle["pca_a/frame_0/pca"][()]
        records = [json.loads(r.decode() if isinstance(r, bytes) else r) for r in rows]
        return [float(r["variance_ratio"]) for r in records]

    def test_ratio_does_not_depend_on_the_number_of_components(self, tmp_path: Path) -> None:
        """The share of PC1 is a property of the data, not of ``-c``."""
        three = self._ratios(_run("trajectory.pca", tmp_path,
                                  ["-sel", FEW_CA, "-n", "a", "-c", "3"], "c3.pta"))
        eight = self._ratios(_run("trajectory.pca", tmp_path,
                                  ["-sel", FEW_CA, "-n", "a", "-c", "8"], "c8.pta"))
        assert three[0] == pytest.approx(eight[0], rel=1e-6)
        assert sum(three) < 1.0

    def test_ratio_matches_the_full_spectrum(self, tmp_path: Path) -> None:
        """PC1's share equals its eigenvalue over the total variance of the selection."""
        import MDAnalysis as mda
        from MDAnalysis.analysis import pca

        ratios = self._ratios(_run("trajectory.pca", tmp_path,
                                   ["-sel", FEW_CA, "-n", "a", "-c", "3"]))
        full = pca.PCA(mda.Universe(PSF, DCD), select=FEW_CA, align=True).run()
        expected = float(np.real(full.results.cumulated_variance[0]))
        assert ratios[0] == pytest.approx(expected, rel=1e-4)

    def test_summary_does_not_claim_coverage_it_lacks(self, tmp_path: Path) -> None:
        """Three components holding under 95 % must not be reported as reaching 95 %."""
        from pharmacon.fileio.pta import PharmaconPTAFile
        from pharmacon.plotter.universal import export_pca_summary

        source = _run("trajectory.pca", tmp_path, ["-sel", FEW_CA, "-n", "a", "-c", "3"])
        assert sum(self._ratios(source)) < 0.95
        out = tmp_path / "summary"
        out.mkdir()
        with PharmaconPTAFile(source, mode="r") as pta:
            export_pca_summary(pta, group_name="pca_a", out_dir=out,
                               min_basin_population_count=1)
        summary = json.loads((out / "pca_summary.json").read_text())

        def _find(node: object) -> dict | None:
            """Finds the coverage table anywhere in the summary."""
            if isinstance(node, dict):
                if "coverage_thresholds" in node:
                    return node["coverage_thresholds"]
                for value in node.values():
                    found = _find(value)
                    if found is not None:
                        return found
            return None

        assert _find(summary)["95_percent"] is None

    def test_more_components_than_coordinates_is_refused_before_writing(
            self, tmp_path: Path) -> None:
        """Four atoms have 12 coordinates; ``-c 20`` crashed after the PCA had run."""
        with pytest.raises(Exception, match="component"):
            _run("trajectory.pca", tmp_path, ["-sel", "name CA and resid 1:4", "-n", "a",
                                               "-c", "20"])
        assert not (tmp_path / "out.pta").exists()

    def test_more_components_than_frames_is_reported(self, tmp_path: Path) -> None:
        """Five frames cannot give eight informative components; that used to pass silently."""
        _run("trajectory.pca", tmp_path, ["-sel", FEW_CA, "-n", "a", "-c", "8", "-e", "5"])
        assert "carry no variance" in (tmp_path / "run.log").read_text()

    def test_single_frame_is_refused_before_writing(self, tmp_path: Path) -> None:
        """A covariance needs at least two frames."""
        with pytest.raises(Exception, match="frame"):
            _run("trajectory.pca", tmp_path, ["-sel", FEW_CA, "-n", "a", "-b", "97"])
        assert not (tmp_path / "out.pta").exists()

    def test_pca_artifact_exports(self, tmp_path: Path) -> None:
        """A real PCA artifact exports its table (it used to export nothing)."""
        source = _run("trajectory.pca", tmp_path, ["-sel", FEW_CA, "-n", "a", "-c", "3"])
        out = tmp_path / "exported"
        args = _parse("export.pta", ["pta", "-i", str(source), "-f", "csv", "-o", str(out)])
        module = _module("export.pta")
        module.validate(args)
        module.run(args)
        assert (out / "pca_a.csv").is_file()


class TestOutputName:
    """The output suffix is matched without regard to case."""

    def test_upper_case_suffix_is_written(self, tmp_path: Path) -> None:
        """``-o run.PTA`` passed validation and was then rejected when writing."""
        path = _run("trajectory.rmsd", tmp_path,
                    ["-sel", FEW_CA, "-n", "a", "-f", "name CA", "-e", "5"], "run.PTA")
        assert path.is_file()


class TestPLInteractions:
    """``-prt`` has no usable default."""

    def test_protein_selection_is_required(self, tmp_path: Path) -> None:
        """Omitting it used to fail only after the trajectory was loaded."""
        with pytest.raises(SystemExit):
            _parse("trajectory.pl_interactions",
                   ["pl-interactions", "-p", PSF, "-x", DCD, "-lig", "resname LIG"])


class TestDistancesWindow:
    """Selections are checked at the first frame analysed."""

    def test_selection_empty_only_at_frame_zero_is_accepted(self, tmp_path: Path) -> None:
        """A coordinate-based selection empty at frame 0 but not at ``-b`` is valid."""
        import MDAnalysis as mda

        universe = mda.Universe(PSF, DCD)
        z0 = float(universe.trajectory[0].positions[0, 2])
        z5 = float(universe.trajectory[5].positions[0, 2])
        assert z0 != z5
        cut = (z0 + z5) / 2.0
        op = ">" if z5 > z0 else "<"
        moving = f"index 0 and prop z {op} {cut:.4f}"
        path = _run("trajectory.distances", tmp_path,
                    ["-sel1", moving, "-sel2", "index 100", "-m", "COG", "-n", "d",
                     "-b", "5", "-e", "6"])
        assert path.is_file()


class TestStatisticsWindow:
    """``frame_end`` is the last frame used, as ``end_inclusive = True`` says."""

    def test_rmsd_statistics_record_the_last_frame_used(self, tmp_path: Path) -> None:
        """Ten frames, 0 to 9: the table must say 9, not 10."""
        path = _run("trajectory.rmsd", tmp_path,
                    ["-sel", FEW_CA, "-n", "a", "-f", "name CA", "-e", "10"])
        with h5py.File(path, "r") as handle:
            attrs = dict(handle["rmsd/statistics/table"].attrs)
        assert attrs["end_inclusive"] == "True"
        assert attrs["frame_end"] == "9"


class TestDump:
    """``--disable-file-metadata`` hides the file metadata everywhere."""

    def test_file_metadata_is_not_printed(self, tmp_path: Path, capsys) -> None:
        """The tree used to print the file attributes exactly when told not to."""
        source = _run("trajectory.rmsd", tmp_path,
                      ["-sel", FEW_CA, "-n", "a", "-f", "name CA", "-e", "5"])
        capsys.readouterr()
        args = _parse("dump.pta", ["pta", "-i", str(source), "--disable-file-metadata"])
        module = _module("dump.pta")
        module.validate(args)
        module.run(args)
        assert "blueprint" not in capsys.readouterr().out
