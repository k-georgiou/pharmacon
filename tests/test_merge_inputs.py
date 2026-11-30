"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Tests for repeated list flags and for the input guards of `merge results`.

A list flag such as `-i` or `-sel` used to keep only its last occurrence, so
`-i a.pta -i b.pta` merged b.pta alone and `-sel A -sel B -n a -n b` analysed
B alone, with no error. `merge results` also accepted a single input, the same
file reached under two names, and two files holding identical data, each of
which produced a merged file that reported fewer or duplicated replicas
without saying so.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest

# Make tests/helpers importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers.mock_pta import build_universal_pta  # noqa: E402

from pharmacon.command_line.exceptions import ValidationError  # noqa: E402
from pharmacon.command_line.merge import results as merge_results  # noqa: E402


# --------------------------------------------------------------------------- helpers

def _build_command_parser(module_name: str) -> argparse.ArgumentParser:
    """
    Builds a root parser carrying one Pharmacon subcommand.

    :param module_name: Module under ``pharmacon.command_line``, e.g. ``"trajectory.rmsd"``.
    :type module_name: str
    :return: A parser whose only subcommand is the one the module defines.
    :rtype: argparse.ArgumentParser
    """
    module = importlib.import_module(f"pharmacon.command_line.{module_name}")
    root = argparse.ArgumentParser()
    subparsers = root.add_subparsers(dest="command")
    module.build_parser(subparsers)
    return root


def _merge_namespace(inputs: list[Path], tmp_path: Path, *,
                     repeat_flag: bool = False) -> argparse.Namespace:
    """
    Parses a `merge results` command line through the real parser.

    :param inputs: Input files, in the order they are given.
    :type inputs: list[Path]
    :param tmp_path: Directory for the output and log files.
    :type tmp_path: Path
    :param repeat_flag: Give each input its own ``-i`` instead of one ``-i`` for all.
    :type repeat_flag: bool
    :return: The parsed namespace, not yet validated.
    :rtype: argparse.Namespace
    """
    argv: list[str] = ["results"]
    if repeat_flag:
        for path in inputs:
            argv += ["-i", str(path)]
    else:
        argv += ["-i", *(str(path) for path in inputs)]
    argv += ["-o", str(tmp_path / "merged.pta"), "-l", str(tmp_path / "merge.log")]
    return _build_command_parser("merge.results").parse_args(argv)


def _replica(path: Path, values: list[float]) -> Path:
    """
    Writes a mock single-run RMSD artifact.

    :param path: Where to write it.
    :type path: Path
    :param values: The RMSD value of each frame.
    :type values: list[float]
    :return: The path written.
    :rtype: Path
    """
    return build_universal_pta(path, group="rmsd", series={"system": values})


def _filesystem_is_case_insensitive(directory: Path) -> bool:
    """
    Reports whether files in a directory are looked up without regard to case.

    :param directory: Directory to probe; a temporary file is created and removed.
    :type directory: Path
    :return: True when a lower-case name finds a file created with an upper-case one.
    :rtype: bool
    """
    probe = directory / "CaseProbe.tmp"
    probe.write_text("")
    try:
        return (directory / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


# --------------------------------------------------------------- repeated list flags

REPEATED_FLAG_CASES: list[tuple[str, list[str], dict[str, list[str]]]] = [
    ("merge.results",
     ["results", "-i", "a.pta", "-i", "b.pta", "c.pta"],
     {"input": ["a.pta", "b.pta", "c.pta"]}),
    ("trajectory.rmsd",
     ["rmsd", "-p", "t.tpr", "-x", "t.xtc", "-f", "all",
      "-sel", "A", "-sel", "B", "-n", "a", "-n", "b"],
     {"selections": ["A", "B"], "names": ["a", "b"]}),
    ("trajectory.rmsf",
     ["rmsf", "-p", "t.tpr", "-x", "t.xtc", "-f", "all",
      "-sel", "A", "-sel", "B", "-n", "a", "-n", "b"],
     {"selections": ["A", "B"], "names": ["a", "b"]}),
    ("trajectory.angles",
     ["angles", "-p", "t.tpr", "-x", "t.xtc",
      "-sel", "A", "-sel", "B", "-n", "a", "-n", "b"],
     {"selections": ["A", "B"], "names": ["a", "b"]}),
    ("trajectory.pca",
     ["pca", "-p", "t.tpr", "-x", "t.xtc",
      "-sel", "A", "-sel", "B", "-n", "a", "-n", "b"],
     {"selection": ["A", "B"], "names": ["a", "b"]}),
    ("trajectory.distances",
     ["distances", "-p", "t.tpr", "-x", "t.xtc",
      "-sel1", "A", "-sel1", "B", "-sel2", "C", "-sel2", "D",
      "-m", "com", "-m", "min", "-n", "a", "-n", "b"],
     {"selection1": ["A", "B"], "selection2": ["C", "D"],
      "method": ["com", "min"], "names": ["a", "b"]}),
]


class TestRepeatedListFlags:
    """A list flag given more than once collects every value, in order."""

    @pytest.mark.parametrize("module_name, argv, expected", REPEATED_FLAG_CASES,
                             ids=[case[0] for case in REPEATED_FLAG_CASES])
    def test_repeated_flag_accumulates(self, module_name: str, argv: list[str],
                                       expected: dict[str, list[str]]) -> None:
        """
        Every occurrence of a repeated flag is kept, in the order given.

        :param module_name: Command module under test.
        :type module_name: str
        :param argv: Command line with the list flags repeated.
        :type argv: list[str]
        :param expected: Expected parsed value for each list flag.
        :type expected: dict[str, list[str]]
        :return: None
        :rtype: None
        """
        namespace = _build_command_parser(module_name).parse_args(argv)
        for dest, values in expected.items():
            assert getattr(namespace, dest) == values

    def test_single_occurrence_is_unchanged(self) -> None:
        """
        One flag followed by several values still parses as it always did.

        :return: None
        :rtype: None
        """
        namespace = _build_command_parser("trajectory.rmsd").parse_args(
            ["rmsd", "-p", "t.tpr", "-x", "t.xtc", "-f", "all",
             "-sel", "A", "B", "-n", "a", "b"])
        assert namespace.selections == ["A", "B"]
        assert namespace.names == ["a", "b"]


# ------------------------------------------------------------ merge results: guards

class TestMergeAcceptsDistinctReplicas:
    """Genuinely different replicas still merge, however the inputs are given."""

    def test_two_replicas_pass(self, tmp_path: Path) -> None:
        """
        Two files with different data pass validation.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        b = _replica(tmp_path / "b.pta", [1.5, 2.5, 3.5])
        namespace = _merge_namespace([a, b], tmp_path)
        merge_results.validate(namespace)
        assert [path.name for path in namespace.input] == ["a.pta", "b.pta"]

    def test_repeated_input_flag_keeps_every_file(self, tmp_path: Path) -> None:
        """
        ``-i a -i b -i c`` reaches validation as all three files.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        b = _replica(tmp_path / "b.pta", [1.5, 2.5, 3.5])
        c = _replica(tmp_path / "c.pta", [0.5, 1.5, 2.5])
        namespace = _merge_namespace([a, b, c], tmp_path, repeat_flag=True)
        merge_results.validate(namespace)
        assert [path.name for path in namespace.input] == ["a.pta", "b.pta", "c.pta"]


class TestMergeRefusesTooFewInputs:
    """A merge needs something to merge with."""

    def test_single_input_is_refused(self, tmp_path: Path) -> None:
        """
        One input file raises instead of writing an n=1 "merged" file.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        with pytest.raises(ValidationError, match="at least 2 input files"):
            merge_results.validate(_merge_namespace([a], tmp_path))


class TestMergeRefusesTheSameFileTwice:
    """One file is refused however it is named the second time."""

    def test_same_path_twice(self, tmp_path: Path) -> None:
        """
        The identical path given twice is refused.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        with pytest.raises(ValidationError, match="Duplicate input file"):
            merge_results.validate(_merge_namespace([a, a], tmp_path))

    def test_equivalent_path_spelling(self, tmp_path: Path) -> None:
        """
        A path written another way that resolves to the same file is refused.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        with pytest.raises(ValidationError, match="Duplicate input file"):
            merge_results.validate(
                _merge_namespace([a, tmp_path / "." / "a.pta"], tmp_path))

    def test_hard_link(self, tmp_path: Path) -> None:
        """
        A hard link, which ``Path.resolve`` does not unify, is refused.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        link = tmp_path / "a_link.pta"
        try:
            os.link(a, link)
        except OSError:
            pytest.skip("hard links are not supported on this filesystem")
        with pytest.raises(ValidationError, match="is the same file as"):
            merge_results.validate(_merge_namespace([a, link], tmp_path))

    def test_case_variant_on_case_insensitive_filesystem(self, tmp_path: Path) -> None:
        """
        On a case-insensitive filesystem, a name differing only in case is refused.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        if not _filesystem_is_case_insensitive(tmp_path):
            pytest.skip("filesystem is case-sensitive")
        a = _replica(tmp_path / "rep_a.pta", [1.0, 2.0, 3.0])
        with pytest.raises(ValidationError, match="is the same file as"):
            merge_results.validate(
                _merge_namespace([a, tmp_path / "REP_A.pta"], tmp_path))


class TestMergeRefusesIdenticalData:
    """Two different files holding the same results are one replica, not two."""

    def test_byte_copy_is_refused(self, tmp_path: Path) -> None:
        """
        A copied file is refused rather than counted as a second replica.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        copy = tmp_path / "a_copy.pta"
        shutil.copy(a, copy)
        with pytest.raises(ValidationError, match="contain identical data"):
            merge_results.validate(_merge_namespace([a, copy], tmp_path))

    def test_same_results_written_separately_are_refused(self, tmp_path: Path) -> None:
        """
        Identical results in two separately written files are refused.

        Their attributes differ - each mock records its own name in its blueprint -
        so only the data can show they are the same run.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        b = _replica(tmp_path / "b.pta", [1.0, 2.0, 3.0])
        with pytest.raises(ValidationError, match="contain identical data"):
            merge_results.validate(_merge_namespace([a, b], tmp_path))

    def test_one_differing_value_is_enough(self, tmp_path: Path) -> None:
        """
        Files differing in a single frame are treated as distinct replicas.

        :param tmp_path: Pytest temporary directory.
        :type tmp_path: Path
        :return: None
        :rtype: None
        """
        a = _replica(tmp_path / "a.pta", [1.0, 2.0, 3.0])
        b = _replica(tmp_path / "b.pta", [1.0, 2.0, 3.0001])
        merge_results.validate(_merge_namespace([a, b], tmp_path))
