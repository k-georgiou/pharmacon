"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Generic residue numbering (Ballesteros-Weinstein, GPCRdb) for residue labels.

A plot INI names one CSV, once, before its first section::

    generic_numbering = gpcr.csv

with the columns ``chain`` (optional), ``resname``, ``resid`` and ``generic``::

    chain,resname,resid,generic
    A,N,250,6.55
    A,E,172,ECL2

A residue takes its generic number only when its amino acid and its number, after
``renumber``, both match a row, and its chain or segment too when the row names one.
Requiring the amino acid is what catches a wrong ``renumber_int``: the numbers line up
with the table but the residues do not.

A helix number (``6.55``, ``6x55`` or ``6.55x55``) replaces the residue number and is
shown as written: Ballesteros-Weinstein and GPCRdb numbers differ wherever a helix has
a bulge, so one is never converted into the other.  Anything else (``ECL2``, ``ICL3``,
``H8``) names a region and is shown beside the residue number: ``E (ECL2) 172``.

Residues that are not in the table, or whose amino acid differs from the table's, keep
their usual label; each plot then reports them once.  These reports go to the log only
and never count towards ``--maxwarnings``: a residue without a generic number is worth
saying, never worth losing the figure over.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from pharmacon.constants.smarts import AA3_to_AA1
from pharmacon.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "GENERIC_NUMBERING_KEY",
    "GenericNumbering",
    "residue_label",
    "use_generic_numbering",
    "generic_numbering_of",
]

#: The top-level INI key that names the table.
GENERIC_NUMBERING_KEY: str = "generic_numbering"

_REQUIRED_COLUMNS: Tuple[str, ...] = ("resname", "resid", "generic")
_OPTIONAL_COLUMNS: Tuple[str, ...] = ("chain",)

#: 6.55 (Ballesteros-Weinstein), 6x55 (GPCRdb) and 6.55x55 (both, as GPCRdb shows them).
_HELIX_NUMBER = re.compile(r"\d+(\.\d+x\d+|\.\d+|x\d+)")

#: The attribute of a settings object that carries the table.
_ATTRIBUTE: str = "_generic_numbering"

#: At most this many residues are named in a report; the rest are counted.
_REPORT_LIMIT: int = 12

_ONE_LETTER: Set[str] = set(AA3_to_AA1.values())


class _Row(NamedTuple):
    """One residue of the table."""

    chain: str
    aa: str
    resid: int
    generic: str


def _amino_acid(name: Any) -> Optional[str]:
    """
    The one-letter code of an amino acid, from its one- or three-letter name.

    Protonation and disulphide variants (HSD, HIE, ASH, CYX, ...) give their standard
    amino acid.

    :param name: A residue name.
    :return: The one-letter code, or None when the name is not an amino acid.
    """
    text = str(name).strip().upper()
    if text in AA3_to_AA1:
        return AA3_to_AA1[text]
    if len(text) == 1 and text in _ONE_LETTER:
        return text
    return None


def _is_helix_number(generic: str) -> bool:
    """
    Reports whether a generic value is a helix number rather than a region name.

    :param generic: The value from the table.
    :return: True for 6.55, 6x55 or 6.55x55.
    """
    return bool(_HELIX_NUMBER.fullmatch(generic))


class GenericNumbering:
    """
    A generic-numbering table, and the residues each plot could not number.

    Built once per run with ``from_csv`` and shared by every plot; ``report`` is called
    after each plot to log what that plot could not number.
    """

    def __init__(self, rows: List[_Row], path: Path) -> None:
        """
        Indexes the rows by residue number.

        :param rows: The validated rows.
        :param path: The CSV they came from, for messages.
        """
        self.path: Path = path
        self._by_resid: Dict[int, List[_Row]] = {}
        for row in rows:
            self._by_resid.setdefault(row.resid, []).append(row)
        self._chains: Set[str] = {row.chain for row in rows if row.chain}
        self._any_chain: bool = any(not row.chain for row in rows)
        self._missing: Dict[str, None] = {}
        self._mismatched: Dict[str, str] = {}

    # ------------------------------------------------------------------ reading

    @classmethod
    def from_csv(cls, path: str | Path) -> "GenericNumbering":
        """
        Reads and checks a table.

        :param path: The CSV file.
        :return: The table.
        :raises ValueError: If the file is missing, empty or malformed; the message names
            the problem and the line.
        """
        csv_path = Path(path).expanduser()
        if not csv_path.is_file():
            raise ValueError(f"generic numbering table not found: {csv_path}")
        lines = csv_path.read_text(encoding="utf-8-sig").splitlines()
        # Comment lines are dropped but counted, so messages still give the file's own
        # line numbers.
        kept = [(number, line) for number, line in enumerate(lines, start=1)
                if line.strip() and not line.lstrip().startswith("#")]
        if not kept:
            raise ValueError(f"{csv_path.name}: the table is empty")

        reader = csv.reader(io.StringIO("\n".join(line for _, line in kept)))
        records = list(reader)
        header = [name.strip().lower() for name in records[0]]
        missing = [name for name in _REQUIRED_COLUMNS if name not in header]
        if missing:
            raise ValueError(f"{csv_path.name}: missing column(s) {', '.join(missing)}; "
                             "the header must be chain,resname,resid,generic "
                             "(chain is optional)")
        unknown = [name for name in header if name not in _REQUIRED_COLUMNS + _OPTIONAL_COLUMNS]
        if unknown:
            raise ValueError(f"{csv_path.name}: unknown column(s) {', '.join(unknown)}; "
                             "the columns are chain,resname,resid,generic")

        rows: List[_Row] = []
        seen: Dict[Tuple[str, int], int] = {}
        for (number, _), values in zip(kept[1:], records[1:]):
            where = f"{csv_path.name}, line {number}"
            if len(values) != len(header):
                raise ValueError(f"{where}: expected {len(header)} values, found {len(values)}")
            cell = {name: value.strip() for name, value in zip(header, values)}
            try:
                resid = int(cell["resid"])
            except ValueError:
                raise ValueError(f"{where}: resid '{cell['resid']}' is not a whole number") from None
            aa = _amino_acid(cell["resname"])
            if aa is None:
                raise ValueError(f"{where}: '{cell['resname']}' is not an amino acid")
            if not cell["generic"]:
                raise ValueError(f"{where}: the generic number is empty")
            chain = cell.get("chain", "")
            if (chain, resid) in seen:
                raise ValueError(f"{where}: residue {chain + ':' if chain else ''}{resid} "
                                 f"is listed twice (first on line {seen[(chain, resid)]})")
            seen[(chain, resid)] = number
            rows.append(_Row(chain, aa, resid, cell["generic"]))
        if not rows:
            raise ValueError(f"{csv_path.name}: the table has no rows")
        return cls(rows, csv_path)

    # ------------------------------------------------------------------ lookup

    def lookup(self, resname: Any, resid: Any, chainid: Any = None,
               segid: Any = None) -> Optional[str]:
        """
        The generic number of one residue, as written in the table.

        A residue that should be in the table but is not, or whose amino acid differs
        from the table's, is remembered for the next ``report``.

        :param resname: The residue name, one- or three-letter.
        :param resid: The residue number, after any renumbering.
        :param chainid: The chain shown in the plot, if known.
        :param segid: The segment shown in the plot, if known.
        :return: The generic number, or None when the residue keeps its usual label.
        """
        aa = _amino_acid(resname)
        if aa is None:
            return None
        number = int(resid)
        chain = "" if chainid is None else str(chainid).strip()
        segment = "" if segid is None else str(segid).strip()
        names = {name for name in (chain, segment) if name}
        rows = self._by_resid.get(number, [])
        if names:
            rows = [row for row in rows if not row.chain or row.chain in names]
        # Reports name the residue the way the plot does: by chain, else by segment.
        shown = f"{chain or segment}:" if names else ""

        if not rows:
            if self._covers(names):
                self._missing[f"{shown}{aa}{number}"] = None
            return None
        matches = {row.generic for row in rows if row.aa == aa}
        if len(matches) == 1:
            return matches.pop()
        if not matches:
            self._mismatched[f"{shown}{aa}{number}"] = f"{rows[0].aa}{number}"
        # Two different generic numbers fit (the chain is unknown and the chains
        # disagree): neither is safe to show.
        return None

    def residue_text(self, resname: Any, resid: Any, chainid: Any = None,
                     segid: Any = None) -> str:
        """
        The number part of a residue label: ``6.55``, ``(ECL2) 172`` or ``172``.

        :param resname: The residue name.
        :param resid: The residue number, after any renumbering.
        :param chainid: The chain shown in the plot, if known.
        :param segid: The segment shown in the plot, if known.
        :return: The text that stands where the residue number would.
        """
        return _number_text(self.lookup(resname, resid, chainid, segid), resid)

    def _covers(self, names: Set[str]) -> bool:
        """
        Whether residues of these chains are expected to be in the table.

        :param names: The residue's chain and segment.
        :return: True when a missing residue should be reported.
        """
        return self._any_chain or not names or bool(names & self._chains)

    # ------------------------------------------------------------------ reporting

    def report(self, plot: str) -> None:
        """
        Logs, once, the residues one plot could not number, and forgets them.

        :param plot: The plot's name, as the run lists it.
        """
        if self._missing:
            logger.warning(
                f"{plot}: {len(self._missing)} residue(s) are not in "
                f"{self.path.name} and keep their usual label: {_listing(list(self._missing))}"
            )
        if self._mismatched:
            pairs = [f"{shown} (table: {table})" for shown, table in self._mismatched.items()]
            logger.warning(
                f"{plot}: {len(self._mismatched)} residue(s) are a different amino acid "
                f"in {self.path.name} and keep their usual label: {_listing(pairs)}. "
                "Check renumber and renumber_int."
            )
        self._missing.clear()
        self._mismatched.clear()


def _number_text(generic: Optional[str], resid: Any) -> str:
    """
    What stands where the residue number would: the helix number, the region beside the
    residue number, or the residue number alone.

    :param generic: The generic number from the table, or None.
    :param resid: The residue number.
    :return: ``6.55``, ``(ECL2) 172`` or ``172``.
    """
    if generic is None:
        return str(resid)
    if _is_helix_number(generic):
        return generic
    return f"({generic}) {resid}"


def _listing(items: List[str]) -> str:
    """
    Names the first items and counts the rest.

    :param items: What to list.
    :return: The comma-separated list.
    """
    shown = ", ".join(items[:_REPORT_LIMIT])
    rest = len(items) - _REPORT_LIMIT
    return f"{shown} and {rest} more" if rest > 0 else shown


def use_generic_numbering(settings: Any, numbering: Optional[GenericNumbering]) -> None:
    """
    Gives a plot's settings the run's table, or none.

    :param settings: The plot's settings object.
    :param numbering: The table, or None.
    """
    setattr(settings, _ATTRIBUTE, numbering)


def generic_numbering_of(settings: Any) -> Optional[GenericNumbering]:
    """
    The table a plot's settings carry.

    :param settings: The plot's settings object.
    :return: The table, or None.
    """
    return getattr(settings, _ATTRIBUTE, None)


def residue_label(template: str, resname: Any, resid: Any, chainid: Any, segid: Any,
                  settings: Any) -> str:
    """
    Writes a residue label from a representation such as ``chainid:resnameresid``.

    Without a table, or for a residue the table does not number, this is exactly the
    label the plots always drew.  With a match the residue number is replaced:
    ``resnameresid`` becomes ``N 6.55`` or ``E (ECL2) 172``.

    :param template: The plot's representation.
    :param resname: The residue name, as the plot shows it.
    :param resid: The residue number, after any renumbering.
    :param chainid: The chain, as the plot shows it.
    :param segid: The segment, as the plot shows it.
    :param settings: The plot's settings, which may carry a table.
    :return: The label.
    """
    number = str(resid)
    numbering = generic_numbering_of(settings)
    generic = None if numbering is None else numbering.lookup(resname, resid, chainid, segid)
    if generic is not None:
        number = _number_text(generic, resid)
        template = template.replace("resnameresid", "resname resid")
    label = template
    label = label.replace("resname", str(resname))
    label = label.replace("resid", number)
    label = label.replace("chainid", str(chainid))
    label = label.replace("segid", str(segid))
    return label
