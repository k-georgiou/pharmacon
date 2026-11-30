"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

An angle is measured at its middle atom and a dihedral along its written chain, so the
order the atoms are written in is the measurement. MDAnalysis returns the atoms of a
selection sorted by index, and the written order was recovered only for selections
spelled with ``name`` tokens; ``index 20 or index 0 or index 40`` was measured at atom
20 instead of atom 0, with no warning.
"""

from __future__ import annotations

import MDAnalysis as mda
import numpy as np
import pytest

from pharmacon.analyzer.angles import (
    calculate_angle_3_atoms,
    calculate_dihedral_angle,
    calculate_frame_angles,
    create_mda_angle_selections,
)


def _universe(positions: list[list[float]]) -> mda.Universe:
    """
    Builds a one-residue universe with atoms at the given positions.

    :param positions: One xyz triple per atom.
    :return: The universe.
    """
    n = len(positions)
    u = mda.Universe.empty(n_atoms=n, n_residues=1, n_segments=1,
                           atom_resindex=[0] * n, residue_segindex=[0], trajectory=True)
    u.add_TopologyAttr("names", [f"C{i}" for i in range(n)])
    u.add_TopologyAttr("resnames", ["LIG"])
    u.add_TopologyAttr("resids", [1])
    u.add_TopologyAttr("segids", ["SYS"])
    u.atoms.positions = np.array(positions, dtype=np.float32)
    return u


@pytest.fixture
def skewed() -> mda.Universe:
    """Four atoms whose angles differ at every vertex and whose dihedrals differ by order."""
    return _universe([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0], [3.1, 1.6, 1.2]])


def _measure(u: mda.Universe, selection: str) -> float:
    """
    Measures one angle or dihedral the way `trajectory angles` does.

    :param u: The universe.
    :param selection: The selection string.
    :return: The value in degrees.
    """
    spec = create_mda_angle_selections(u, selection)
    return calculate_frame_angles([spec], ["x"], None)[0][2]


def test_angle_is_measured_at_the_written_middle_atom(skewed: mda.Universe) -> None:
    """``index 2 or index 0 or index 1`` is the angle at atom 0."""
    a = skewed.atoms
    expected = calculate_angle_3_atoms(a[2], a[0], a[1], box=None)
    assert _measure(skewed, "index 2 or index 0 or index 1") == pytest.approx(expected)
    assert expected != pytest.approx(calculate_angle_3_atoms(a[0], a[1], a[2], box=None))


def test_parenthesised_parts_keep_their_order(skewed: mda.Universe) -> None:
    """Parentheses around each part do not change the order."""
    a = skewed.atoms
    expected = calculate_angle_3_atoms(a[1], a[2], a[0], box=None)
    assert _measure(skewed, "(index 1) or (index 2) or (index 0)") == pytest.approx(expected)


def test_dihedral_follows_the_written_chain(skewed: mda.Universe) -> None:
    """A dihedral written 3-1-0-2 is measured along 3-1-0-2."""
    a = skewed.atoms
    expected = calculate_dihedral_angle(a[3], a[1], a[0], a[2], box=None)
    assert _measure(skewed, "index 3 or index 1 or index 0 or index 2") == pytest.approx(expected)


def test_ascending_order_is_unchanged(skewed: mda.Universe) -> None:
    """A selection already written in index order measures exactly what it did before."""
    a = skewed.atoms
    expected = calculate_angle_3_atoms(a[0], a[1], a[2], box=None)
    assert _measure(skewed, "index 0 or index 1 or index 2") == pytest.approx(expected)


def test_a_selection_without_one_atom_per_part_keeps_index_order(skewed: mda.Universe) -> None:
    """``index 0:2`` names no order, so the atoms stay in index order, as before."""
    a = skewed.atoms
    expected = calculate_angle_3_atoms(a[0], a[1], a[2], box=None)
    assert _measure(skewed, "index 0:2") == pytest.approx(expected)
