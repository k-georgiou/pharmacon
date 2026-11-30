"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

A key left empty in a plot INI (``grid_linewidth =``) must behave exactly like a key
that was never written: the plot keeps its default, silently. The README promises
this, and the shipped INIs rely on it.

Before 1.0.7 an empty value reached the settings object as ``''``. Depending on the
field it then crashed matplotlib (``could not convert string to float: ''``), raised a
coercion warning that made ``--maxwarnings 0`` skip the plot, switched a feature off
(``'' `` is falsy), or fell back to a value that is not the documented default
(300 K instead of 310 K, a 0.0 threshold instead of 0.02, a single line colour).

These tests build every registered plot class from a one-key override, the way
``plot pta`` does, and require the result to equal the class default with no warning.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Iterator

import pytest

from pharmacon.constants.plots import PlotSettingsBase


def _settings_classes() -> list[type[PlotSettingsBase]]:
    """
    Lists every registered plot settings class once, in a stable order.

    :return: The distinct classes behind the alias registry, sorted by name.
    """
    unique: dict[str, type[PlotSettingsBase]] = {}
    for cls in PlotSettingsBase.get_registry().values():
        unique[cls.__name__] = cls
    return [unique[name] for name in sorted(unique)]


def _class_field_pairs() -> Iterator[tuple[type[PlotSettingsBase], str]]:
    """
    Yields every (settings class, field name) pair of the registered plots.

    :return: An iterator over the pairs.
    """
    for cls in _settings_classes():
        for item in fields(cls):
            yield cls, item.name


PAIRS: list[tuple[type[PlotSettingsBase], str]] = list(_class_field_pairs())
PAIR_IDS: list[str] = [f"{cls.__name__}.{name}" for cls, name in PAIRS]


def _default_value(cls: type[PlotSettingsBase], name: str) -> Any:
    """
    Returns the value a field holds when the INI does not mention it at all.

    :param cls: The settings class.
    :param name: The field name.
    :return: The validated default value of that field.
    """
    return getattr(cls.from_dict({}), name)


@pytest.mark.parametrize(("cls", "name"), PAIRS, ids=PAIR_IDS)
def test_empty_value_is_the_default(cls: type[PlotSettingsBase], name: str) -> None:
    """``key =`` reads as ``''`` and must leave the default in place, silently."""
    instance = cls.from_dict({name: ""})
    assert getattr(instance, name) == _default_value(cls, name)
    assert instance._current_warnings == 0


@pytest.mark.parametrize(("cls", "name"), PAIRS, ids=PAIR_IDS)
def test_empty_list_is_the_default(cls: type[PlotSettingsBase], name: str) -> None:
    """``key = ,`` reads as ``[]`` and must also leave the default in place."""
    instance = cls.from_dict({name: []})
    assert getattr(instance, name) == _default_value(cls, name)
    assert instance._current_warnings == 0


def _text_fields() -> Iterator[tuple[type[PlotSettingsBase], str]]:
    """
    Yields the free-text fields (titles and labels) of every plot.

    :return: An iterator over (class, field name) pairs.
    """
    for cls, name in PAIRS:
        if name in {"fig_title", "x_label", "y_label"}:
            yield cls, name


TEXT_PAIRS: list[tuple[type[PlotSettingsBase], str]] = list(_text_fields())


@pytest.mark.parametrize(("cls", "name"), TEXT_PAIRS,
                         ids=[f"{cls.__name__}.{name}" for cls, name in TEXT_PAIRS])
def test_comma_in_text_is_kept_as_text(cls: type[PlotSettingsBase], name: str) -> None:
    """
    The INI reader splits ``RMSD, backbone`` into a list. A title or label is text, so
    it must come back as the text the user wrote, not as ``['RMSD', 'backbone']``.
    """
    instance = cls.from_dict({name: ["RMSD", "backbone"]})
    assert getattr(instance, name) == "RMSD, backbone"
    assert instance._current_warnings == 0


def _non_text_pairs() -> Iterator[tuple[type[PlotSettingsBase], str]]:
    """
    Yields every field that is not free text: numbers, flags, colours, lists.

    :return: An iterator over (class, field name) pairs.
    """
    for cls, name in PAIRS:
        # renumber_int is read only when renumber = True; that case is tested below.
        if name not in cls._text_field_names() and name != "renumber_int":
            yield cls, name


NON_TEXT_PAIRS: list[tuple[type[PlotSettingsBase], str]] = list(_non_text_pairs())


@pytest.mark.parametrize(("cls", "name"), NON_TEXT_PAIRS,
                         ids=[f"{cls.__name__}.{name}" for cls, name in NON_TEXT_PAIRS])
def test_invalid_value_falls_back_to_this_plots_default(cls: type[PlotSettingsBase],
                                                       name: str) -> None:
    """
    A value that cannot be used must be replaced by the default this plot documents,
    with a warning. Several validators fell back to a hard-coded value that is not the
    field's default (300 K for a 310 K field, a 0.0 threshold for a 0.02 one), and some
    fields were never validated at all, so the garbage reached matplotlib.
    """
    instance = cls.from_dict({name: "%%not-a-value%%"})
    assert getattr(instance, name) == _default_value(cls, name)
    assert instance._current_warnings >= 1


FREE_TEXT_FIELDS: frozenset[str] = frozenset({
    "fig_title", "x_label", "y_label", "fig_basename", "xtick_format",
    "alter_chains_str", "alter_segments_str", "colors_by_label", "shading",
})


def _choice_pairs() -> Iterator[tuple[type[PlotSettingsBase], str]]:
    """
    Yields the string fields that take one of a fixed set of values (colours, font
    weights, formats, orientations, representations) rather than free text.

    :return: An iterator over (class, field name) pairs.
    """
    for cls, name in PAIRS:
        if name in cls._text_field_names() and name not in FREE_TEXT_FIELDS:
            yield cls, name


CHOICE_PAIRS: list[tuple[type[PlotSettingsBase], str]] = list(_choice_pairs())


@pytest.mark.parametrize(("cls", "name"), CHOICE_PAIRS,
                         ids=[f"{cls.__name__}.{name}" for cls, name in CHOICE_PAIRS])
def test_invalid_choice_falls_back_to_this_plots_default(cls: type[PlotSettingsBase],
                                                        name: str) -> None:
    """
    A colour, font weight, orientation or representation that does not exist must be
    replaced by this plot's default, with a warning, instead of reaching matplotlib
    (where it fails the figure) or being dropped without a word.
    """
    instance = cls.from_dict({name: "%%not-a-value%%"})
    assert getattr(instance, name) == _default_value(cls, name)
    assert instance._current_warnings >= 1


RENUMBER_CLASSES: list[type[PlotSettingsBase]] = [
    cls for cls in _settings_classes() if "renumber_int" in {f.name for f in fields(cls)}
]


@pytest.mark.parametrize("cls", RENUMBER_CLASSES, ids=[c.__name__ for c in RENUMBER_CLASSES])
def test_invalid_renumber_int_falls_back_to_zero_when_renumbering(
        cls: type[PlotSettingsBase]) -> None:
    """With renumbering on, an unusable start/offset falls back to 0, with a warning."""
    instance = cls.from_dict({"renumber": True, "renumber_int": "%%not-a-value%%"})
    assert instance.renumber_int == 0
    assert instance._current_warnings >= 1
