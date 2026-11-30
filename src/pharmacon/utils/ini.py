"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Read Pharmacon INI files into nested :class:`~types.SimpleNamespace` objects.

Pharmacon uses :mod:`configobj` as the INI backend because it natively supports
arbitrarily nested sections via bracket depth::

    [section]
    key = value

    [[subsection]]
    key = value

    [[[subsubsection]]]
    key = value

This module converts the resulting :class:`configobj.ConfigObj` tree into a
:class:`types.SimpleNamespace` tree so that callers can reach nested values with
attribute access (``cfg.section.subsection.key``) instead of dict indexing.

Scalars are best-effort coerced into their natural Python types
(``int``, ``float``, ``bool``, ``None``). Comma-separated values and configobj
list syntax are preserved as Python lists with per-element coercion.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any




__all__ = [
    "read_ini",
    "namespace_to_dict",
]


_TRUE_LITERALS: frozenset[str] = frozenset({"true", "yes", "on"})
_FALSE_LITERALS: frozenset[str] = frozenset({"false", "no", "off"})
_NONE_LITERALS: frozenset[str] = frozenset({"none", "null", "~"})


def _coerce_scalar(value: Any) -> Any:
    """
    Coerces a scalar value into its appropriate type, such as None, boolean, integer,
    or float, based on its content. If the value cannot be interpreted as any of
    those specific types, it is returned as a stripped string.

    Numeric coercion is attempted BEFORE bool-literal matching so that ``"0"``
    and ``"1"`` remain ints (not False / True). Settings classes that consume
    booleans accept native int 0/1 via ``_safe_bool``.

    :param value: The value to coerce. Can be of any type.
    :return: The coerced value, interpreted into the appropriate type (NoneType,
        bool, int, float, or str).
    """
    if not isinstance(value, str):
        return value

    text = value.strip()
    if text == "":
        return ""

    lowered = text.lower()
    if lowered in _NONE_LITERALS:
        return None

    # Try numeric coercion first so "0" / "1" stay as int instead of becoming
    # False / True (which would break any settings field expecting a number).
    try:
        return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        pass

    # Word-literal booleans only. "0"/"1" intentionally excluded above.
    if lowered in _TRUE_LITERALS:
        return True
    if lowered in _FALSE_LITERALS:
        return False

    return text


def _coerce_value(value: Any) -> Any:
    """
    Processes the input value by ensuring it conforms to a certain standard.
    If the input is a list, each element of the list is individually processed.
    Otherwise, the input is treated as a scalar and processed accordingly.

    :param value: The input to process, can be a scalar or a list of scalars.
    :type value: Any
    :return: The processed value, either a single scalar or a list of processed scalars.
    :rtype: Any
    """
    if isinstance(value, list):
        return [_coerce_scalar(item) for item in value]
    return _coerce_scalar(value)


_COLOUR_KEY = re.compile(r"(^|_)colou?rs?($|_)")
_HEX = r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{4}|[0-9a-fA-F]{3})"
_UNQUOTED_HEX_COMMENT = re.compile(rf"^\s*({_HEX}(?:\s*,\s*{_HEX})*)\s*(?:#.*)?$")


def _unquoted_hex_colours(key: str, value: Any, comment: str | None) -> str | list[str] | None:
    """
    Recovers a hex colour written without quotes on a colour key.

    A ``#`` starts a comment, so ``bg_color = #000000`` reaches us as an empty value
    with ``#000000`` as its comment, and the colour the user chose would be dropped
    without a word. When a colour key is empty and its comment is nothing but hex
    colours (optionally followed by a real comment), those colours are the value.

    :param key: The INI key.
    :type key: str
    :param value: The value configobj parsed for the key.
    :type value: Any
    :param comment: The inline comment configobj kept for the key, if any.
    :type comment: str | None
    :return: The recovered colour or list of colours, or ``None`` to keep the value.
    :rtype: str | list[str] | None
    """
    if not comment or not _COLOUR_KEY.search(key) or key.startswith("colors_by"):
        return None
    empty = value == "" or (isinstance(value, list) and not any(str(v).strip() for v in value))
    if not empty:
        return None
    match = _UNQUOTED_HEX_COMMENT.match(comment)
    if match is None:
        return None
    colours = [part.strip() for part in match.group(1).split(",")]
    return colours[0] if len(colours) == 1 else colours


def _section_to_namespace(section: Any) -> SimpleNamespace:
    """
    Recursively converts a structured section object into a SimpleNamespace.
    Each scalar value and nested section becomes an attribute of the returned
    SimpleNamespace instance.

    :param section: The input section object, containing scalars and nested
                    sections to be converted
    :type section: Any
    :return: A SimpleNamespace representation of the input section, including
             all scalar values and nested sections.
    :rtype: SimpleNamespace
    """
    ns = SimpleNamespace()
    for key in section.scalars:
        value = section[key]
        recovered = _unquoted_hex_colours(key, value, section.inline_comments.get(key))
        setattr(ns, key, _coerce_value(value if recovered is None else recovered))
    for key in section.sections:
        setattr(ns, key, _section_to_namespace(section[key]))
    return ns


def read_ini(path: str | Path,
             *,
             encoding: str = "utf-8") -> SimpleNamespace:
    """
    Reads an INI file and converts its contents to a SimpleNamespace object.

    The function uses the `configobj` library to parse and read the INI file. It
    validates the file's existence and ensures proper parsing, raising exceptions
    in case of errors. The parsed INI file's sections and values are ultimately
    converted into a SimpleNamespace structure for easier access.

    :param path: The path to the INI file to be read. This can be a string
                 or a pathlib.Path object.
    :param encoding: The encoding used to read the INI file. Defaults to "utf-8".
    :return: A SimpleNamespace representation of the INI file's content.
    :raises ImportError: If the `configobj` library is not installed.
    :raises FileNotFoundError: If the specified INI file does not exist.
    :raises ValueError: If there are errors while parsing the INI file.
    """
    try:
        from configobj import ConfigObj, ConfigObjError
    except ImportError as exc:
        raise ImportError(
            "Reading Pharmacon INI files requires 'configobj'. "
            "Install with: pip install configobj"
        ) from exc

    ini_path = Path(path).expanduser().resolve()
    if not ini_path.is_file():
        raise FileNotFoundError(f"INI file not found: {ini_path}")

    try:
        config = ConfigObj(
            str(ini_path),
            encoding=encoding,
            file_error=True,
            raise_errors=True,
            list_values=True,
            interpolation=False,
        )
    except ConfigObjError as exc:
        raise ValueError(f"Failed to parse INI file '{ini_path}': {exc}") from exc

    return _section_to_namespace(config)


def namespace_to_dict(ns: SimpleNamespace) -> dict[str, Any]:
    """
    Converts a SimpleNamespace object into a dictionary recursively.

    This function allows representing the internal structure of a
    SimpleNamespace object using a nested dictionary format.
    If the namespace contains nested SimpleNamespace objects,
    they are recursively converted into dictionaries.

    :param ns: SimpleNamespace instance to be converted.
    :type ns: SimpleNamespace
    :return: A dictionary representation of the SimpleNamespace.
    :rtype: dict[str, Any]
    """
    out: dict[str, Any] = {}
    for key, value in vars(ns).items():
        if isinstance(value, SimpleNamespace):
            out[key] = namespace_to_dict(value)
        else:
            out[key] = value
    return out
