"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Shared foundation for the ``pharmacon.constants.plots`` package:

- global validation constants (font lists, line styles, legend locations),
- the ``PlotSettingsBase`` dataclass-mixin that every plot settings class
  inherits from (alias registry, ``from_dict``, ``_safe_*`` coercion
  helpers, the ``_warn`` bookkeeper).

Concrete plot classes live in sibling modules (``pli``, ``ppi``,
``universal``, ``pca``) and are all re-exported from the package
``__init__``.
"""
import re
import warnings
from argparse import Namespace
from matplotlib import font_manager
from dataclasses import fields, field
from dataclasses import dataclass, asdict
from matplotlib.colors import is_color_like
from typing import ClassVar, Dict, Type, Tuple, Any, Final, Set, List

from pharmacon.logger import get_logger


__all__ = [
    "VALID_EXTENSIONS",
    "VALID_FONT_WEIGHTS",
    "AVAILABLE_FONTS",
    "VALID_LINE_STYLES",
    "VALID_LEGEND_LOCS",
    "VALID_INTERPOLATIONS",
    "PlotSettingsBase",
    "logger",
    # re-exported helpers the subclasses rely on
    "Namespace",
    "dataclass",
    "field",
    "fields",
    "asdict",
    "ClassVar",
    "Tuple",
    "List",
    "Final",
    "Set",
]


warnings.filterwarnings("ignore")


logger = get_logger(__name__)


VALID_EXTENSIONS: Final[Set] = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".tif", ".tiff"}

VALID_FONT_WEIGHTS: Final[Set] = {"ultralight", "light", "normal", "regular", "book",
                                  "medium", "roman", "semibold", "demibold", "demi",
                                  "bold", "heavy", "extra bold", "black"}
AVAILABLE_FONTS: Final[Set] = {f.name.lower() for f in font_manager.fontManager.ttflist}

VALID_LINE_STYLES: Final[Set] = {"-", "--", "-.", ":", "solid", "dashed", "dashdot", "dotted"}

VALID_LEGEND_LOCS: Final[Set] = {"best", "upper right", "upper left", "lower left", "lower right",
                                 "right", "center left", "center right", "lower center", "upper center",
                                 "center"}

# Valid ``interpolation`` values accepted by ``matplotlib`` ``imshow``.
VALID_INTERPOLATIONS: Final[Set] = {"none", "antialiased", "nearest", "bilinear", "bicubic",
                                    "spline16", "spline36", "hanning", "hamming", "hermite",
                                    "kaiser", "quadric", "catrom", "gaussian", "bessel",
                                    "mitchell", "sinc", "lanczos", "blackman"}


class PlotSettingsBase:
    """
    Base class for managing plot settings with validation and safe coercion.

    This class serves as a foundation for subclasses that handle plot settings.
    It includes a validation mechanism, safe data type coercion methods, and a
    registry system for managing class aliases. Subclasses should implement the
    `_validate_fields` method to define specific validation logic.

    :ivar alias: Tuple of aliases for this class. Used for registry purposes.
    :type alias: Tuple[str, ...]
    """

    _registry: ClassVar[Dict[str, Type["PlotSettingsBase"]]] = {}
    alias: ClassVar[Tuple[str, ...]] = ()

    # CLASS REGISTRATION
    def __init_subclass__(cls, **kwargs):
        """
        Initialize subclass with optional alias registration.

        This method ensures that subclasses can register themselves with
        aliases in the class registry. It raises an exception if duplicate
        aliases are detected during registration.
        """
        super().__init_subclass__(**kwargs)

        for name in getattr(cls, "alias", ()):
            key = name.upper()
            if key in cls._registry:
                raise ValueError(f"Duplicate alias detected: {key}")
            cls._registry[key] = cls

    def _warn(self, message: str):
        """
        Logs a warning message and increments the internal warnings counter.

        :param message: The warning message to log.
        :type message: str
        """
        logger.warning(message)
        self._current_warnings += 1

    # CONSTRUCTION
    @classmethod
    def from_dict(cls, overrides: dict):
        """
        Creates an instance of the class using a dictionary of overrides. The dictionary
        should contain keys corresponding to the field names in the class, and its values
        will be used to set the class fields if they match valid fields. After assigning
        fields, the instance validates itself by invoking the class's ``validate`` method.

        :param overrides: A dictionary containing keys and values where the keys match
            valid class fields. These fields will be overridden with the provided values.
        :type overrides: dict
        :return: A new instance of the class with the overridden values applied.
        :rtype: cls
        """
        instance = cls()

        valid_fields = {f.name for f in fields(cls)}
        text_fields = cls._text_field_names()

        for key, value in overrides.items():
            if key in valid_fields:
                # An empty value ("key =", or "key = ," which reads as an empty list) is
                # the documented way of saying "use the default". It is skipped here so
                # the field keeps its default, exactly as if the key were not written.
                if cls._is_blank_override(value):
                    continue
                # The INI reader splits on commas, so "RMSD, backbone" arrives as a list.
                # A text field wants the text the user wrote, not "['RMSD', 'backbone']".
                if key in text_fields and isinstance(value, (list, tuple)):
                    value = ", ".join(str(item) for item in value)
                setattr(instance, key, value)

        # A key this plot does not have used to vanish here without a word, so a typo
        # ("grid_colour"), a control borrowed from a section that does support it
        # ("enable_legend"), or a setting this plot simply never had all looked like they
        # had been applied. They are reported instead.
        #
        # Deliberately NOT routed through self._warn: that counter is compared against
        # --maxwarnings, which defaults to 0, so counting these would make a single stray
        # key discard the whole settings object and lose the figure. An unrecognised key
        # is worth saying out loud, never worth failing over.
        unknown = [key for key in overrides if key not in valid_fields]
        if unknown:
            logger.warning(
                f"{cls.__name__}: ignoring unrecognised setting(s) "
                f"{', '.join(sorted(unknown))} - not a field of this plot"
            )

        instance.validate()
        instance._unknown_keys = sorted(unknown)
        return instance

    @staticmethod
    def _is_blank_override(value: Any) -> bool:
        """
        Reports whether an INI override carries no value at all.

        ``key =`` reaches us as an empty (or whitespace-only) string and ``key = ,`` as a
        list with nothing in it. Both mean "use the default". ``None`` is not blank: it is
        the INI word ``none``, which some fields accept as a real value (an automatic
        colour-scale limit, for example).

        :param value: The raw override value.
        :type value: Any
        :return: ``True`` when the value is empty, otherwise ``False``.
        :rtype: bool
        """
        if isinstance(value, str):
            return value.strip() == ""
        if isinstance(value, (list, tuple)):
            return all(isinstance(item, str) and item.strip() == "" for item in value)
        return False

    def _field_default(self, name: str) -> Any:
        """
        Returns the default this plot declares for one of its fields.

        Validators fall back to this rather than to a hard-coded literal, so a rejected
        value lands on the documented default of this plot and not on another plot's.

        :param name: The field name.
        :type name: str
        :return: The declared default (a fresh copy for list-valued fields).
        :rtype: Any
        :raises KeyError: If the plot has no field of that name.
        """
        from dataclasses import MISSING

        for item in fields(self):
            if item.name == name:
                if item.default is not MISSING:
                    return item.default
                if item.default_factory is not MISSING:
                    return item.default_factory()
                return None
        raise KeyError(name)

    @classmethod
    def _text_field_names(cls) -> Set[str]:
        """
        Names the fields of this plot that hold free text (titles, labels, formats).

        :return: The names of the fields annotated as ``str`` or ``str | None``.
        :rtype: Set[str]
        """
        from typing import get_args

        names: Set[str] = set()
        for item in fields(cls):
            if item.type is str or set(get_args(item.type)) == {str, type(None)}:
                names.add(item.name)
        return names

    # VALIDATION ENTRYPOINT
    def validate(self) -> None:
        """
        Validates fields in the object and resets the warning count.

        This method performs validation on the fields associated with the object,
        ensuring that they meet predefined criteria. Before running the validation,
        it resets the count of current warnings.

        :return: None
        """
        self._current_warnings = 0
        self._validate_fields()

    def _validate_fields(self) -> None:
        """
        Subclasses override this.
        Must:
            - normalize values
            - assign defaults
            - call self._warn(...) instead of raising
        """
        pass

    # SAFE COERCION HELPERS
    @staticmethod
    def _is_unset(value: Any) -> bool:
        """
        Reports whether an override value is "unset" — i.e. ``None`` or an
        empty/whitespace-only string.

        An unset value means "use the default" and is treated identically to
        omitting the key from the config. It must NOT raise a coercion warning:
        the INI idiom ``vmax =`` (documented as "leave empty for auto") is the
        absence of input, not invalid input. A genuine value such as ``abc``
        is not unset and still warns.

        :param value: The override value to test.
        :type value: Any
        :return: ``True`` if the value is unset, otherwise ``False``.
        :rtype: bool
        """
        return value is None or (isinstance(value, str) and value.strip() == "")

    def _safe_int(self, value: Any, default: int,
                  min_val=None, max_val=None) -> int:
        """
        Converts a value to an integer safely while handling edge cases and ensuring it
        falls within the specified range limits if provided.

        This method attempts to convert a value to an integer, and if unsuccessful,
        it will return a default value. Additionally, the method validates whether the
        converted value falls within the bounds specified by `min_val` and `max_val`.
        If the value is out of bounds, the default value is returned.

        :param value: The value to be converted to an integer. Can be of any type.
        :param default: The fallback integer to use if conversion fails or the value
            does not satisfy bounds.
        :param min_val: Optional. Minimum bound for the converted integer. If None,
            no lower bound is enforced.
        :param max_val: Optional. Maximum bound for the converted integer. If None,
            no upper bound is enforced.
        :return: The resulting integer value if conversion succeeds and bounds are
            satisfied, or the `default` value otherwise.
        :rtype: int
        """
        if self._is_unset(value):
            return default

        try:
            value = int(value)
        except Exception:
            self._warn(f"Invalid int '{value}', using default {default}")
            return default

        if min_val is not None and value < min_val:
            self._warn(f"Int '{value}' < {min_val}, using default {default}")
            return default

        if max_val is not None and value > max_val:
            self._warn(f"Int '{value}' > {max_val}, using default {default}")
            return default

        return value

    def _safe_float(self, value: Any, default: float,
                    min_val=None, max_val=None) -> float:
        """
        Converts the input value to a float while ensuring it falls within the
        specified range. If the conversion fails or the value falls outside the
        range, a default value is returned instead. Logs warnings for invalid
        values or range violations.

        :param value: The value to be converted to a float.
        :param default: The default float value to return in case of an invalid
            conversion or if the value is out of range.
        :param min_val: The minimum allowable value for the converted float. If
            the value is less than `min_val`, the default is returned. Defaults to None.
        :param max_val: The maximum allowable value for the converted float. If
            the value is greater than `max_val`, the default is returned. Defaults to None.
        :return: The float value if conversion is successful and within the
            specified range; otherwise, the default value.
        :rtype: float
        """
        if self._is_unset(value):
            return default

        try:
            value = float(value)
        except Exception:
            self._warn(f"Invalid float '{value}', using default {default}")
            return default

        if min_val is not None and value < min_val:
            self._warn(f"Float '{value}' < {min_val}, using default {default}")
            return default

        if max_val is not None and value > max_val:
            self._warn(f"Float '{value}' > {max_val}, using default {default}")
            return default

        return value

    def _safe_bool(self, value: Any, default: bool) -> bool:
        """
        Converts a given value into a boolean, providing a fallback to a default
        value if the conversion is not possible. Validations include conversions
        from boolean, string representations, and ensuring logical defaults
        for invalid inputs.

        :param value: The input value to evaluate and convert to a boolean.
        :type value: Any
        :param default: The default boolean value to fall back on if the given
            value cannot be interpreted as a boolean.
        :return: The resultant boolean value based on conversion or default.
        :rtype: bool
        """
        if self._is_unset(value):
            return default

        if isinstance(value, bool):
            return value

        # Accept native int 0 / 1 (e.g. "flag = 0" from an INI file).
        if isinstance(value, int) and value in (0, 1):
            return bool(value)

        if isinstance(value, str):
            v = value.strip().lower()
            if v in {"true", "1", "yes", "y"}:
                return True
            if v in {"false", "0", "no", "n"}:
                return False

        self._warn(f"Invalid bool '{value}', using default {default}")
        return default

    def _safe_color(self, value: Any, default: str) -> str:
        """
        Ensures that the provided value is a valid color. If it is not valid, a default
        color is returned instead, and a warning is issued. This function is intended
        to handle cases where color validation is necessary.

        :param value: The input value to validate as a color.
        :type value: Any
        :param default: The default color value to use if the input value is not a valid color.
        :type default: str
        :return: The validated color if valid, otherwise the default color.
        :rtype: str
        """
        if self._is_unset(value):
            return default

        value = str(value).strip()
        if is_color_like(value):
            return value

        self._warn(f"Invalid color '{value}', using default '{default}'")
        return default

    def _safe_sequence(self, value: Any, default: list, field_name: str) -> list:
        """
        Turns a config value into a list, whatever shape it arrived in.

        List-valued keys are written in an INI as ``a, b, c`` and reach us as a string, so
        the validators iterated the value directly. A single unquoted entry, though, is
        parsed as a bare number: ``line_colors = 5`` and ``pcs = 1`` arrive as ``int``,
        and iterating those raised ``TypeError`` out of validation. Nothing caught it as a
        coercion problem, so the whole settings object was discarded and the figure was
        never written - while the run still exited 0.

        A scalar is read as a one-element list, which is what someone writing a single
        value plainly meant. Anything genuinely unusable warns and falls back, which is
        the behaviour every other key already documents.

        :param value: The raw value, of any type.
        :param default: The list to fall back to when the value cannot be used.
        :param field_name: Field name, for the warning message.
        :return: A list, never None.
        """
        if self._is_unset(value):
            return list(default)

        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]

        if isinstance(value, (list, tuple, set)):
            return list(value)

        # A lone scalar: the single-entry case, e.g. "pcs = 1" or a single colour.
        if isinstance(value, (int, float, bool)):
            return [value]

        self._warn(f"Invalid {field_name} '{value}', using default")
        return list(default)

    def _safe_cmap(self, value: Any, default: str = "viridis") -> str:
        """
        Ensures that the provided value is a registered matplotlib colormap name.
        If it is not valid, the default colormap is returned and a warning issued.

        :param value: The input value to validate as a colormap name.
        :type value: Any
        :param default: The default colormap name to use if the input is invalid.
        :type default: str
        :return: The validated colormap name if valid, otherwise the default.
        :rtype: str
        """
        if self._is_unset(value):
            return default

        import matplotlib.pyplot as plt

        value = str(value).strip()
        if value in plt.colormaps():
            return value

        self._warn(f"Invalid cmap '{value}', using default '{default}'")
        return default

    def _safe_interpolation(self, value: Any, default: str = "nearest") -> str:
        """
        Ensures that the provided value is a valid matplotlib ``imshow``
        interpolation. If it is not valid, the default is returned and a
        warning issued.

        :param value: The input value to validate as an interpolation name.
        :type value: Any
        :param default: The default interpolation to use if the input is invalid.
        :type default: str
        :return: The validated interpolation if valid, otherwise the default.
        :rtype: str
        """
        if self._is_unset(value):
            return default

        value = str(value).strip().lower()
        if value in VALID_INTERPOLATIONS:
            return value

        self._warn(f"Invalid interpolation '{value}', using default '{default}'")
        return default

    def _safe_font_weight(self, value: Any, default: str = "normal") -> str:
        """
        Ensures the value is a valid matplotlib font weight, coercing an
        invalid one to the default with a warning. Unset → default silently.

        :param value: The input value to validate as a font weight.
        :type value: Any
        :param default: The default font weight to use if the input is invalid.
        :type default: str
        :return: The validated font weight, otherwise the default.
        :rtype: str
        """
        if self._is_unset(value):
            return default

        v = str(value).strip().lower()
        if v in VALID_FONT_WEIGHTS:
            return v

        self._warn(f"Invalid font weight '{value}', using '{default}'")
        return default

    def _safe_font_family(self, value: Any, default: str = "dejavu sans") -> str:
        """
        Ensures the value is an installed font family, coercing an unknown one
        to the default with a warning. Unset → default silently.

        :param value: The input value to validate as a font family.
        :type value: Any
        :param default: The default font family to use if the input is unknown.
        :type default: str
        :return: The validated font family, otherwise the default.
        :rtype: str
        """
        if self._is_unset(value):
            return default

        v = str(value).strip().lower()
        if v in AVAILABLE_FONTS:
            return v

        self._warn(f"Font '{v}' not found, using '{default}'")
        return default

    # REGISTRY HELPERS
    @classmethod
    def resolve(cls, alias: str) -> Type["PlotSettingsBase"]:
        """
        Resolves an alias to the corresponding class type from the registry.

        This class method is used to look up and return a class type corresponding to the
        provided alias. The alias is matched in a case-insensitive manner by converting it
        to uppercase before lookup. It ensures dynamic resolution of class types registered
        under specific aliases.

        :param alias: A string identifier used to reference a specific class type. The
            alias is matched in a case-insensitive manner.
        :type alias: str
        :return: The class type associated with the provided alias.
        :rtype: Type["PlotSettingsBase"]
        :raises KeyError: If the alias does not exist in the registry.
        """
        return cls._registry[alias.upper()]

    @classmethod
    def get_registry(cls):
        """
        Retrieve the current state of the registry as a dictionary.

        This class method provides access to the registry, which is
        maintained as a mapping in the class-level storage. It returns
        a copy of the registry to ensure that direct modifications cannot
        occur to the underlying data.

        :return: A dictionary containing the registered items.
        :rtype: dict
        """
        return dict(cls._registry)

    @classmethod
    def get_all_aliases(cls):
        """
        Provides a class-level utility method to retrieve all registered aliases
        associated with the `cls` class. Aliases are used to map and identify
        specific entries in the `_registry` dictionary of the class.

        :raises KeyError: If the `_registry` attribute is not defined in the
            class.
        :rtype: list
        :return: A list of alias names registered within the class.
        """
        return list(cls._registry.keys())


