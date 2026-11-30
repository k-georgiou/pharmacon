"""
Pharmacon: A Molecular Dynamics Simulation Analysis Toolkit
    Copyright© 2026  Kyriakos Georgiou

Principal Component Analysis plot settings.

- ``PCAPlotTimeSeriesSettings``        — PC projections vs time.
- ``PCAPlotScatterSettings``           — 2-component scatter plot.
- ``PCAPlotVarianceRatioSettings``     — explained-variance scree plot.
- ``PCAPlotFESHeatmapSettings``        — free-energy surface (−kT·ln P) map.
- ``PCAPlotProbabilityHeatmapSettings``— probability density map.
"""
import re

from ._base import (
    PlotSettingsBase,
    VALID_EXTENSIONS,
    VALID_FONT_WEIGHTS,
    VALID_LINE_STYLES,
    VALID_LEGEND_LOCS,
    AVAILABLE_FONTS,
    Namespace,
    ClassVar,
    Tuple,
    List,
    dataclass,
    field,
    fields,
    asdict,
    logger,
)
from matplotlib.colors import is_color_like


__all__ = [
    "PCAPlotTimeSeriesSettings",
    "PCAPlotScatterSettings",
    "PCAPlotVarianceRatioSettings",
    "PCAPlotFESHeatmapSettings",
    "PCAPlotProbabilityHeatmapSettings",
]


# Flags and fonts that the PCA validators below did not check. Unchecked, "n" was a
# truthy string (so "disable_title = n" removed the title), "1" was not a bool (so
# "plot_in_one = 1" dropped the combined figure), and an unusable font size or weight
# went straight to matplotlib, which failed the figure.
_PCA_FLAG_FIELDS: Tuple[str, ...] = (
    "fig_transparent", "tight_layout", "enable_grid", "disable_title", "disable_legend",
    "legend_frame", "disable_colorbar", "cumulative_line", "plot_multiple", "plot_in_one",
)
_PCA_FONT_SIZE_FIELDS: Tuple[str, ...] = (
    "font_size_title", "font_size_label", "font_size_ticks", "font_size_legend",
)


def _validate_unchecked_pca_fields(settings: PlotSettingsBase) -> None:
    """
    Validates the flags, font sizes, font weight, font family, legend position and grid
    style of a PCA plot, falling back to that plot's own defaults with a warning.

    It runs before the class's own checks, so a value those checks would replace without
    a word is reported instead.

    :param settings: The PCA settings object being validated.
    :type settings: PlotSettingsBase
    :return: None
    """
    for name in _PCA_FLAG_FIELDS:
        if hasattr(settings, name):
            setattr(settings, name,
                    settings._safe_bool(getattr(settings, name), settings._field_default(name)))
    for name in _PCA_FONT_SIZE_FIELDS:
        if hasattr(settings, name):
            setattr(settings, name,
                    settings._safe_int(getattr(settings, name), settings._field_default(name), 1))
    settings.font_weight_title = settings._safe_font_weight(
        settings.font_weight_title, settings._field_default("font_weight_title"))
    settings.font_family = settings._safe_font_family(
        settings.font_family, settings._field_default("font_family"))
    if str(settings.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
        settings._warn(f"Invalid legend_loc '{settings.legend_loc}', using "
                       f"'{settings._field_default('legend_loc')}'")
        settings.legend_loc = settings._field_default("legend_loc")
    if str(settings.grid_style).strip() not in VALID_LINE_STYLES:
        settings._warn(f"Invalid grid_style '{settings.grid_style}', using "
                       f"'{settings._field_default('grid_style')}'")
        settings.grid_style = settings._field_default("grid_style")


def _parse_component_entry(entry: object) -> int | Tuple[int, int]:
    """
    Reads one entry of a ``components`` list: a component number, or a pair written
    as ``1 2`` (the form the example INIs document) or as a two-number tuple/list.

    :param entry: One entry, as the INI reader delivered it.
    :type entry: object
    :return: A component number, or a pair of component numbers.
    :rtype: int | Tuple[int, int]
    :raises ValueError: If the entry is neither.
    """
    if isinstance(entry, bool):
        raise ValueError(f"not a component: {entry!r}")
    if isinstance(entry, int):
        return entry
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        return int(entry[0]), int(entry[1])
    tokens = str(entry).split()
    if len(tokens) == 1:
        return int(tokens[0])
    if len(tokens) == 2:
        return int(tokens[0]), int(tokens[1])
    raise ValueError(f"not a component or a pair: {entry!r}")


def _validate_components(settings: PlotSettingsBase) -> None:
    """
    Normalises ``components`` to the forms the PCA plotter accepts: ``None`` (all
    pairs), a list of component numbers, or a list of pairs. ``1 2, 3 4`` - the form
    the example INIs document - becomes ``[(1, 2), (3, 4)]``. Anything else, such as a
    single number, warns and falls back to ``None``.

    :param settings: The PCA settings object being validated.
    :type settings: PlotSettingsBase
    :return: None
    """
    value = settings.components
    if value is None:
        return
    if isinstance(value, tuple) and len(value) == 2 and all(
            isinstance(x, int) and not isinstance(x, bool) for x in value):
        return
    if isinstance(value, str):
        entries: list = [part for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    else:
        entries = [value]
    try:
        parsed = [_parse_component_entry(entry) for entry in entries]
    except (TypeError, ValueError):
        parsed = []
    numbers = [p for p in parsed if isinstance(p, int)]
    pairs = [p for p in parsed if isinstance(p, tuple)]
    valid = bool(parsed) and all(
        n >= 1 for p in parsed for n in ((p,) if isinstance(p, int) else p))
    if valid and pairs and not numbers:
        settings.components = pairs
    elif valid and numbers and not pairs and len(numbers) >= 2:
        settings.components = numbers
    else:
        settings._warn(f"Invalid components '{value}': give at least two component "
                       "numbers (1, 2, 3) or pairs (1 2, 1 3); plotting all pairs")
        settings.components = None


@dataclass
class PCAPlotTimeSeriesSettings(PlotSettingsBase):

    alias: ClassVar[Tuple[str, ...]] = (
        "PCA-TIMESERIES",
        "PCA_TIMESERIES",

    )

    # ---- figure ----
    fig_size_width: float = 10
    fig_size_height: float = 6
    fig_dpi: int = 300
    fig_basename: str = "pca_timeseries"
    fig_format: str = "png"
    fig_transparent: bool = False
    tight_layout: bool = True
    bg_color: str = "white"

    # ---- labels ----
    fig_title: str = "PCA Time Series"
    x_label: str = "Time (ps)"
    y_label: str = "Projection Value"

    # ---- fonts ----
    font_family: str = "dejavu sans"
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_ticks: int = 10
    font_size_legend: int = 10
    font_weight_title: str = "bold"

    # ---- line styling ----
    line_width: float = 1.5
    line_alpha: float = 0.9

    # ---- PC selection ----
    pcs: List[int] = field(default_factory=lambda: [1, 2, 3])

    # ---- legend ----
    disable_legend: bool = False
    legend_loc: str = "best"
    legend_frame: bool = True
    legend_alpha: float = 1.0

    # ---- grid ----
    enable_grid: bool = True
    grid_style: str = "dashed"
    grid_alpha: float = 0.3

    disable_title: bool = False

    # -----------------------------------------------------

    # ---------------- PRESENTATION ----------------
    # Added so these plots offer what the rest of the toolkit already does. Every one
    # defaults to the behaviour that was in place before, so no existing figure moves:
    # an unset per-axis font follows the shared label setting, and "best" is what
    # matplotlib already chose for the legend.
    legend_n_col: int = 1
    grid_color: str | None = None
    grid_linewidth: float | None = None
    x_tick_rotation: float = 0.0
    y_tick_rotation: float = 0.0
    font_size_x: int | None = None
    font_size_y: int | None = None
    font_weight_x: str | None = None
    font_weight_y: str | None = None
    disable_x_label: bool = False
    disable_y_label: bool = False

    def _validate_fields(self) -> None:

        _validate_unchecked_pca_fields(self)

        self.fig_dpi = self._safe_int(self.fig_dpi, 300, 50, 2000)
        self.fig_size_width = self._safe_float(self.fig_size_width, 10, 2, 40)
        self.fig_size_height = self._safe_float(self.fig_size_height, 6, 2, 40)

        self.fig_format = str(self.fig_format).lower()
        if f".{self.fig_format}" not in VALID_EXTENSIONS:
            self._warn("Invalid fig_format — using png")
            self.fig_format = "png"

        self.bg_color = self._safe_color(self.bg_color, "white")

        # str() first: a non-string value here used to raise AttributeError out of
        # validation, which discarded the settings object and lost the figure.
        self.font_family = (
            str(self.font_family).strip().lower()
            if str(self.font_family).strip().lower() in AVAILABLE_FONTS
            else "dejavu sans"
        )

        self.font_size_title = self._safe_int(self.font_size_title, 14, 1)
        self.font_size_label = self._safe_int(self.font_size_label, 12, 1)
        self.font_size_ticks = self._safe_int(self.font_size_ticks, 10, 1)
        self.font_size_legend = self._safe_int(self.font_size_legend, 10, 1)

        self.line_width = self._safe_float(self.line_width, 1.5, 0.1, 10)
        self.line_alpha = self._safe_float(self.line_alpha, 0.9, 0, 1)

        self.legend_loc = (
            str(self.legend_loc).strip().lower()
            if str(self.legend_loc).strip().lower() in VALID_LEGEND_LOCS
            else "best"
        )

        self.legend_alpha = self._safe_float(self.legend_alpha, 1.0, 0, 1)
        self.grid_alpha = self._safe_float(self.grid_alpha, 0.3, 0, 1)

        # str() first: an unhashable value (a list, from "grid_style = 1,2") raised
        # TypeError when tested against this set and cost the whole figure.
        if str(self.grid_style).strip() not in VALID_LINE_STYLES:
            self.grid_style = "dashed"

        # A single unquoted entry ("pcs = 1") arrives as a bare int, which is not
        # iterable; a non-numeric entry raised ValueError. Both used to cost the figure.
        requested = self._safe_sequence(self.pcs, [1, 2, 3], "pcs")
        kept = []
        for pc in requested:
            try:
                number = int(pc)
            except (TypeError, ValueError):
                self._warn(f"Invalid pcs entry '{pc}', ignoring it")
                continue
            if number > 0:
                kept.append(number)
        if not kept:
            self._warn("pcs empty, restoring defaults")
            kept = [1, 2, 3]
        self.pcs = kept

        # ---- presentation ----
        if str(self.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
            self._warn(f"Invalid legend_loc '{self.legend_loc}', using 'best'")
            self.legend_loc = "best"
        else:
            self.legend_loc = str(self.legend_loc).strip().lower()
        self.legend_n_col = self._safe_int(self.legend_n_col, 1, 1, 10)
        if not self._is_unset(self.grid_color):
            self.grid_color = self._safe_color(self.grid_color, None)
        if not self._is_unset(self.grid_linewidth):
            self.grid_linewidth = self._safe_float(self.grid_linewidth, None, 0.1, 10)
        self.x_tick_rotation = self._safe_float(self.x_tick_rotation, 0.0, -180, 180)
        self.y_tick_rotation = self._safe_float(self.y_tick_rotation, 0.0, -180, 180)
        # None means "follow the shared label setting", which is what happened before.
        if not self._is_unset(self.font_size_x):
            self.font_size_x = self._safe_int(self.font_size_x, None, 1)
        if not self._is_unset(self.font_size_y):
            self.font_size_y = self._safe_int(self.font_size_y, None, 1)
        if not self._is_unset(self.font_weight_x):
            self.font_weight_x = self._safe_font_weight(self.font_weight_x, None)
        if not self._is_unset(self.font_weight_y):
            self.font_weight_y = self._safe_font_weight(self.font_weight_y, None)
        self.disable_x_label = self._safe_bool(self.disable_x_label, False)
        self.disable_y_label = self._safe_bool(self.disable_y_label, False)


    def namespace(self) -> Namespace:
        return Namespace(**asdict(self))


@dataclass
class PCAPlotScatterSettings(PlotSettingsBase):

    alias: ClassVar[Tuple[str, ...]] = (
        "PCA-SCATTER",
        "PCA_SCATTER",
    )

    # ---- figure ----
    fig_size_width: float = 8
    fig_size_height: float = 8
    fig_dpi: int = 300
    fig_basename: str = "pca_scatter"
    fig_format: str = "png"
    fig_transparent: bool = False
    tight_layout: bool = True
    bg_color: str = "white"

    # ---- labels ----
    fig_title: str = "PCA Scatter"
    x_label: str = "PC1"
    y_label: str = "PC2"

    font_family: str = "dejavu sans"
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_ticks: int = 10

    font_weight_title: str = "bold"

    # ---- PCA components ----
    pc_x: int = 1
    pc_y: int = 2

    # ---- scatter styling ----
    scatter_size: float = 20
    scatter_alpha: float = 0.8
    cmap: str = "viridis"

    disable_colorbar: bool = False

    enable_grid: bool = True
    grid_style: str = "dashed"
    grid_alpha: float = 0.3

    disable_title: bool = False

    # -----------------------------------------------------

    # ---------------- PRESENTATION ----------------
    # Added so these plots offer what the rest of the toolkit already does. Every one
    # defaults to the behaviour that was in place before, so no existing figure moves:
    # an unset per-axis font follows the shared label setting, and "best" is what
    # matplotlib already chose for the legend.
    legend_loc: str = "best"
    legend_n_col: int = 1
    grid_color: str | None = None
    grid_linewidth: float | None = None
    x_tick_rotation: float = 0.0
    y_tick_rotation: float = 0.0
    font_size_x: int | None = None
    font_size_y: int | None = None
    font_weight_x: str | None = None
    font_weight_y: str | None = None
    disable_x_label: bool = False
    disable_y_label: bool = False

    def _validate_fields(self) -> None:

        _validate_unchecked_pca_fields(self)

        self.fig_dpi = self._safe_int(self.fig_dpi, 300, 50, 2000)
        self.fig_size_width = self._safe_float(self.fig_size_width, 8, 2, 40)
        self.fig_size_height = self._safe_float(self.fig_size_height, 8, 2, 40)

        self.bg_color = self._safe_color(self.bg_color, "white")

        ext = f".{str(self.fig_format).strip().lower()}"
        if ext not in VALID_EXTENSIONS:
            self._warn(f"Invalid fig_format '{self.fig_format}', using '.png'")
            self.fig_format = "png"
        else:
            self.fig_format = ext.lstrip(".")

        self.cmap = self._safe_cmap(self.cmap, "viridis")

        self.scatter_size = self._safe_float(self.scatter_size, 20, 1, 1000)
        self.scatter_alpha = self._safe_float(self.scatter_alpha, 0.8, 0, 1)

        # int() on a non-numeric value raised out of validation and cost the figure.
        self.pc_x = self._safe_int(self.pc_x, 1, 1)
        self.pc_y = self._safe_int(self.pc_y, 2, 1)

        # str() first: an unhashable value (a list, from "grid_style = 1,2") raised
        # TypeError when tested against this set and cost the whole figure.
        if str(self.grid_style).strip() not in VALID_LINE_STYLES:
            self.grid_style = "dashed"

        self.grid_alpha = self._safe_float(self.grid_alpha, 0.3, 0, 1)

        # ---- presentation ----
        if str(self.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
            self._warn(f"Invalid legend_loc '{self.legend_loc}', using 'best'")
            self.legend_loc = "best"
        else:
            self.legend_loc = str(self.legend_loc).strip().lower()
        self.legend_n_col = self._safe_int(self.legend_n_col, 1, 1, 10)
        if not self._is_unset(self.grid_color):
            self.grid_color = self._safe_color(self.grid_color, None)
        if not self._is_unset(self.grid_linewidth):
            self.grid_linewidth = self._safe_float(self.grid_linewidth, None, 0.1, 10)
        self.x_tick_rotation = self._safe_float(self.x_tick_rotation, 0.0, -180, 180)
        self.y_tick_rotation = self._safe_float(self.y_tick_rotation, 0.0, -180, 180)
        # None means "follow the shared label setting", which is what happened before.
        if not self._is_unset(self.font_size_x):
            self.font_size_x = self._safe_int(self.font_size_x, None, 1)
        if not self._is_unset(self.font_size_y):
            self.font_size_y = self._safe_int(self.font_size_y, None, 1)
        if not self._is_unset(self.font_weight_x):
            self.font_weight_x = self._safe_font_weight(self.font_weight_x, None)
        if not self._is_unset(self.font_weight_y):
            self.font_weight_y = self._safe_font_weight(self.font_weight_y, None)
        self.disable_x_label = self._safe_bool(self.disable_x_label, False)
        self.disable_y_label = self._safe_bool(self.disable_y_label, False)


    def namespace(self) -> Namespace:
        return Namespace(**asdict(self))


@dataclass
class PCAPlotVarianceRatioSettings(PlotSettingsBase):

    alias: ClassVar[Tuple[str, ...]] = (
        "PCA-VARIANCE-RATIO",
        "PCA_VARIANCE_RATIO",
        "PCA-SCREE",
        "PCA_SCREE",
    )

    # ---- figure ----
    fig_size_width: float = 8
    fig_size_height: float = 6
    fig_dpi: int = 300
    fig_basename: str = "pca_variance_ratio"
    fig_format: str = "png"
    fig_transparent: bool = False
    tight_layout: bool = True
    bg_color: str = "white"

    # ---- labels ----
    fig_title: str = "PCA Explained Variance"
    x_label: str = "Principal Component"
    y_label: str = "Explained Variance Ratio"

    font_family: str = "dejavu sans"
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_ticks: int = 10
    font_weight_title: str = "bold"

    # ---- style ----
    bar_alpha: float = 0.8
    cumulative_line: bool = True
    cumulative_line_width: float = 2.0
    cumulative_alpha: float = 0.9

    enable_grid: bool = True
    grid_style: str = "dashed"
    grid_alpha: float = 0.3

    disable_title: bool = False

    # -----------------------------------------------------

    # ---------------- PRESENTATION ----------------
    # Added so these plots offer what the rest of the toolkit already does. Every one
    # defaults to the behaviour that was in place before, so no existing figure moves:
    # an unset per-axis font follows the shared label setting, and "best" is what
    # matplotlib already chose for the legend.
    legend_loc: str = "best"
    legend_n_col: int = 1
    grid_color: str | None = None
    grid_linewidth: float | None = None
    x_tick_rotation: float = 0.0
    y_tick_rotation: float = 0.0
    font_size_x: int | None = None
    font_size_y: int | None = None
    font_weight_x: str | None = None
    font_weight_y: str | None = None
    disable_x_label: bool = False
    disable_y_label: bool = False

    def _validate_fields(self) -> None:

        _validate_unchecked_pca_fields(self)

        self.fig_dpi = self._safe_int(self.fig_dpi, 300, 50, 2000)
        self.fig_size_width = self._safe_float(self.fig_size_width, 8, 2, 40)
        self.fig_size_height = self._safe_float(self.fig_size_height, 6, 2, 40)

        self.bg_color = self._safe_color(self.bg_color, "white")

        ext = f".{str(self.fig_format).strip().lower()}"
        if ext not in VALID_EXTENSIONS:
            self._warn(f"Invalid fig_format '{self.fig_format}', using '.png'")
            self.fig_format = "png"
        else:
            self.fig_format = ext.lstrip(".")

        self.bar_alpha = self._safe_float(self.bar_alpha, 0.8, 0, 1)
        self.cumulative_line_width = self._safe_float(self.cumulative_line_width, 2.0, 0.1, 10)
        self.cumulative_alpha = self._safe_float(self.cumulative_alpha, 0.9, 0, 1)

        # str() first: an unhashable value (a list, from "grid_style = 1,2") raised
        # TypeError when tested against this set and cost the whole figure.
        if str(self.grid_style).strip() not in VALID_LINE_STYLES:
            self.grid_style = "dashed"

        self.grid_alpha = self._safe_float(self.grid_alpha, 0.3, 0, 1)

        # ---- presentation ----
        if str(self.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
            self._warn(f"Invalid legend_loc '{self.legend_loc}', using 'best'")
            self.legend_loc = "best"
        else:
            self.legend_loc = str(self.legend_loc).strip().lower()
        self.legend_n_col = self._safe_int(self.legend_n_col, 1, 1, 10)
        if not self._is_unset(self.grid_color):
            self.grid_color = self._safe_color(self.grid_color, None)
        if not self._is_unset(self.grid_linewidth):
            self.grid_linewidth = self._safe_float(self.grid_linewidth, None, 0.1, 10)
        self.x_tick_rotation = self._safe_float(self.x_tick_rotation, 0.0, -180, 180)
        self.y_tick_rotation = self._safe_float(self.y_tick_rotation, 0.0, -180, 180)
        # None means "follow the shared label setting", which is what happened before.
        if not self._is_unset(self.font_size_x):
            self.font_size_x = self._safe_int(self.font_size_x, None, 1)
        if not self._is_unset(self.font_size_y):
            self.font_size_y = self._safe_int(self.font_size_y, None, 1)
        if not self._is_unset(self.font_weight_x):
            self.font_weight_x = self._safe_font_weight(self.font_weight_x, None)
        if not self._is_unset(self.font_weight_y):
            self.font_weight_y = self._safe_font_weight(self.font_weight_y, None)
        self.disable_x_label = self._safe_bool(self.disable_x_label, False)
        self.disable_y_label = self._safe_bool(self.disable_y_label, False)


    def namespace(self) -> Namespace:
        return Namespace(**asdict(self))



@dataclass
class PCAPlotFESHeatmapSettings(PlotSettingsBase):

    alias: ClassVar[Tuple[str, ...]] = (
        "PCA-FES-HEATMAP",
        "PCA_FES_HEATMAP",
        "PCA FES HEATMAP",
        "PCA FREE ENERGY HEATMAP",
    )

    # ---- components ----
    components: Tuple[int, int] | list[int] | list[tuple[int, int]] | None = None
    plot_multiple: bool = True
    plot_in_one: bool = True

    # ---- calculation ----
    bins: int = 60
    smooth_sigma: float = 1.0
    temperature: float = 310.0

    # ---- contour / heatmap ----
    cmap: str = "plasma"
    n_levels: int = 12

    # ---- figure ----
    fig_size_width: float = 8
    fig_size_height: float = 6
    fig_dpi: int = 600
    fig_basename: str = "pca_heatmap_fes"
    fig_format: str = "png"
    fig_transparent: bool = False
    tight_layout: bool = True
    bg_color: str = "white"

    # ---- labels ----
    fig_title: str = ""
    x_label: str = ""
    y_label: str = ""

    font_family: str = "dejavu sans"
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_ticks: int = 10
    font_weight_title: str = "bold"

    # ---- style ----
    enable_grid: bool = True
    grid_style: str = "dashed"
    grid_alpha: float = 0.3

    disable_title: bool = False

    # -----------------------------------------------------

    # ---------------- PRESENTATION ----------------
    # Added so these plots offer what the rest of the toolkit already does. Every one
    # defaults to the behaviour that was in place before, so no existing figure moves:
    # an unset per-axis font follows the shared label setting, and "best" is what
    # matplotlib already chose for the legend.
    legend_loc: str = "best"
    legend_n_col: int = 1
    grid_color: str | None = None
    grid_linewidth: float | None = None
    x_tick_rotation: float = 0.0
    y_tick_rotation: float = 0.0
    font_size_x: int | None = None
    font_size_y: int | None = None
    font_weight_x: str | None = None
    font_weight_y: str | None = None
    disable_x_label: bool = False
    disable_y_label: bool = False

    def _validate_fields(self) -> None:

        _validate_unchecked_pca_fields(self)

        # ---- figure ----
        self.fig_dpi = self._safe_int(self.fig_dpi, 600, 50, 2000)
        self.fig_size_width = self._safe_float(self.fig_size_width, 8, 2, 40)
        self.fig_size_height = self._safe_float(self.fig_size_height, 6, 2, 40)

        self.bg_color = self._safe_color(self.bg_color, "white")

        ext = f".{str(self.fig_format).strip().lower()}"
        if ext not in VALID_EXTENSIONS:
            self._warn(f"Invalid fig_format '{self.fig_format}', using '.png'")
            self.fig_format = "png"
        else:
            self.fig_format = ext.lstrip(".")

        self.cmap = self._safe_cmap(self.cmap, "plasma")

        # ---- bins / smoothing ----
        self.bins = self._safe_int(self.bins, 60, 10, 500)
        self.smooth_sigma = self._safe_float(self.smooth_sigma, 1.0, 0.0, 10.0)
        self.temperature = self._safe_float(self.temperature, 310.0, 1.0, 1000.0)

        # ---- contour ----
        self.n_levels = self._safe_int(self.n_levels, 12, 3, 100)

        # ---- grid ----
        # str() first: an unhashable value (a list, from "grid_style = 1,2") raised
        # TypeError when tested against this set and cost the whole figure.
        if str(self.grid_style).strip() not in VALID_LINE_STYLES:
            self.grid_style = "dashed"

        self.grid_alpha = self._safe_float(self.grid_alpha, 0.3, 0, 1)

        # ---- components sanity ----
        _validate_components(self)

        # ---- presentation ----
        if str(self.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
            self._warn(f"Invalid legend_loc '{self.legend_loc}', using 'best'")
            self.legend_loc = "best"
        else:
            self.legend_loc = str(self.legend_loc).strip().lower()
        self.legend_n_col = self._safe_int(self.legend_n_col, 1, 1, 10)
        if not self._is_unset(self.grid_color):
            self.grid_color = self._safe_color(self.grid_color, None)
        if not self._is_unset(self.grid_linewidth):
            self.grid_linewidth = self._safe_float(self.grid_linewidth, None, 0.1, 10)
        self.x_tick_rotation = self._safe_float(self.x_tick_rotation, 0.0, -180, 180)
        self.y_tick_rotation = self._safe_float(self.y_tick_rotation, 0.0, -180, 180)
        # None means "follow the shared label setting", which is what happened before.
        if not self._is_unset(self.font_size_x):
            self.font_size_x = self._safe_int(self.font_size_x, None, 1)
        if not self._is_unset(self.font_size_y):
            self.font_size_y = self._safe_int(self.font_size_y, None, 1)
        if not self._is_unset(self.font_weight_x):
            self.font_weight_x = self._safe_font_weight(self.font_weight_x, None)
        if not self._is_unset(self.font_weight_y):
            self.font_weight_y = self._safe_font_weight(self.font_weight_y, None)
        self.disable_x_label = self._safe_bool(self.disable_x_label, False)
        self.disable_y_label = self._safe_bool(self.disable_y_label, False)


    def namespace(self) -> Namespace:
        return Namespace(**asdict(self))



@dataclass
class PCAPlotProbabilityHeatmapSettings(PlotSettingsBase):

    alias: ClassVar[Tuple[str, ...]] = (
        "PCA-PROBABILITY-HEATMAP",
        "PCA_PROBABILITY_HEATMAP",
        "PCA PROBABILITY HEATMAP",
    )

    # ---- components ----
    components: Tuple[int, int] | list[int] | list[tuple[int, int]] | None = None
    plot_multiple: bool = True
    plot_in_one: bool = True

    # ---- calculation ----
    bins: int = 60
    smooth_sigma: float = 1.0

    # ---- contour / heatmap ----
    cmap: str = "viridis"
    n_levels: int = 12

    # ---- figure ----
    fig_size_width: float = 8
    fig_size_height: float = 6
    fig_dpi: int = 600
    fig_basename: str = "pca_heatmap_probability"
    fig_format: str = "png"
    fig_transparent: bool = False
    tight_layout: bool = True
    bg_color: str = "white"

    # ---- labels ----
    fig_title: str = ""
    x_label: str = ""
    y_label: str = ""

    font_family: str = "dejavu sans"
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_ticks: int = 10
    font_weight_title: str = "bold"

    # ---- style ----
    enable_grid: bool = True
    grid_style: str = "dashed"
    grid_alpha: float = 0.3

    disable_title: bool = False

    # -----------------------------------------------------

    # ---------------- PRESENTATION ----------------
    # Added so these plots offer what the rest of the toolkit already does. Every one
    # defaults to the behaviour that was in place before, so no existing figure moves:
    # an unset per-axis font follows the shared label setting, and "best" is what
    # matplotlib already chose for the legend.
    legend_loc: str = "best"
    legend_n_col: int = 1
    grid_color: str | None = None
    grid_linewidth: float | None = None
    x_tick_rotation: float = 0.0
    y_tick_rotation: float = 0.0
    font_size_x: int | None = None
    font_size_y: int | None = None
    font_weight_x: str | None = None
    font_weight_y: str | None = None
    disable_x_label: bool = False
    disable_y_label: bool = False

    def _validate_fields(self) -> None:

        _validate_unchecked_pca_fields(self)

        # ---- figure ----
        self.fig_dpi = self._safe_int(self.fig_dpi, 600, 50, 2000)
        self.fig_size_width = self._safe_float(self.fig_size_width, 8, 2, 40)
        self.fig_size_height = self._safe_float(self.fig_size_height, 6, 2, 40)

        self.bg_color = self._safe_color(self.bg_color, "white")

        ext = f".{str(self.fig_format).strip().lower()}"
        if ext not in VALID_EXTENSIONS:
            self._warn(f"Invalid fig_format '{self.fig_format}', using '.png'")
            self.fig_format = "png"
        else:
            self.fig_format = ext.lstrip(".")

        self.cmap = self._safe_cmap(self.cmap, "viridis")

        # ---- bins / smoothing ----
        self.bins = self._safe_int(self.bins, 60, 10, 500)
        self.smooth_sigma = self._safe_float(self.smooth_sigma, 1.0, 0.0, 10.0)

        # ---- contour ----
        self.n_levels = self._safe_int(self.n_levels, 12, 3, 100)

        # ---- grid ----
        # str() first: an unhashable value (a list, from "grid_style = 1,2") raised
        # TypeError when tested against this set and cost the whole figure.
        if str(self.grid_style).strip() not in VALID_LINE_STYLES:
            self.grid_style = "dashed"

        self.grid_alpha = self._safe_float(self.grid_alpha, 0.3, 0, 1)

        # ---- components sanity ----
        _validate_components(self)

        # ---- presentation ----
        if str(self.legend_loc).strip().lower() not in VALID_LEGEND_LOCS:
            self._warn(f"Invalid legend_loc '{self.legend_loc}', using 'best'")
            self.legend_loc = "best"
        else:
            self.legend_loc = str(self.legend_loc).strip().lower()
        self.legend_n_col = self._safe_int(self.legend_n_col, 1, 1, 10)
        if not self._is_unset(self.grid_color):
            self.grid_color = self._safe_color(self.grid_color, None)
        if not self._is_unset(self.grid_linewidth):
            self.grid_linewidth = self._safe_float(self.grid_linewidth, None, 0.1, 10)
        self.x_tick_rotation = self._safe_float(self.x_tick_rotation, 0.0, -180, 180)
        self.y_tick_rotation = self._safe_float(self.y_tick_rotation, 0.0, -180, 180)
        # None means "follow the shared label setting", which is what happened before.
        if not self._is_unset(self.font_size_x):
            self.font_size_x = self._safe_int(self.font_size_x, None, 1)
        if not self._is_unset(self.font_size_y):
            self.font_size_y = self._safe_int(self.font_size_y, None, 1)
        if not self._is_unset(self.font_weight_x):
            self.font_weight_x = self._safe_font_weight(self.font_weight_x, None)
        if not self._is_unset(self.font_weight_y):
            self.font_weight_y = self._safe_font_weight(self.font_weight_y, None)
        self.disable_x_label = self._safe_bool(self.disable_x_label, False)
        self.disable_y_label = self._safe_bool(self.disable_y_label, False)


    def namespace(self) -> Namespace:
        return Namespace(**asdict(self))