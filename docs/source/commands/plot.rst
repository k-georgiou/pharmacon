plot
====

Render publication-ready plots directly from Pharmacon artifacts.  The plotter
auto-discovers which analysis groups are present in the file and dispatches to
the appropriate rendering functions.  Plot appearance is fully customisable via
INI configuration files — see :doc:`/plot_configuration` for the full
reference.

.. contents:: Subcommands
   :local:
   :depth: 1

----

plot pta
--------

Generate all compatible plots for every group found in a ``.pta`` file.
The type of figure produced depends on the analysis stored in the file:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Analysis in file
     - Plots produced
   * - ``rmsd``, ``distances``, ``angles``
     - Time-series line plot (``PTA-UNIFIED``)
   * - ``rmsf``
     - Per-atom RMSF profile
   * - ``pl_interactions``
     - Stacked column (×2), heatmap (×2), pie charts, ligand monitor heatmap
   * - ``pp_interactions``
     - Timeline heatmap, residue heatmap, stacked column
   * - ``hbonds``
     - Residue×residue heatmap, occupancy ranking, H-bond network graph, timeline, count-per-frame
   * - ``pca``
     - Time series, scatter, variance-ratio scree, FES heatmap, probability heatmap

Plots that require per-frame data are automatically skipped on merged files
(``is_merged=True``).

**Arguments**

.. list-table::
   :header-rows: 1
   :widths: 35 10 55

   * - Flag
     - Required
     - Description
   * - ``-i / --input``
     - Yes
     - Input ``.pta`` file
   * - ``-o / --output``
     - Yes
     - Output directory where plot files will be written
   * - ``-c / --config``
     - No
     - Pharmacon INI file with plot-settings overrides (see :doc:`/plot_configuration`)
   * - ``--overwrite``
     - No
     - Write into a non-empty output directory, replacing figures with the same names; other files are left alone
   * - ``-mw / --maxwarnings``
     - No
     - Maximum coercion warnings per plot before the plot is skipped (default: 0). A skipped or failed plot makes the command exit with status 1 once every other plot has been drawn
   * - ``-l / --log``
     - No
     - Log file (default: ``plot_pta.log``)
   * - ``-fl / --file-logging-level``
     - No
     - File log verbosity (default: ``DEBUG``)
   * - ``-tl / --terminal-logging-level``
     - No
     - Terminal log verbosity (default: ``INFO``)

**Examples**

Plot RMSD results:

.. code-block:: bash

   pharmacon plot pta \
       -i rmsd.pta \
       -o ./plots/

Plot protein–ligand interactions:

.. code-block:: bash

   pharmacon plot pta \
       -i pl_interactions.pta \
       -o ./plots/

Plot a merged artifact with a custom INI theme:

.. code-block:: bash

   pharmacon plot pta \
       -i pli_merged.pta \
       -o ./plots/ \
       -c my_theme.ini \
       --overwrite

Use the master INI that covers every plot type:

.. code-block:: bash

   pharmacon plot pta \
       -i run.pta \
       -o ./plots/ \
       -c examples/plot_ini/all_plots.ini

Label GPCR residues with Ballesteros–Weinstein or GPCRdb numbers (``N 6.55``
instead of ``N 250``): name a CSV table once, at the top of the INI, above the
first section.  A relative path is read from the INI file's folder.  The columns
are described in :doc:`/plot_configuration` (section 3.7), and
``examples/plot_ini/generic_numbering_example.csv`` is a complete table:

.. code-block:: ini

   generic_numbering = generic_numbering.csv

   [PLI-STACKED-COLUMN-1]
   fig_title = Ligand contacts

.. code-block:: bash

   pharmacon plot pta \
       -i pl_interactions.pta \
       -o ./plots/ \
       -c gpcr.ini

Generate all PCA plots:

.. code-block:: bash

   pharmacon trajectory pca -p topol.tpr -x traj.xtc -sel "protein and name CA" -n ca -c 5 -o pca.pta
   pharmacon plot pta -i pca.pta -o pca_plots/ --overwrite
   # Produces: pca_timeseries, pca_scatter, pca_variance_ratio,
   #            pca_probability, pca_heatmap_fes
