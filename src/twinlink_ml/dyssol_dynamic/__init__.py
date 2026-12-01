"""Dynamic Dyssol runs as a data source: a probe of the tool chain, no study.

``export``      -- text export of ``DyssolC`` -> time series, fixed time grid, grid error.
``excitation``  -- piecewise-constant excitation plan and its Dyssol time points.
``flowsheets``  -- scripts for the stock granulator example and for a small dryer flowsheet.
``runner``      -- one ``DyssolC`` process per run with wall time and peak memory.
``installation`` -- entries of the materials database, unit parameters of a result file.

Driver: ``scripts/run_dyssol_dynamic_probe.py``.
"""
