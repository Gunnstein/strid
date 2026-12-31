# Progress of the user interface

Branch `gui`. This file is a short log of what is finished and what is next.

## Finished

- Core: `strid.stabdiag.find_stability_levels`, `find_stable_modes` and
  `filter_modes` with adjustable tolerances (one implementation of the
  stability criteria), faster `strid.utils.find_psd_matrix`, faster tests.
- Thin path: load data, detrend, covariance driven identification in the
  background, stabilization diagram, pick modes with the mouse, table of
  modes, undo and redo, save and open the project (`.strid`).
- Tests without a screen (`strid/tests/test_gui_*.py`), also with real mouse
  events, and a check without the optional packages.

## Next

1. Import dialog details, quality warnings and preprocessing views.
2. All identification methods (data driven, combined, pLSCF from FRF and PSD).
3. Mode shapes: complexity plot, MPC and MPD, normalisation, spatial model
   and animation in 3D.
4. Comparison with modes from another source, modes file format.
5. Recovery, settings, report, exports (CSV, figures, GIF, session script).
6. Verification against the shear frame and the Hell bridge data.
7. Guide with pictures, README, changelog. Extras if there is time.
