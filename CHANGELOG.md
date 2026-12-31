# Changelog

## Unreleased

### Added

- Graphical user interface, `strid.gui`, started by the command `strid-gui`
  and installed by `pip install "strid[gui]"`. See the
  [guide](docs/gui/guide.md).
  - Import of text and CSV files, NumPy, MATLAB and Excel files, with a
    preview and warnings about the quality of the data.
  - Preprocessing as an ordered list of steps which can be changed,
    switched off and moved. The raw data is never changed.
  - All identification methods: covariance driven, data driven and combined
    subspace identification, and pLSCF from FRF or PSD.
  - Stabilization diagram where modes are picked with the mouse, with
    adjustable stability criteria.
  - Mode shapes: complexity plot, scaling, and animation in 3D on a
    `strid.spatial.SpatialModel`.
  - Comparison with modes from another source: MAC matrix, paired modes and
    differences in frequency and damping.
  - Project file in an open, versioned format without pickle, undo and
    redo, recovery, report as HTML or PDF, and the session as a plain
    Python script which gives the same numbers.
  - A Python console where the variable `project` is what the window
    shows. `strid.gui.Project` can also be used in scripts without the
    window, and does not need the optional packages.
- `strid.find_mac_matrix`: the MAC between all pairs of two sets of mode
  shapes.
- `strid.normalize_mode_shape`: scale a mode shape to the largest
  component, to unit length, to be as real as possible or by one component.
- `strid.save_modes` and `strid.load_modes`: modes as JSON or CSV files,
  see [Files with modes](docs/gui/modes-format.md).
- `SpatialModel.save`, `SpatialModel.load`, `to_dict` and `from_dict`: a
  spatial model as a JSON file, which is safe to share (a pickle can run
  code when it is opened).
- `strid.filter_modes`, `strid.find_stable_modes` and
  `strid.find_stability_levels`: the stability criteria of the
  stabilization diagram as functions, with the adjustable limits `tol_f`,
  `tol_xi` and `tol_mac`. `StabilizationDiagram` uses the same functions,
  and gives the same result as before.

### Changed

- `strid.utils.find_psd_matrix` is faster, with the same result.
- The tests are faster.

Nothing is removed or changed in the existing functions and classes.
`pip install strid` installs the same packages as before, and
`import strid` does not load the user interface.
