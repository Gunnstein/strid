# Changelog

## Unreleased

### Added

- Graphical user interface, `strid.gui`, started by the command `strid-gui`
  and installed by `pip install "strid[gui]"`. See the
  [guide](docs/gui/guide.md).
  - Import of text and CSV files, NumPy, MATLAB and Excel files, with a
    preview and warnings about the quality of the data. The time can be in
    seconds or date and time. A window with a bar tells how the import
    goes.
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
  - Suggestions of modes from groups of stable poles, which the user
    approves.
  - Many recordings: the same identification for all of them, the picked
    modes found again in the others, and the modes followed from
    recording to recording.
  - Frequency and damping ratio of a mode from a free decay.
  - A check of the picked modes: the PSD which they can give is drawn over
    the measured PSD in the stabilization diagram, and is updated when a
    mode is picked.
  - The guide is installed with the program, *Help > Guide* opens it in the
    browser.
  - *Help > Example data* adds simulated measurements of a shear frame, with
    a spatial model and the exact modes, to try the program with, also with
    the load as inputs.
  - Project file in an open, versioned format without pickle, undo and
    redo, recovery, report as HTML or PDF, and the session as a plain
    Python script which gives the same numbers.
  - Extensions: other packages can add menu entries, panels and file
    formats (`strid.gui.add_file_format`) by the entry point group
    `strid.gui.extensions`. The extension `strid-files` in
    `extensions/files` reads TDMS and HDF5 files, and is installed by
    itself. File > Extensions shows the extensions and installs others
    from a folder, and `strid-gui --no-extensions` starts without them.
  - A Python console where the variable `project` is what the window
    shows. `strid.gui.Project` can also be used in scripts without the
    window, and does not need the optional packages.
- `strid.find_mac_matrix`: the MAC between all pairs of two sets of mode
  shapes.
- `strid.normalize_mode_shape`: scale a mode shape to the largest
  component, to unit length, to be as real as possible or by one component.
- `strid.save_modes` and `strid.load_modes`: modes as JSON or CSV files,
  see [Files with modes](docs/gui/modes-format.md).
- `strid.find_mode_clusters` and `strid.find_cluster_mode`: the stable
  poles of many model orders grouped by frequency and mode shape, to
  suggest the physical modes.
- `strid.find_similar_modes`: the same mode in the other model orders, to see
  how much its frequency and damping ratio vary.
- `strid.find_correlation_matrix` and
  `strid.find_modal_correlation_matrix`: the correlations between channels,
  and the part of them which a set of modes can give. The spectra of the
  two show which peaks of a measurement the modes explain.
- `strid.find_free_decay`: frequency and damping ratio of a mode from the
  envelope of a free decay.
- `strid.merge_modes`: one mode shape from several recordings, where some of
  the sensors were moved between them.
- `strid.find_spikes` and `strid.remove_spikes`: single samples which are
  far from those around them, e.g. from a loose cable.
- `SpatialModel.save`, `SpatialModel.load`, `to_dict` and `from_dict`: a
  spatial model as a JSON file, which is safe to share (a pickle can run
  code when it is opened).
- `strid.filter_modes`, `strid.find_stable_modes` and
  `strid.find_stability_levels`: the stability criteria of the
  stabilization diagram as functions, with the adjustable limits `tol_f`,
  `tol_xi` and `tol_mac`. `StabilizationDiagram` uses the same functions,
  and gives the same result as before.

### Changed

- `strid.utils.find_psd_matrix` is much faster with many channels, with the
  same result apart from the last digits.
- `DataDrivenStochasticSID` is faster and uses less memory, with the same
  result: a large matrix which was not used is no longer computed.
- The subspace methods use a small part of the memory for long recordings,
  with the same result: the block Hankel matrix is used some columns at a
  time. It was 17 GB with 30 channels, 360000 samples and 100 block rows.
- The modal phase collinearity of a mode shape with one component is 1, it
  was `nan` with a warning.
- `strid.spatial` is much faster for large models: `SpatialModel.U` takes
  0.1 s instead of 50 s for 1000 nodes, with the same result apart from the
  last digits.
- The tests are faster.

Nothing else is removed or changed in the existing functions and classes.
`pip install strid` installs the same packages as before, and
`import strid` does not load the user interface.
