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

- All five identification methods, each tested against a plain script.
- Core: `find_mac_matrix`, `normalize_mode_shape`, `save_modes` and
  `load_modes` (JSON and CSV), `SpatialModel.save` and `SpatialModel.load`
  (JSON).
- Mode shapes: complexity plot, table, scaling, spatial model from a JSON
  file, a pickle (after a warning) or a console variable, animation in 3D
  with the sensors, GIF.

- Comparison: modes from a JSON or CSV file or from another identification,
  channels matched by name with sign and scale, MAC matrix, paired modes
  with differences in frequency and damping, both shapes on the spatial
  model. The format of the files is described in `modes-format.md`.

- Report as HTML or PDF (`project.save_report`), with the figures inside.
- The session as a plain Python script (`project.save_script`), which gives
  exactly the same modes without the user interface.
- Settings dialog, and recovery of projects which were not saved when the
  program stopped.

- The numbers of every figure as CSV.
- Verification against the shear frame of `example.py` and the Hell bridge
  data (`verify.py`, `verification.md`): the poles are equal to those of
  plain scripts.
- Guide with pictures (`guide.md`, pictures made by `make_images.py`), the
  formats of the files, README and changelog.

- Suggestions of modes by clustering of the stable poles
  (`strid.find_mode_clusters`), which the user approves in a dialog.
- Many recordings: `copy_identification`, `pick_same`, `track_modes` and
  the panel Tracking.

- Damping from a free decay: `strid.find_free_decay`,
  `Project.find_decay` and a dialog with the fitted envelope.

- The report has the modes from recording to recording.
- Extensions by the entry point group `strid.gui.extensions`
  (`_extensions.py`, `MainWindow.add_action` and `add_panel`).
- A review of the new code: the time of a free decay after a cut, picked
  modes from before the channels were changed, suggestions of modes which
  are picked already, and Enter in the dialog of the free decay.

- Passes with the Hell bridge recording (35 channels, positions on the
  channels, no spatial model): tables and legends which fit, mode shapes
  at the sensors, a MAC matrix of many modes, a report which fits the
  page, and the less used dialogs.
- `strid-gui --help` and `--version`. The wheel built from a clean copy
  was installed in a new environment on Linux, and the tests of the
  installed package pass.

- Passes with real mouse and keyboard events: typing in the table of
  channels (renaming a channel failed), the list of preprocessing steps
  (Delete removes a step), the MAC matrix, the complexity plot and the
  tracking figure (the value under the mouse, a click selects the row of
  the table, and the sensor of the selected channel is marked in 3D).

- Wrong values in fields and commands give a message (`inf`, `nan`, a
  model order which is not a whole number, a decimal comma).
- Speed: the data driven SSI no longer computes a matrix which it does not
  use, and `verify.py` limits the threads of the linear algebra. With one
  thread for each logical processor it was a hundred times slower while
  another program was busy. pLSCF of 35 channels, orders 10 to 40, takes
  29 s with 6 threads, nearly all of it for the eigenvalues.

- `strid-gui` limits the threads of the linear algebra (`_threads.py`), by
  the functions of the OpenBLAS inside numpy and scipy. `threadpoolctl` was
  tried first, but version 3.8 does not find the OpenBLAS of numpy 2.6 on
  Windows.

- Every menu entry was used in seven states of a project. A preprocessing
  step which can not be used is refused by its dialog.
- Import of 30 awkward files: names in a comment, a row with units, date
  and time, UTF-16, quoted numbers, text in the cells, an unfinished last
  row, MATLAB structures, and a time with few digits.

- Files with reference modes: a missing value, a frequency of zero or a
  damping in percent without the unit gives a message, not a mode of `nan`.
  Structures in MATLAB files of version 7.3 are tried (needs `h5py`).

- Random sequences of 22000 project commands: undo, redo, saving and
  opening give exactly the same project, and a command which fails changes
  nothing. The exported script gave the same modes as the project in random
  sessions, also with odd names and identifications which failed.

- 13800 random commands, menu entries and clicks in the open window gave no
  error, and the tables and figures were the same when the project was shown
  again from the start (65 comparisons). The scripts
  of the methods with inputs give the same modes in random sessions too.
  pLSCF from FRF says what is wrong with the inputs or the segments.

- The tests pass with the oldest packages which are allowed (Python 3.11,
  PySide6 6.6.0, qtconsole 5.5.0, ipykernel 6.4, with numpy 1.26, scipy 1.11
  and matplotlib 3.8) and with Python 3.15. An entry of an extension in one
  of the menus deleted the menu with PySide6 6.6.

- A long recording (30 channels, one hour at 200 Hz): the figure of the PSD
  takes 1.6 s instead of 22 s, since `find_psd_matrix` finds the spectrum of
  each channel only once, and saving 0.5 s instead of 5.6 s, since data
  which does not become smaller is not compressed.

- The pictures of the guide have no temporary folders in them. The names in
  the complexity plot are not written on top of each other. All examples in
  the documentation were run, and the links were checked.

- Figures with many channels and modes close to each other: the names of
  the picked modes in the stabilization diagram find free places, also
  after a zoom, the bars of a mode shape have names with more than 30
  channels, and the lists in the panels have room for long names.

- Long names in a small window: they are shortened in the middle in the
  figures (not in the tables), titles are not written over the legend, and
  modes which are loaded from a file are shown at once in the comparison.

- A dark theme: hints, warnings and errors have lighter colors, and the
  console is dark. The figures stay white, as when they are saved. Messages
  in empty figures are wrapped.

- The report was read page by page with 35 channels. In the PDF a table with
  long names was cut at the margin (without the MAC values), there were gaps
  below the figures, and the heads of the tables were only on the first
  page. It has numbers on the pages too, and no columns which are empty.

- In the PDF, a heading is on the same page as its text, and a table which
  continues on the next page has a line below it. The tables and the numbers
  of the figures can be saved as Excel files.

- Every method was used with dead, equal, clipped and short recordings. The
  messages name the channels and the number of samples which are needed,
  instead of "Singular matrix", and MPC is 1 with one channel.

- Spikes in the measurements: a warning, the preprocessing step *Remove
  spikes*, and `strid.find_spikes` and `strid.remove_spikes`. Nothing is
  found in noise, free decays, impacts or the Hell bridge recording.

- Recordings where the sensors are moved: `strid.merge_modes` and
  `project.merge_modes` merge the parts of the mode shapes, which is tested
  with a frame of 8 storeys measured by 4 sensors three times. The panel
  *Mode shapes* also shows merged modes and modes from files.
- Merged modes follow when a part is renamed, and tell when they are out of
  date. Found by random use of the window with merged modes.

- The merging is tried with the Hell bridge (`docs/gui/scripts/verify_merge.py`).
  *Pick the same modes* now also uses the frequencies, with the change which
  is common for the modes removed, since modes look the same at a few
  references (17 wrong picks of 266, and 29 before). There is a warning when the
  frequencies of a merged mode are too different.

- Merged modes and modes from files are shown in the project tree. All the
  menus of the tree are tested. The window no longer stops when the variable
  `project` is deleted.
- *Pick the same modes* uses the frequencies only to tell the modes apart, and
  not to choose the pole of a mode, which would hide a change of one mode.

- Tests of the file dialogs, the menu of the channels, failed and cancelled
  work, the settings files, the log file and MATLAB files of version 7.3.
  Found by them: names with a dot got no extension, a message of failed work
  could vanish at once, and wrong values in `config.toml` were used.

- Tests of everyday use: zoom and move with the mouse, change names in the
  tables, all the save buttons, sensors of a spatial model, closing with
  changes, and import of MATLAB and Excel files by the dialog. A name which
  is refused no longer stays in the table, and there is a message when a
  picture of the 3D view can not be saved.

- Small screens: the fields of a dialog can be scrolled when the screen is
  too low for them (the dialog of pLSCF needed 815 pixels), the buttons are
  always on the screen, and the wheel does not change a value by accident.
  No minus sign in front of zero in the tables.

- Recovery: it is also offered when the program is started with a project
  file, and the recovered project has a new copy at once. A damaged project
  file always gives a message which tells that the file is damaged. Tests
  start the real program, stop it as in a crash, and start it again.

- Large spatial models, e.g. from a finite element program: `SpatialModel`
  is much faster, and the guide shows how the stiffness matrix gives the
  shape between the sensors.

- The 3D view draws models with thousands of elements more than twice as
  fast, with thinner lines when they are close, and names which can be read
  on the lines.

- The file of a spatial model can have the names of the channels, e.g. when
  it is made by a finite element program. They are also used when the
  model is read before the recording, and are saved with the model.

- Names of the sensors in the 3D view are not drawn on top of each other.

- A project with 100 recordings and identifications: everything in the window
  takes less than half a second, but the report took 40 s without any sign
  of life. It now shows how far it is, can be cancelled, and can describe
  some of the recordings (`save_report(path, recordings=[...])`).

- Many files are imported at once (`load_recordings`), also when they are
  dropped on the window, and the preprocessing and the channels of one
  recording are copied to the others (`copy_steps`, `copy_channels`).
- Three identifications run at the same time, and the others wait. All of them
  were started at once, and the window was redrawn for each, which stopped it
  for 4.7 s with 100 identifications (now 0.1 s).

- A project with 1 GB of data: undo takes 0.7 s instead of 5.5 s, since data
  which is not changed is not checked again, saving takes half the time and
  less memory, and the copy for the recovery is written by a thread.

- The random test of the window has the new functions, and compares undo, the
  recovery file and the check of the data. It found that the window was not
  updated when one of the merged identifications was made again and not run.

- The tests run on macOS too, also with its own windows. `gui.wait()` never
  returned there when several identifications ran, which is corrected.

- The oldest versions which work are known: numpy 1.23.2 and scipy 1.9.2, the
  first for Python 3.11, and matplotlib 3.6.2 for the user interface. The
  full check runs with them.

- The subspace methods use the block Hankel matrix in parts, 1 GB instead of
  many times more for a long recording, and there is a clear message when
  the computer has too little memory.

- An identification with SSI shows its progress, and can be cancelled, also
  before the first model order, which takes most of the time for a long
  recording.

- The table of picked modes and the report show the range of the damping ratio
  of the same mode in the other model orders.

- Help > Guide (F1) opens the guide in the browser, from the Markdown files
  which are installed with the package.

- Help > Example data (`project.add_example()`) adds simulated measurements
  of a shear frame and its spatial model, and the empty window tells about it.

- A picture with the icon is shown while the window is made. `import strid`
  itself comes before it, and is most of the wait (scipy.signal and
  matplotlib.pyplot): 3 of 5.5 s on a laptop with power, 12 of 20 s on
  battery.

- Keyboard: each menu has a letter of its own which is not the letter of a
  panel (Alt+D is the panel Data, Alt+A the menu Data), the choices of a menu
  have different letters, and Tab goes through the fields of a dialog from
  the top and then to the buttons.
- Keyboard in the panels: Enter, F2 and Delete in the project tree; the
  arrows, plus, minus, Home and Space in the 3D view; the arrows and Enter
  in the stabilization diagram, where the tip shows the pole of the keyboard.
- Check of the picked modes: the background "Picked modes and PSD" of the
  stabilization diagram draws the PSD which the picked modes can give over
  the measured PSD, and is updated at each pick. Core:
  `strid.find_correlation_matrix` and `strid.find_modal_correlation_matrix`.
- `docs/gui/TODO.md` lists features which strid does not have. FDD was
  started in core and is kept in a git stash, not in the branch.
- File formats from extensions: `strid.gui.add_file_format(name, suffixes,
  find_variables)`, for files where the measurements are arrays with names.
  The import dialog and `read_file` then read them as MATLAB files.
- TDMS and HDF5 files: the extension `strid-files` in `extensions/files`,
  a package of its own with npTDMS and h5py, so that `strid[gui]` has no
  new dependencies. It has its own tests, which CI runs in a job of its
  own with Python 3.13 (h5py has no wheels for Python 3.15 yet). It is not on PyPI, and is installed from the repository.
- A file with groups which have different sampling rates: the rate of
  the group of the chosen array is used ("a.fs" for "a.y"), also for
  MATLAB structures. Before, the first value named fs in the file was used,
  which gave a wrong rate without a warning for the second group of an HDF5
  file. A rate of another group is used only if all the rates are equal.
  A TDMS channel with date and time is read as the time.
- A TDMS or HDF5 file without the extension strid-files, e.g. a project
  which has the path to one: the message names the extension. Before, the
  file was read as text, "There are no rows with numbers in the file".
- The import dialog with a large file (24 channels, 2 million samples):
  6 s for each change of an option, of which 5 s are the checks of the data
  (spikes) and not the reading. The time is not changed: the median
  filter of the search can not be made much faster with the same result.
  The pointer now shows that the program is busy, in the dialog and while
  the file is imported.
- The tests of strid pass also when an extension is installed: one test
  expected that there were none.
- strid-files: a sampling rate as text ("100 Hz", "10 ms") is read, and
  the unit of an HDF5 dataset with many channels is the unit of each
  channel (the name of an array such as "acc [g]" gives "acc1 [g]", ...).
- File > Extensions: the list of the extensions with their state (in use,
  failed with the reason, after a restart, not installed), and the
  installation of one from a folder by pip or uv in the console. The
  versions of the installed packages are kept by a constraints file.
  "Restart strid" starts the program again in a new process.
  `strid-gui --no-extensions` (or the variable STRID_NO_EXTENSIONS) starts
  without them. The code is the one of strapy, with the names changed:
  `_extension_list.py` without Qt and `_extension_dialog.py`.
- The installer was tried for real with pip and with uv: strid-files is
  installed and in use after a restart; an extension which requires a
  package which does not exist is not installed and nothing is changed;
  one with an error is installed, marked as failed at the next start, and
  the window gives the command which removes it.
- The build of strid gave a warning from setuptools: the folder with the
  pictures of the guide was not among the packages. It is now
  `strid.gui.guide.images`, in the same place when it is installed.
- Import with progress: a window with a bar tells which file is read and
  which recording is checked, and can be cancelled. It is shown at once
  for files above 5 MB and after a second for others. The status bar
  tells what was imported, and the import dialog writes "Reading and
  checking the file ..." while its preview is made.
- The buttons of File > Extensions have letters (Alt+I, Alt+F, Alt+R,
  Alt+C) and tips, as the rest of the program. Tried with real keys.
- Speed of large files was measured: a text file of 63 MB (12 channels,
  500 000 samples) is read in 0.9 s. An Excel file of 10 MB (60 000 rows)
  takes 5 s, nearly all of it in openpyxl. The search for the first row
  with data now stops there, and a table of only numbers is made in one
  step, which saves about half a second.
- A project with a recording of 24 channels and 1 000 000 samples, which
  was read with 32 bits, took 16 s to save. The arrays are now compressed
  at the fastest level: 4 s, and the file is 116 MB and not 104 MB. It is
  opened in 0.8 s, also by older versions.
- Times with a long recording were measured (24 channels, up to 1 000 000
  samples): all work in the window takes 1.5 s or less, SSI-cov 4 s,
  pLSCF 35 s and SSI-data 80 s for 300 000 samples, where the time is in
  LAPACK. The guide has them in "Long recordings", with what to do.
- Open of a project: a wait cursor and "Opening ..." in the status bar
  while the files with measurements are read, and then what was opened.
- The progress of an import was not seen: the window came at once only
  above 5 MB, and the long wait was before the import dialog, where the
  file was read three times for the preview and once more by OK. Now a
  window with a moving bar is shown while the file is read and checked
  for the preview (`strid.gui._busy.run_busy`, in a thread), at once
  above 1 MB. The preview reads the file at most three times and OK does
  not read it again, and the window of the import itself is drawn before
  the file is read.
- An Excel file of 0.8 MB took 1 s before the import dialog, without a
  bar: it is read ten times slower than other files of its size. The bar
  is now shown at once for Excel files above 0.1 MB (`_readers.is_slow`).

## Next

What is found by using the program.
