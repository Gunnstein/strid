# Guide to the user interface of strid

The user interface takes you from measured vibrations to natural
frequencies, damping ratios and mode shapes: import the data, prepare it,
identify with one of the methods of strid, pick the modes in a
stabilization diagram, look at the mode shapes and compare them with other
modes, e.g. from a finite element model.

- [Installation and start](#installation-and-start)
- [The window](#the-window)
- [1. Import data](#1-import-data)
- [2. Channels and preprocessing](#2-channels-and-preprocessing)
- [3. Identification](#3-identification)
- [4. Stabilization diagram and picking of modes](#4-stabilization-diagram-and-picking-of-modes)
- [5. Mode shapes](#5-mode-shapes)
- [6. Comparison with other modes](#6-comparison-with-other-modes)
- [7. Many recordings: the same modes over time](#7-many-recordings-the-same-modes-over-time)
- [8. Damping from a free decay](#8-damping-from-a-free-decay)
- [Project file, undo and recovery](#project-file-undo-and-recovery)
- [Report and exports](#report-and-exports)
- [The console and scripts](#the-console-and-scripts)
- [Extensions](#extensions)
- [Settings and log](#settings-and-log)
- [Does it give the same numbers as a script?](#does-it-give-the-same-numbers-as-a-script)

## Installation and start

```
pip install "strid[gui]"
strid-gui
```

`strid-gui bridge.strid` opens a project file, `strid-gui --help` and
`strid-gui --version` answer in the terminal, and `python -m strid.gui`
does the same as `strid-gui`. The plain `pip install strid` does not
install the packages of the user interface (PySide6, qtconsole, ipykernel
and openpyxl), and `import strid` never loads them.

To try the program without data of your own, choose *Help > Example data*.
It adds simulated accelerations of the five floors of a frame, with modes at
1.43, 4.18, 6.59, 8.47 and 9.66 Hz and damping ratios between 1.2 and 2 %,
a spatial model of the frame, and the exact modes to compare with in the
panel *Comparison*. The pictures of this guide are made with such data.
*Help > Example data with the load* adds the load on each floor as inputs
too, for the methods which use a measured load. Choose either again for
more recordings of the same frame, with another load
and noise, to try
[many recordings](#7-many-recordings-the-same-modes-over-time).

## The window

![The window with the data of a recording](images/data.png)

- **Project** to the left shows the recordings with their preprocessing
  steps, the identifications with their picked modes, and modes which are
  merged or read from files. Click on an item to show it, right click for
  what can be done with it.
- The panels **Data**, **Stabilization**, **Mode shapes**, **Comparison**,
  **Tracking**, **Console** and **Log** are tabs. Drag a tab to place the
  panel beside another, or outside the window. *View > Reset layout* puts them back.
- All figures are zoomed by the scroll wheel or by dragging, and a double
  click shows everything again. The value under the mouse is shown beside
  it. The buttons above a figure save it (PNG, SVG or PDF), save its
  numbers (CSV or Excel) and copy it to the clipboard.
- Slow work runs in the background, with progress and a cancel button at
  the bottom of the window. The window can be used while it runs.
- Everything you do in the menus is written as a command in the console,
  see [The console and scripts](#the-console-and-scripts).
- The program can be used with the keyboard alone:
  - Alt and the underlined letter opens a menu. F5 runs the identification
    which is shown.
  - Alt with P, D, S, M, C, T, X or L moves the keyboard to the panel
    Project, Data, Stabilization, Mode shapes, Comparison, Tracking, Console
    or Log.
  - In the project tree, Enter shows an item, F2 gives it a new name, Delete
    removes it, and the menu key opens its menu.
  - In the stabilization diagram, the arrows move between the poles, and
    Enter picks the pole or removes it. A ring shows the pole.
  - In the 3D view, the arrows turn the model and move it with Shift, plus
    and minus zoom, Home shows everything and Space plays.
  - In a dialog, Tab goes through the fields from the top, and Enter is OK.
- *Help > Guide* (F1) opens this guide in the browser. It is installed with
  the program, and needs no network.

## 1. Import data

*File > Import data* reads

| File | Content |
| --- | --- |
| Text, CSV (`.csv`, `.txt`, `.dat`) | Columns separated by comma, semicolon, tab or spaces, with decimal point or comma |
| NumPy (`.npy`, `.npz`) | An array with channels by samples, or samples by channels |
| MATLAB (`.mat`) | A matrix of the file, also inside a structure, or one array for each channel |
| Excel (`.xlsx`) | A sheet with one column for each channel |
| TDMS (`.tdms`) and HDF5 (`.h5`, `.hdf5`) | With the extension [strid-files](https://github.com/gunnstein/strid/tree/master/extensions/files), which is installed by itself |

![The import dialog](images/import.png)

A window with a moving bar tells that a file is read and checked, both
before the import dialog opens and when an option in it is changed. When
the file is imported, a window tells which file is read and which
recording is checked, with a bar and a button to cancel. The windows are
shown at once for files above 1 MB, for Excel files above 0.1 MB, and
for smaller files which take more than half a second. Afterwards, the line at the bottom of the program
tells what was imported.

The dialog shows the start of the file and a preview of what is read. The
layout of the file is detected, and can be changed: delimiter, decimal
mark, the row with the names, rows to skip, the sheet or the variable, and
if the channels are rows or columns.

- **Time column**: the number of the column with the time, counted from 1.
  It has seconds, or the date and time, e.g. `2024-05-01 12:00:00.02` or
  `01.05.2024 12:00:00,02`. The sampling rate is found from it, and a
  warning is given if the samples are not evenly spaced. Leave it empty and give the **sampling rate** when
  there is no time column. In the command and in scripts, the columns are
  counted from 0 as in Python: `time_column=0` is the first column.
- **Scale** multiplies all values, e.g. 9.81 for data in g. **Unit** is the
  unit after scaling. A unit in the names, as `a1 [m/s2]`, or in a row
  below the names, is found by itself.
- **Keep the data in the project file**: the measurements are saved inside
  the project. Otherwise the project remembers the file, and reads it again
  when it is opened.

Warnings are shown for missing values, uneven sampling, clipping (many
samples at the largest value), dead channels (no variation) and spikes
(single samples far from those around them). Text in a
cell is read as a missing value, and columns of text and an unfinished last
row are left out, also with a warning. Several
recordings can be imported in one project.

## 2. Channels and preprocessing

The table **Channels** of the Data panel has one row for each channel:

| Column | Meaning |
| --- | --- |
| On | Channels which are switched off are not used |
| Name, Unit | Shown in figures and tables |
| Kind | `output` for a measured response, `input` for a measured load |
| Ref. | Reference channels of the identification, see below |
| x, y, z | Position of the sensor |
| dx, dy, dz | Direction which the sensor measures |

Select rows to plot only those channels. Position and direction are only
needed to show mode shapes without a spatial model.

The tab **Preprocessing** holds an ordered list of steps, added by
*Data > Add preprocessing step*:

| Step | What it does |
| --- | --- |
| Detrend | Removes the mean value or a straight line |
| Remove spikes | Replaces single samples which are far from those around them by a straight line |
| Filter | Butterworth lowpass, highpass, bandpass or bandstop, zero phase by default |
| Decimate | Keeps every n-th sample, after an anti-aliasing filter |
| Resample | Changes the sampling rate to any value, with an anti-aliasing filter |
| Cut in time | Keeps a part of the recording |
| Scale | Multiplies all or some channels by a factor |
| Integrate, Differentiate | E.g. between acceleration and velocity |

A step can be changed (double click), switched off (the tick mark), moved
up or down, and removed (the Delete key). The raw data is never changed: the steps are
applied in order each time they are needed.

Remove spikes before a filter or a decimation, which spread them in time. One
large spike is enough to hide the modes from some methods. The force from a
hammer can look like a spike, so the dialog suggests the output channels
only when there are channels of the kind `input`.

The figure shows the data after the preprocessing as **time series**,
**PSD**, **singular values** of the PSD matrix or **spectrogram**. With
*Before and after*, the raw data is drawn in grey behind it. The singular
values show the modes of all the outputs in one curve, and close modes as
peaks in the second curve.

![Singular values of the PSD matrix](images/singular-values.png)

## 3. Identification

*Identification > New identification* defines an identification of a
recording. All the methods of strid are available:

| Method | Uses | strid |
| --- | --- | --- |
| Covariance driven SSI | Response | `CovarianceDrivenStochasticSID` |
| Data driven SSI | Response | `DataDrivenStochasticSID` |
| Combined deterministic-stochastic SSI | Load and response | `CombinedDeterministicStochasticSID` |
| pLSCF from FRF | Load and response | `PolyReferenceLSCF` |
| pLSCF from PSD | Response | `PolyReferenceLSCF.from_psd` |

![The identification dialog](images/identification.png)

- **Model orders**: the identification is done for each order from the
  first to the last. The order is the number of poles, each mode needs
  two, and noise needs more, so use several times the number of modes you
  expect.
- **Parameters of the method** are explained in the dialog, e.g. the number
  of block rows of the subspace methods.
- **Reference channels**: the outputs are correlated with the references.
  A few sensors which move in all of the modes are enough, and make the
  identification faster. All outputs are references when none is ticked.

With the covariance and data driven SSI, a dead sensor gets the value 0 in
the mode shapes when the mean is removed by a detrend. The other methods can not use a constant channel as input or
reference, and pLSCF from PSD can fail with two references which are equal. The
message tells which channel to switch off.

The methods which use the load need channels of the kind `input`. The
identification runs in the background (*Identification > Run*, F5).
Several identifications are kept in the project, e.g. with different
methods or settings, and an identification is marked as outdated when the
data or the settings were changed after it was run.

The program limits the threads of the linear algebra to half of the logical
processors, and at most 8. With one thread for each of them, an
identification can be a hundred times slower when another program is busy.
A number which you set yourself before the program starts is used instead,
e.g. in PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS = "4"; strid-gui
```

The limit works with numpy and scipy from PyPI (`pip install`). With other
builds, e.g. from conda, set the number yourself. A script is not limited,
so set it there too if an identification is slow. The last digits of a
result can differ between two numbers of threads.

### Long recordings

The program works with long recordings. These times are for 24 channels on
a laptop, and are only a guide:

| Work | Samples | Time |
|------|---------|------|
| Import of a numpy file | 1 000 000 | 2 s |
| A step of the preprocessing, undo | 1 000 000 | 0.5 to 1.5 s |
| Save of the project | 1 000 000 | 4 s |
| SSI-cov, orders 2 to 40 | 300 000 | 4 s |
| pLSCF from spectra, orders 2 to 40 | 300 000 | 35 s |
| SSI-data, orders 2 to 40 | 300 000 | 80 s |

If an identification is slow:

- **Decimate** the recording (*Data > Add preprocessing step*) when the rate is
  much higher than twice the highest frequency of interest. SSI-data
  takes a time which grows with the number of samples.
- Use **SSI-cov** first. Its time depends little on the length of the
  recording.
- Choose **reference channels**, and fewer model orders, e.g. every
  second one.

## 4. Stabilization diagram and picking of modes

![Stabilization diagram with picked modes](images/stabilization.png)

The diagram shows the poles of each model order against frequency. A
physical mode gives a column of stable poles, while the poles from noise
move around. The colour tells how stable a pole is compared with the
poles of the model order below:

| Colour | Meaning |
| --- | --- |
| Grey | New pole |
| Blue | Stable frequency |
| Yellow | Stable frequency and damping |
| Red | Stable frequency, damping and mode shape (MAC) |

- The limits **Stable within** f, ξ and MAC are changed above the diagram
  (in percent, typed with a decimal point or comma), and *Only stable*
  hides the other poles. The same criteria are
  implemented once, in `strid.stabdiag`, and are used by the diagram and in
  scripts.
- The curve behind the poles is the singular values of the PSD matrix, the
  trace of the PSD, or nothing.
- **Picked modes and PSD** as the curve behind the poles is a check of the
  modes you have picked. The black curve is the PSD which the picked modes
  can give, over the measured PSD in grey, and it is updated each time a
  mode is picked or removed.

  ![The PSD of three picked modes over the measured PSD](images/modal-psd.png)

  - A peak of the measurement which the black curve does not follow is a
    mode which is not picked, as the two peaks to the right in the figure.
  - A black peak which is narrower or wider than the measured one has
    another damping ratio than the measurement.
  - The legend tells how much of the correlations of the channels the
    picked modes explain. A mode which does not raise the number is
    probably not a mode of the structure.

  Only how much each mode is excited is fitted to the measurement; the
  frequencies, damping ratios and mode shapes are those of the picked
  modes. The check is therefore a kind one: it shows if the modes can
  explain the measurement. The calculation is
  `strid.find_modal_correlation_matrix`.
- Hold the mouse over a pole to see its frequency, damping and model
  order. **Click on a pole to pick it**, and click on a picked pole to
  remove it.

**Suggest** (above the table, or *Identification > Suggest modes*) groups
the stable poles with similar frequencies and mode shapes, and lists the
groups which have poles in many of the model orders. Remove the tick of
the suggestions you do not want, the others are picked. The suggestions
are a help, not an answer: look at them in the diagram.

![Suggestions of modes](images/suggest.png)

The table **Picked modes** shows the name, natural frequency f, damping
ratio ξ, modal phase collinearity MPC, mean phase MP and mean phase
deviation MPD of each picked mode. The mean phase is given for the shape
with a real largest component, between -90° and 90°. **ξ range** is the lowest and highest
damping ratio of the same mode among the stable poles of all model orders;
hold the mouse over it to see how many orders have the mode, and the range
of the frequency. A wide range shows that the damping is uncertain. A narrow
one does not prove the opposite, since all orders use the same data: compare
several recordings, see
[Many recordings](#7-many-recordings-the-same-modes-over-time).

A real mode shape has MPC 100 % and MPD 0°. Double click on a name to change it. The buttons above the table remove
the selected modes and save the table as CSV or Excel.

## 5. Mode shapes

![Mode shape with complexity plot, table and animation](images/mode-shapes.png)

The panel **Mode shapes** shows one picked mode, or a mode which is read from
a file to compare with:

- The **complexity plot** shows the components of the mode shape in the
  complex plane. The components of a real mode lie on one line. The bars
  show the real and imaginary part of each channel.
- **Scale** chooses how the mode shapes are scaled in tables, files and
  figures: the largest component is 1, the length is 1, the length is 1
  and rotated to be as real as possible, or a chosen channel is 1.
- The table has amplitude, phase, real and imaginary part of each
  channel, and can be saved as CSV or Excel.
- Hold the mouse over a point or a bar of the figure to see its channel.
  A click on it, or on a row of the table, marks the sensor of the channel
  in the 3D view.

To the right, the mode shape is **animated in 3D**. Drag to turn, drag
with the right button to move, scroll to zoom. The amplitude and the
direction of view are chosen above, and the animation is saved as a GIF by
*Mode shapes > Save animation*.

The geometry comes from a spatial model, an existing
`strid.spatial.SpatialModel` (the user interface does not build or edit
spatial models):

- *Mode shapes > Load spatial model* reads a JSON file written by
  `SpatialModel.save`. A pickle file can also be read, after a warning:
  **a pickle can run any code when it is opened**, so open only files you
  made yourself. *Save spatial model as JSON* converts it to the safe
  format.
- *Use spatial model from the console* takes a variable of the console.
- *Channels of the sensors* tells which channel each sensor of the model
  measures, when the order is not the same. Another program which writes
  the JSON file can add the names as the list `"channels"`, one for each
  sensor.

Names of sensors which have no room are left out, zoom in to see them.

Without a spatial model, the sensors are shown as arrows at the positions
and in the directions given in the table of channels. Each point moves
with the mode shape, sensors at the same place move one common point, and
a line shows how far the point has moved. Everything else works without a
spatial model.

```python
# In a script: make the JSON file of a spatial model
model = strid.spatial.SpatialModel(mesh, sensors, constraints)
model.save("bridge_model.json")
```

A model in a finite element program can also give the geometry. Its
stiffness matrix then gives the shape between the sensors: the other
degrees of freedom move as they do when only the sensors are moved, with no
other loads. Each of them is one constraint. This is the static expansion,
which is good for the modes with a shape that the sensors can describe.

```python
import numpy as np
from strid.spatial import (
    LinearConstraint, LineElement, Mesh, Node, SpatialModel)

# From the finite element program: positions of the nodes, the elements, the
# degrees of freedom which are not fixed as (node, axis), and the stiffness
positions = [[0., 0., 3.*i] for i in range(6)]
elements = [(i, i+1) for i in range(5)]
free = [(i, 0) for i in range(1, 6)]
K = 1e6*(np.diag([2., 2., 2., 2., 1.])
         - np.diag(np.ones(4), 1) - np.diag(np.ones(4), -1))

sensors = [(2, 0), (5, 0)]
s = [free.index(x) for x in sensors]
r = [i for i in range(len(free)) if i not in s]
T = -np.linalg.solve(K[np.ix_(r, r)], K[np.ix_(r, s)])

nodes = [Node(x) for x in positions]
dofs = {(i, axis): node.dofs[axis]
        for i, node in enumerate(nodes) for axis in range(3)}
measured = [dofs[x] for x in sensors]
constraints = [LinearConstraint([dofs[free[i]]] + measured, [-1.] + list(row))
               for i, row in zip(r, T)]
constraints += [LinearConstraint([dof], [1.])
                for x, dof in dofs.items() if x not in free]
mesh = Mesh(nodes=nodes, elements=[
    LineElement(nodes[i], nodes[j]) for i, j in elements])
model = SpatialModel(mesh, measured, constraints)
model.check_consistency()
model.save("bridge.json")
```

## 6. Comparison with other modes

![MAC matrix, paired modes and the two shapes together](images/comparison.png)

*Mode shapes > Load modes to compare with* reads modes from a JSON or CSV
file, see [Files with modes](modes-format.md). The picked modes of another
identification can also be chosen, e.g. to compare two methods.

- The **MAC matrix** has one row for each picked mode and one column for
  each mode of the reference. The modes which fit best are paired, and
  marked by frames.
- The table **Paired modes** shows the differences in frequency (in percent
  of the reference) and damping (in percentage points), and the MAC.
- The numbers of the MAC matrix are written when the cells are wide
  enough for them. Hold the mouse over a cell to see its value, and click
  on a cell to select the pair of its mode in the table.
- Select a row to see the two mode shapes together on the spatial model.
- **Channels** matches the channels of the file with those of the project.
  They are matched by name to begin with. Choose another channel, the sign
  −1 for a sensor which points the other way, or a scale for another unit.
  Channels without a partner are left out of the comparison.

*Mode shapes > Save picked modes* writes the picked modes in the same
format, which `strid.load_modes` reads.

## 7. Many recordings: the same modes over time

A structure is often measured many times, e.g. each day or at different
temperatures. Import all the recordings to one project: choose several files
in *File > Import data*, or drop them on the window. They are read in the
same way, and sorted by the numbers in their names. Change the channels and
the preprocessing of one of them, and use them for the others by *Data >
Copy channels to all recordings* and *Copy steps to all recordings*. Then:

1. Make an identification of one of the recordings, and pick its modes.
2. **Copy to all recordings** (the panel *Tracking*, the menu
   *Identification*, or a right click on the identification) makes an
   identification with the same method, model orders, parameters and
   stability criteria for each of the other recordings.
3. *Identification > Run all outdated* runs them in the background, three at
   a time.
4. **Pick the same modes** looks for each picked mode in the other
   identifications. The stable pole with the most similar mode shape is
   picked, if its MAC is above 0.8 and its frequency is within 10 %, and
   it gets the name of the mode. When several poles are similar, the closest
   frequency counts too, after the change which is common for the modes is
   removed. This only tells the modes apart, and does not hide that one
   mode changes. A mode which is not found is left out, so look at the count
   in the table.

The panel **Tracking** follows the modes with the same names through the
identifications, in the order of the project. It shows the frequency, its
change from the first identification, the damping ratio, or the MAC with
the first mode shape. The table gives the mean and the spread of each
mode, and *Values* saves every mode of every identification as CSV. Hold
the mouse over a point to see its mode and identification, and click on
it to select the mode in the table.

![The modes of six recordings](images/tracking.png)

The same from the console or a script:

```python
project.load_recordings("C:/bridge/*.csv", time_column=0)
project.add_step("day 1", "detrend")
project.copy_steps("day 1")           # And project.copy_channels("day 1")
project.copy_identification("ssi")
for name in project.identifications:
    project.run(name)                 # or gui.run() in the window
project.pick_same("ssi", min_mac=0.8, max_difference=0.1)
tracking = project.track_modes()
tracking.modes, tracking.f, tracking.xi
```

### When the sensors are moved between the recordings

With few sensors, a structure is often measured in several parts: some
sensors stay in the same place (the references), and the others are moved
between the recordings. The mode shapes of the parts are merged into one:

1. Import each recording. Give a sensor which stays **the same name** in all
   of the recordings, and give each new position **a name of its own**. The
   default names `ch1`, `ch2`, ... must be changed.
2. Identify each recording and pick the same modes with the same names, as
   above. *Pick the same modes* compares the mode shapes at the sensors
   which stayed.

   ![Merge recordings](images/merge.png)

3. *Mode shapes > Merge recordings with moved sensors* scales the parts such
   that they agree at the sensors they share, by least squares. The
   frequency and the damping ratio are the mean values.

The result is chosen in the panels *Mode shapes* and *Comparison* like the
modes of an identification, and it is a part of the report and the script.
Compare a part with the merged modes to see how well it fits: a MAC well
below 1 means that the part does not agree at the references. The merged
modes are not changed when other modes are picked, but *Mode shapes* and the
report tell when they are out of date. Merge again to update them.

Use three or more references, and rather five when there are many modes, in
places where all of the modes move. A part
can not be scaled when its references are at nodes of a mode, and modes
which look the same at the references are easily mixed up. There is a warning
when the frequencies of a mode are too different in the parts. A mix-up of
two modes with close frequencies is not found, so look at the merged shapes.
The method is tried with a real measurement, see
[Verification](verification.md#merged-mode-shapes-of-the-hell-bridge).

```python
project.merge_modes("All spans", ["part 1", "part 2", "part 3"])
strid.merge_modes(modes, channels)    # The same without a project
```

## 8. Damping from a free decay

When the loading stops, e.g. after a release, an impact or when a shaker
is switched off, the structure vibrates freely and the amplitude of each
mode decays as exp(−ξ ωₙ t). *Data > Damping from free decay* fits this
curve to the envelope of a channel:

- Zoom in on the decay in the time series first, the dialog starts with
  the part which is shown and the channel which is selected.
- If the decay has several modes, give a frequency band around one of
  them. The band should be several times wider than the peak of the mode
  in the spectrum, since a narrow filter has a decay of its own.
- The decay is used until the envelope is below 10 % of its largest
  value, where it usually disappears in the noise.

![Damping from a free decay](images/decay.png)

The method is meant for lightly damped modes (below about 10 %), and it
gives the damping at the amplitudes of the decay, which may differ from
the damping at ambient vibrations. *Write to console* runs the command,
where the result can be used further:

```python
decay = project.find_decay("release", "ch5", start=20.5, stop=45.,
                           band=(0.8, 2.2))
decay.f, decay.xi
```

The calculation is `strid.find_free_decay(y, fs, band)`.

## Project file, undo and recovery

- *File > Save* writes the project to a `.strid` file: the recordings with
  channels and preprocessing, the identifications with all their poles,
  the picked modes, the spatial model and the references. The format is
  open and versioned, see [The project file](project-format.md), and holds
  no pickle. Recent files are in *File > Open recent*.
- **Undo and redo** (*Edit*, Ctrl+Z and Ctrl+Y, or Ctrl+Shift+Z on Linux
  and macOS) cover everything which changes the project, and the menu
  names the step.
- The title of the window is marked when there are changes which are not
  saved, and the program asks before they are lost.
- **Recovery**: a copy of a project with changes is saved every second
  minute. If the program stops without warning, the copy is offered the
  next time the program starts.

## Report and exports

- *File > Save report* writes a report as one HTML file (the figures are
  inside the file) or as PDF: the data and the preprocessing, each
  identification with its stabilization diagram, the tables of modes and
  mode shapes (complex mode shapes as amplitude and phase angle), the mode
  shapes on the spatial model, the comparisons, the
  modes from recording to recording, and the version of strid. With more
  than five recordings, you choose to describe all of them or only the one
  which is shown. The others are then listed in a table.
- *File > Save session as script* writes a plain Python script which
  repeats the preprocessing, the identifications and the picking with
  numpy, scipy and strid only, and the raw data beside it. The script gives
  exactly the same modes as the project.
- Tables are saved as CSV or Excel files, figures as PNG, SVG or PDF, animations as GIF,
  and the picked modes as JSON or CSV. The button *Values* above a figure
  saves the numbers of the figure as CSV or Excel. Choose Excel when the
  computer has a decimal comma: the CSV files have a decimal point.

## The console and scripts

![The console with the commands of the menus](images/console.png)

The variable `project` of the console is what the window shows. The menus
and dialogs do nothing by themselves: they write commands as
`project.add_step("frame", "detrend")` to the console, where you can read
them, repeat them and use them in your own scripts. In the console,

| Variable | Content |
| --- | --- |
| `project` | The project, a `strid.gui.Project` |
| `gui` | The window: `gui.run(name)` runs an identification in the background, `gui.wait()` waits for it, `gui.show(name)` shows an item |
| `strid`, `np` | The packages |

`help(project)` lists what a project can do. A script can be run in the
console by *File > Open*, and the same commands work without the window:

```python
from strid.gui import Project

project = Project()
project.load_recording("bridge.csv", time_column=0)   # Time in the first column
project.add_step("bridge", "detrend")
project.add_step("bridge", "decimate", factor=2)
project.add_identification("ssi", "bridge", method="ssi-cov",
                           orders=range(2, 81, 2), block_rows=30)
project.run("ssi")
project.pick("ssi", order=60, f=2.31)   # The pole closest to 2.31 Hz
for mode in project.identifications["ssi"].picked:
    print(mode.name, mode.f, mode.xi)
project.save_modes("ssi", "bridge_modes.json")
project.save_report("bridge.html")
project.save("bridge.strid")

project = Project.open("bridge.strid")   # Later
```

## Extensions

An extension is a package of its own which adds to the program, such as
[strid-files](https://github.com/gunnstein/strid/tree/master/extensions/files)
for TDMS and HDF5 files. *File > Extensions* shows those which are
installed, and installs others from a folder.

![The window with the extensions](images/extensions.png)

- Select an extension and press *Install*, or press *From a folder* and
  choose the folder with the extension. It can also be a folder with many
  of them, such as the unpacked zip file of the repository of strid.
- The program shows what is installed and from where, and asks before it
  starts. An extension is a program which can do everything you can do on
  the computer, so only install one from somebody you trust.
- It is installed by pip, or by uv, in the console, where the output is
  shown. The other packages are kept as they are, and packages which are
  missing are downloaded.
- The extension is used after *Restart strid*.
- An extension which fails when the program starts is marked in the list,
  with the reason. `strid-gui --no-extensions` starts the program without
  the extensions, if one of them stops it.

The extensions can also be installed by pip in a terminal, see the
description of each.

### Write an extension

Another package can add its own menu entries and panels. It names a
function in the entry point group `strid.gui.extensions`, and the function
is called with the main window when the program starts:

```toml
# pyproject.toml of the other package
[project.entry-points."strid.gui.extensions"]
my_tools = "my_package.gui:setup"
```

```python
# my_package/gui.py
def remove_means(project):
    for name in project.recordings:
        project.add_step(name, "detrend", type="constant")


def setup(window):
    window.shell.user_ns["remove_means"] = remove_means
    window.add_action("Tools", "Remove the mean of all recordings",
                      lambda: window.run_command("remove_means(project)"))
```

`window.add_action(menu, text, function)` adds an entry to a menu, and
makes the menu if it does not exist. `window.add_panel(title, widget)`
adds a Qt widget as a tab beside the others. Let the entries run code by
`window.run_command`, as the menus of the program do: the command is then
shown in the console, and it can be undone. An extension which fails is
written to the log, and the program starts without it.

An extension can also add a file format to *File > Import data* and
`read_file`, when the measurements of the file are arrays with names:

```python
# my_package/gui.py
import numpy as np
from strid.gui import ReadError, add_file_format


def find_variables(path):
    """The arrays of the file, by name"""
    try:
        y = np.loadtxt(path, skiprows=4)
    except ValueError as error:
        raise ReadError("Not a file from our logger") from error
    return {"north [m/s2]": y[:, 0], "south [m/s2]": y[:, 1], "fs": 200.}


def setup(window):
    add_file_format("logger", [".lg1"], find_variables)
```

The arrays are chosen in the import dialog as the variables of a MATLAB
file. A value named `fs` is the sampling rate (`deck.fs` for the arrays
of a group, such as `deck.north`), an array named `t` or
`time` is the time, and the unit is read from a name such as
`north [m/s2]`. The extension
[strid-files](https://github.com/gunnstein/strid/tree/master/extensions/files) reads TDMS and HDF5 files
in this way.

## Settings and log

*File > Settings* holds the default values which are kept between the
sessions: how data is imported, the spectra, the defaults of a new
identification, the limits of the stability, the recovery and the level of
the log. The settings never change the result of a project which exists.
The layout of the window and the recent files are also remembered.

The panel **Log** and the log file (*File > Show log file*) tell what was
run, with parameters, time used and errors. The program uses the standard
`logging` of Python, with loggers named `strid.gui`.

## Does it give the same numbers as a script?

Yes. The calculations are done by the functions of strid, and the tests
compare all five methods with plain scripts. `docs/gui/scripts/verify.py` repeats
the shear frame of `example.py` and the Hell bridge notebooks through the
project of the user interface, and requires the poles of all model orders
to be equal to those of a plain script, see
[Verification](verification.md).
