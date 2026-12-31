# Verification

The user interface does not calculate anything by itself: the
preprocessing is done by scipy, and the identification, the stability
criteria and the mode shape indicators by the functions of strid. This is
checked in three ways.

## Tests

`python -m unittest discover` runs, among others,

- each of the five identification methods through `strid.gui.Project` and
  as a plain strid script, where the poles of all the model orders must be
  exactly equal (`TestMethods`),
- each kind of preprocessing step against the same operation written with
  scipy (`TestPreprocess`),
- the session saved as a script, which is run and must give exactly the
  same picked modes and mode shapes as the project, for all the methods
  and a long list of preprocessing steps (`TestScript`),
- the window without a screen, with real mouse events for the picking of
  modes (`test_gui_window.py`).

## The shear frame of example.py and the Hell bridge

`docs/gui/verify.py` repeats two known analyses through the project of the
user interface and as a plain script:

```
python docs/gui/verify.py examples/02-hell-bridge/results/MVS_P2_UDS_NM_Z_01.npz
```

The file is the recording with random loading of the railway bridge at
Hell, which `helpers.load_recording("MVS_P2_UDS_NM_Z_01")` of the
notebooks downloads from Zenodo. Without the argument, only the shear
frame is checked.

```
strid 0.8.0
Shear frame of example.py
  Covariance driven SSI             39 orders, largest difference of the poles 0.0e+00,  5 modes picked, equal, 0.5 s
    Mode 1: 1.436 Hz, exact 1.433 Hz, damping 1.96 %
    Mode 2: 4.179 Hz, exact 4.182 Hz, damping 1.27 %
    Mode 3: 6.593 Hz, exact 6.592 Hz, damping 1.52 %
    Mode 4: 8.452 Hz, exact 8.468 Hz, damping 1.90 %
    Mode 5: 9.654 Hz, exact 9.658 Hz, damping 1.95 %
The session as a script            equal
Hell bridge, random loading: 35 channels, 860 s at 50 Hz
  Preprocessing                    largest difference 0.0e+00
  Covariance driven SSI             76 orders, largest difference of the poles 0.0e+00, 17 modes picked, equal, 13.4 s
  Data driven SSI                   76 orders, largest difference of the poles 0.0e+00, 18 modes picked, equal, 308.7 s
  pLSCF from PSD                    24 orders, largest difference of the poles 0.0e+00, 16 modes picked, equal, 28.9 s
  Modes of covariance driven SSI [Hz]: 3.12, 6.85, 7.25, 7.38, 8.63, 9.40, 9.65, 12.22, 12.81, 14.20, 14.69, 17.28, 18.27, 20.84, 23.37, 23.95, 24.42
The session as a script            equal
All equal
```

The poles are equal to the last digit, since the same functions are
called with the same data. The modes are picked without a user, in the
same way as `helpers.pick_stable_modes` of the notebooks, and are the
modes of the notebook `01-stochastic-subspace-identification`. The time is
that of the identification through the user interface, on a laptop.

## By hand

The pictures of the [guide](guide.md) are made by `docs/gui/make_images.py`,
which drives the real window: the import dialog reads a CSV file, the
modes are picked by mouse clicks in the stabilization diagram, and the
picked frequencies are those of `example.py`.
