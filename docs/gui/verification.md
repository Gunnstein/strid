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

`docs/gui/scripts/verify.py` repeats two known analyses through the project of the
user interface and as a plain script:

```
python docs/gui/scripts/verify.py examples/02-hell-bridge/results/MVS_P2_UDS_NM_Z_01.npz
```

The file is the recording with random loading of the railway bridge at
Hell, which `helpers.load_recording("MVS_P2_UDS_NM_Z_01")` of the
notebooks downloads from Zenodo. Without the argument, only the shear
frame is checked.

```
strid 0.8.0
Shear frame of example.py
  Covariance driven SSI             39 orders, largest difference of the poles 0.0e+00,  5 modes picked, equal, 0.1 s
    Mode 1: 1.436 Hz, exact 1.433 Hz, damping 1.96 %
    Mode 2: 4.179 Hz, exact 4.182 Hz, damping 1.27 %
    Mode 3: 6.593 Hz, exact 6.592 Hz, damping 1.52 %
    Mode 4: 8.452 Hz, exact 8.468 Hz, damping 1.90 %
    Mode 5: 9.654 Hz, exact 9.658 Hz, damping 1.95 %
The session as a script            equal
Hell bridge, random loading: 35 channels, 860 s at 50 Hz
  Preprocessing                    largest difference 0.0e+00
  Covariance driven SSI             76 orders, largest difference of the poles 0.0e+00, 17 modes picked, equal, 4.1 s
  Data driven SSI                   76 orders, largest difference of the poles 0.0e+00, 18 modes picked, equal, 18.5 s
  pLSCF from PSD                    24 orders, largest difference of the poles 0.0e+00, 16 modes picked, equal, 6.6 s
  Modes of covariance driven SSI [Hz]: 3.12, 6.85, 7.25, 7.38, 8.63, 9.40, 9.65, 12.22, 12.81, 14.20, 14.69, 17.28, 18.27, 20.84, 23.37, 23.95, 24.42
The session as a script            equal
All equal
```

The poles are equal to the last digit, since the same functions are
called with the same data. The modes are picked without a user, in the
same way as `helpers.pick_stable_modes` of the notebooks, and are the
modes of the notebook `01-stochastic-subspace-identification`. The time is
that of the identification through the user interface, on a laptop.

## Merged mode shapes of the Hell bridge

`docs/gui/scripts/verify_merge.py` tries the merging of recordings with moved
sensors on the same recording. It is divided in three parts in time, and
each part gets some reference channels and a third of the others, chosen at
random. The merged mode shapes are compared with those from all of the
channels and the whole recording. The modes with a MAC below .8 are listed,
and those which the program warns about, with the MAC in brackets:

```
17 modes from 35 channels and 860 s
All channels, a third of time  17 modes, median MAC 0.987, 17 above .9
2 references, 13 sensors       16 modes, median MAC 0.942, 12 above .9, below .8: 10 (0.31), 11 (0.69), 15 (0.66), 17 (0.59), warning: 7 (0.91), 10 (0.31), 17 (0.59)
3 references, 14 sensors       16 modes, median MAC 0.981, 15 above .9, below .8: none, warning: 14 (0.89)
3 references, 14 sensors       17 modes, median MAC 0.968, 12 above .9, below .8: 11 (0.64), 14 (0.79), 15 (0.71), 17 (0.23), warning: 17 (0.23)
4 references, 15 sensors       14 modes, median MAC 0.978, 11 above .9, below .8: 15 (0.22), 17 (0.58), warning: 15 (0.22)
5 references, 15 sensors       15 modes, median MAC 0.978, 14 above .9, below .8: none, warning: none
5 references, 15 sensors       15 modes, median MAC 0.981, 14 above .9, below .8: none, warning: none
8 references, 17 sensors       16 modes, median MAC 0.975, 15 above .9, below .8: 11 (0.80), warning: none
```

The merged shapes are about as good as those from all the channels in the
same short time, where the references tell the modes apart. With few
references some modes are mixed up, mostly those with high frequencies, and
the warning finds only a part of them. This is an easy case, since the parts
were measured with the same sensors, one after the other.

## By hand

The pictures of the [guide](guide.md) are made by `docs/gui/scripts/make_images.py`,
which drives the real window: the import dialog reads a CSV file, the
modes are picked by mouse clicks in the stabilization diagram, and the
picked frequencies are those of `example.py`.
