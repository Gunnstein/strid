# strid-files

TDMS and HDF5 files in the user interface of
[strid](https://github.com/gunnstein/strid). It is an extension: a package
of its own, which `strid-gui` finds when it starts. The packages which read
the files, npTDMS and h5py, are installed with it and not with strid.

## Install

In the same Python environment as `strid[gui]`:

```
pip install "strid-files @ git+https://github.com/gunnstein/strid#subdirectory=extensions/files"
```

This needs a version of Python which h5py has wheels for, which is not
always the newest one.

*File > Import data* then also shows `.tdms`, `.h5`, `.hdf5`, `.hdf` and
`.he5` files, and the import dialog works as for a MATLAB file: choose the
variable or let it be detected, and give the sampling rate if it is not
found in the file.

## What is read

| File | Channels | Sampling rate | Unit |
| --- | --- | --- | --- |
| TDMS | Each channel with numbers, named `group.channel` | The property `wf_increment`, if the channels of the group have the same one | The property `unit_string` |
| HDF5 | One dataset with all the channels, or one dataset for each channel, named `group.dataset` | An attribute or a single value named `fs`, `sampling_rate`, `sample_rate` or `dt`, as a number or as text such as `100 Hz` or `10 ms` | The attribute `unit` or `units` of a dataset |

With one dataset or TDMS channel for each channel of the measurement, all
those of the same length are read, and one named `t` or `time` is the time.
Text, and datasets with more than two axes, are left out. A TDMS channel
with date and time is read as seconds, and can be the time.

A file can have groups with different sampling rates. The rate of the
group of the chosen variable is then used: the property of its channels in
a TDMS file, and an attribute or value of the group, or an attribute of a
dataset in it, in an HDF5 file.

The whole file is read into memory.

## In a script

```python
import strid_files  # Adds the formats
from strid.gui import Project, read_file

data = read_file("bridge.tdms")
print(data.fs, data.names, data.data.shape)

project = Project()
project.load_recording("bridge.h5", variable="deck.acc", fs=200.)
```

`strid_files.find_tdms_variables(path)` and
`strid_files.find_hdf5_variables(path)` return the arrays of a file by
name.

## Tests

```
python -m unittest discover -s extensions/files -t extensions/files
```
