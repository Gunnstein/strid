# The project file

A project of the user interface is saved as a `.strid` file. The file is a
zip archive with

- `project.json`: everything except the large arrays, as readable JSON,
- `arrays/<name>.npy`: the arrays, in the format of `numpy.save`.

There is no pickle in the file. The arrays are read with
`allow_pickle=False`, so a project file can not run code when it is opened.
The file can be opened by any zip program, and read without strid:

```python
import io, json, zipfile
import numpy as np

with zipfile.ZipFile("bridge.strid") as fp:
    project = json.loads(fp.read("project.json"))
    name = project["recordings"][0]["data"]
    data = np.load(io.BytesIO(fp.read("arrays/{0}.npy".format(name))))
```

With strid, use `strid.gui.Project.open(path)` and `project.save(path)`.

## project.json

| Key | Content |
| --- | --- |
| `format` | Always `"strid-project"` |
| `version` | Version of the format, now 1. A newer version of strid reads older versions. A file with a higher version than the program knows is refused with a message. |
| `strid_version`, `saved` | The version of strid which wrote the file, and when |
| `recordings` | List of recordings |
| `identifications` | List of identifications |
| `references` | Modes from other sources, for the comparison |
| `normalization` | How the mode shapes are scaled: `method` (`max`, `unit`, `real` or `dof`) and `channel` |
| `spatial_model` | The spatial model as written by `strid.spatial.SpatialModel.to_dict`, or null |
| `sensor_channels` | Name of the channel of each sensor of the spatial model, or null when they are in the same order |

### Recording

| Key | Content |
| --- | --- |
| `name`, `fs` | Name and sampling rate (Hz) of the raw data |
| `shape`, `checksum` | Number of channels and samples, and a checksum of the raw data |
| `embed` | True if the raw data is in the project file |
| `data` | Name of the array with the raw data (channels by samples), when `embed` is true |
| `source` | The file which the data was read from, with the options of the import (`path`, `relative_path` and `options`), or null. The data is read from this file again when `embed` is false. |
| `warnings` | Warnings from the import |
| `channels` | List with `name`, `unit`, `kind` (`output` or `input`), `reference`, `enabled`, `position` and `direction` (three numbers or null) for each channel |
| `steps` | The preprocessing steps in order, each with `kind`, `enabled` and the parameters of the kind |

### Identification

| Key | Content |
| --- | --- |
| `name`, `recording` | Names of the identification and its recording |
| `method` | `ssi-cov`, `ssi-data`, `csi`, `plscf-frf` or `plscf-psd` |
| `orders` | The model orders |
| `references` | Names of the reference channels, or null for those of the recording |
| `parameters` | Parameters of the method which differ from the defaults |
| `tolerances` | Limits of the stability criteria: `f`, `xi` and `mac` |
| `picked` | The picked modes: `name`, `order`, `eigenvalue` (real and imaginary part) and `eigenvector` (real and imaginary part of each component) |
| `result` | Null before the identification is run. Otherwise the names of the arrays `orders`, `eigenvalues` and `eigenvectors` with one row for each pole of all the model orders, the names of the `channels` of the mode shapes, the sampling rate `fs`, a `signature` of the data and settings which were used, the time `elapsed` and the `version` of strid. |

### Reference

`name`, `channels`, `names` of the modes, `source` file, `modes` (as in
[Files with modes](modes-format.md), always with complex shapes, and the
`eigenvalue`), `parts` (names of the identifications which the modes are
merged from, or null), and the
`mapping` with the `channel` of the project, `sign` and `scale` for each
channel of the reference.
