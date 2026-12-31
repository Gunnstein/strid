# Files with modes

strid reads and writes modes (natural frequency, damping ratio and mode
shape) as JSON or CSV, such that modes from other programs, e.g. a finite
element model, can be compared with identified modes. The files are plain
text and can be written by hand or by a few lines of code in any language.

```python
import strid

strid.save_modes("modes.json", modes, channels=["ch1", "ch2"])
modes, channels, names = strid.load_modes("modes.json")
```

In the user interface, *Mode shapes > Load modes to compare with* reads such
a file, and *Mode shapes > Save picked modes* writes one.

## JSON

```json
{
  "format": "strid-modes",
  "version": 1,
  "channels": ["ch1", "ch2", "ch3"],
  "modes": [
    {"name": "Mode 1", "frequency": 1.4358, "damping": 0.0196,
     "shape": [0.2807, 0.5466, 0.7613]},
    {"name": "Mode 2", "frequency": 4.1779, "damping": 0.0122,
     "shape": [[0.7613, 0.0006], [1.0, 0.0], [0.5466, -0.0005]]}
  ]
}
```

| Key | Content |
| --- | --- |
| `format` | Always `"strid-modes"` |
| `version` | Version of the format, now 1 |
| `channels` | Name of each component of the mode shapes. Optional, the channels are named `ch1`, `ch2`, ... without it. |
| `modes` | List of modes |
| `name` | Name of the mode. Optional. |
| `frequency` | Natural frequency in Hz |
| `damping` | Damping ratio as a fraction of critical damping, 0.02 is 2 %. Optional, 0 if it is not known. |
| `shape` | One number for each channel. A complex component is given as a pair of real and imaginary part. |

## CSV

One row for each mode, with the name, the natural frequency (Hz), the
damping ratio and then one column for each channel. The first row gives the
names of the channels.

```
name,frequency,damping,ch1,ch2,ch3
Mode 1,1.4358,0.0196,0.2807,0.5466,0.7613
Mode 2,4.1779,0.0122,0.7613+0.0006j,1.0,0.5466-0.0005j
```

- Complex components are written as in Python, `0.7613+0.0006j`.
- Lines which start with `#` are comments.
- The unit can be given in the header, as `frequency [Hz]`. With
  `damping [%]`, or `2 %` in a row, the damping is given in percent.
- Files with semicolon between the columns and comma as decimal sign, as
  written by a spreadsheet with European settings, are also read.

## Comparison in the user interface

The channels of the file are matched with the channels of the project by
name. With *Channels* in the Comparison panel another channel can be
chosen for each channel of the file, with a sign (for a sensor which
points the other way) and a scale (for another unit). Channels without a
partner are left out. The same is done from the console or a script by

```python
project.load_reference("fe_model.csv")
project.set_reference_channel("fe_model", "node 4 x", target="ch4", sign=-1)
result = project.compare("ssi", "fe_model")
result.mac      # MAC matrix, identified modes by reference modes
result.pairs    # Indices of the modes which fit best together
result.rows     # Table with the differences in frequency and damping
```
