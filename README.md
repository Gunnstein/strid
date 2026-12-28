<a href="https://github.com/gunnstein/strid/"><img src="https://raw.githubusercontent.com/gunnstein/strid/master/docs/logo/strid_logo.svg" width="320" alt="strid"></a>

# strid

[![PyPI](https://img.shields.io/pypi/v/strid.svg)](https://pypi.org/project/strid/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6540517.svg)](https://doi.org/10.5281/zenodo.6540517)

Python package for system identification of linear time-invariant systems.
The package requires Python 3.11 or later, `numpy`, `scipy` and `matplotlib`.

The package is written from a structural engineering perspective, where the
typical use is to identify the natural frequencies, damping ratios and mode
shapes of a structure from vibration measurements. The identification methods
apply to linear time-invariant systems in general, and may also be used in
other domains.

## Features

- Output-only (stochastic) subspace identification, covariance driven and
  data driven (`CovarianceDrivenStochasticSID`, `DataDrivenStochasticSID`).
- Combined deterministic-stochastic subspace identification, for measured
  input and output (`CombinedDeterministicStochasticSID`).
- Frequency domain identification with the poly-reference least squares
  complex frequency (pLSCF) estimator, from FRF or positive lag PSD matrices
  (`PolyReferenceLSCF`).
- Stabilization diagrams where the physical modes are picked with the mouse
  (`StabilizationDiagram`).
- Modal properties and mode shape indicators: MAC, modal phase collinearity,
  mean phase and mean phase deviation (`Mode`, `modal_assurance_criterion`,
  ...).
- Spatial models of structures, which expand an identified mode shape to a 3D
  mesh, and plots and animations of the mode shapes with matplotlib
  (`strid.spatial`).

The animation below shows the first horizontal bending mode of the railway
bridge at Hell, identified and animated by `strid` alone:

![First horizontal bending mode of the railway bridge at Hell](https://raw.githubusercontent.com/gunnstein/strid/master/hell.gif)

## Installation

Install from the Python Package Index,

```
pip install strid
```

To pick modes with the mouse in the stabilization diagram in Jupyter
notebooks, install the optional `jupyter` dependencies as well:

```
pip install "strid[jupyter]"
```

and put `%matplotlib widget` at the top of the notebook. Jupyter itself is not
included.

Install the latest development version from GitHub with:

```
pip install git+https://github.com/gunnstein/strid.git
```

## Usage

The code below identifies the modes of a structure from measured
accelerations `y`, an array with one row per sensor, sampled at `fs` Hz.

```python
import strid

ssi = strid.CovarianceDrivenStochasticSID(y, fs)

# The model order is usually not known. Overestimate it, and identify the
# modes for a range of model orders.
modes = {}
for order in range(2, 41):
    A, C, G, R0 = ssi.perform(order, 20)  # 20 block rows
    modes[order] = strid.Mode.find_modes_from_ss(A, C, fs)

# Pick the physical modes with the mouse in the stabilization diagram
stabdiag = strid.StabilizationDiagram()
stabdiag.plot(modes)
stabdiag.figure.show()

# After picking, the modes are available from the diagram
for mode in stabdiag.picked_modes:
    print(mode.f, mode.xi, mode.v)  # frequency [Hz], damping ratio, mode shape
```

If the input `u` is also measured, use the combined method instead:

```python
csid = strid.CombinedDeterministicStochasticSID(u, y, fs)
A, C = csid.perform(order, 20)
A, B, C, D = csid.perform(order, 20, estimate_B_and_D=True)
```

### Example

The example ([example.py](https://github.com/gunnstein/strid/blob/master/example.py))
simulates noisy measurements of a five storey shear frame under random
loading, identifies the modes from the measured accelerations and compares
them with the exact solution, see the figure below. It is a good place to
start to get into the use of the package.

[![Identification example](https://raw.githubusercontent.com/gunnstein/strid/master/example.png)](https://github.com/gunnstein/strid/blob/master/example.py)

Additional examples are found in the [examples folder](https://github.com/gunnstein/strid/tree/master/examples): Jupyter notebooks on each of the identification methods, spatial models and visualization of mode shapes. Start with the first notebook in each folder, which creates the data and lists the additional packages that are needed:

- [01-shear-frame](https://github.com/gunnstein/strid/blob/master/examples/01-shear-frame/00-generating-data.ipynb): simulated measurements of a shear frame, where the results are compared with the exact solution.
- [02-hell-bridge](https://github.com/gunnstein/strid/blob/master/examples/02-hell-bridge/00-measured-data.ipynb): measurements of the railway bridge at Hell, excited by a shaker with random noise and sine sweeps.

## Support

Please [open an issue](https://github.com/gunnstein/strid/issues/new)
for support.

## Contributing

Please contribute using [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow).
Create a branch, add commits, and
[open a pull request](https://github.com/gunnstein/strid/compare/).

Run the tests from the repository root with

```
python -m unittest discover
```

## Citation

If you use strid in your work, please cite it as:

```bibtex
@software{froseth_strid,
  author    = {Fr{\o}seth, Gunnstein T.},
  title     = {strid: System identification of linear time-invariant systems in Python},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.6540517},
  url       = {https://doi.org/10.5281/zenodo.6540517}
}
```

This DOI covers all versions. To cite the exact version you used, take its
DOI from the [Zenodo page](https://doi.org/10.5281/zenodo.6540517).

strid also benefits from the work of its
[contributors](https://github.com/gunnstein/strid/graphs/contributors).

## License

strid is released under the [ISC license](LICENSE).
