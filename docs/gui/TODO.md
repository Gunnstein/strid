# To do

Features which strid does not have, and which are common in programs for
system identification. Listed on 1 January 2027.

## Larger, in the order they are to be done

1. **FDD and EFDD.** Pick peaks in the singular values of the PSD matrix;
   the mode shape is the singular vector and the damping comes from the
   correlation function of the peak. Started in `strid/_fdd.py`, not
   finished and not in the user interface.
   - What it gives: no better numbers than SSI, and its damping is too
     high unless the segments are long. It gives a mode from a peak without
     a model order, a second method to check the SSI modes against, and the
     method which most engineers know by name.
2. **Uncertainty of frequency, damping and mode shape.** Put off on
   1 January 2027.
   - The method (Reynders, Pintelon and De Roeck 2008; made fast by Döhler
     and Mevel 2013): the recording is split into some tens of blocks, the
     scatter of their correlations gives the uncertainty of the correlation
     matrix, and this is carried through each step of covariance driven SSI
     by first order sensitivities.
   - Core: a new, optional path in covariance driven SSI which returns the
     standard deviations with the modes, some hundred lines of linear
     algebra. Nothing which exists is changed. Data driven SSI needs its
     own derivation.
   - Tests: the standard deviations must be compared with the scatter from
     many simulated recordings of a known frame.
   - User interface: error bars in the stabilization diagram, ± columns in
     the table of picked modes, the report and the exports, and a stability
     criterion on the relative uncertainty, which removes most noise poles.
   - It makes an identification slower and uses more memory, so it should
     be a choice which is off by default.
   - Proposed design in core, not built:
     - `CovarianceDrivenStochasticSID.find_covariance(block_rows,
       num_blocks=50)`: the covariance of the correlation (block Toeplitz)
       matrix from the blocks of the recording, in a factored form. Found
       once and used for all model orders.
     - `CovarianceDrivenStochasticSID.perform_with_uncertainty(order,
       block_rows, covariance)`: as `perform`, and also the covariance of
       the elements of `A` and `C`.
     - `Mode.find_modes_from_ss(A, C, fs, covariance=None)`: the method
       which exists, with one new optional argument which gives modes with
       standard deviations.
     - `UncertainMode(Mode)`: a mode with `std_f`, `std_xi` and `std_v`,
       the last for the mode shape scaled to a largest element of 1. The
       other choice is attributes on `Mode` which are None when they are
       not found; the subclass leaves `Mode` as it is.
     - Private functions in `_subspaceid.py` for the sensitivity of the
       singular value decomposition, of `A` and `C`, and of the frequency,
       damping and mode shape. Each is tested against finite differences.
     - `strid.stabdiag.find_stability_levels`: an optional tolerance on the
       relative standard deviation of the frequency, off by default.
     - `perform`, the other identification classes and
       `StabilizationDiagram` are not changed.
   - A cheaper alternative: identify each of about ten parts of the
     recording and report the scatter of the picked modes between them. No
     new mathematics in core, but cruder and slower, and not what is usually
     meant by uncertainty bounds.
3. **Check of the model against the measurement.** Done on 1 January
   2027: "Picked modes and PSD" behind the stabilization diagram draws the
   PSD which the picked modes can give over the measured PSD.

## Smaller

- Detection of harmonics, for structures with rotating machines.
- Modal transfer norm as a stability criterion.
- Reading and writing of UFF/UNV files for modes and geometry.
- Integration of acceleration to velocity or displacement, and joining of
  recordings end to end, as preprocessing steps.
- Mass normalised mode shapes when a driving point is measured.
- Merging of setups with moved sensors before the identification instead
  of after it.

## Left out on purpose

- Building or editing of the geometry.
- Data acquisition and live monitoring.
