# -*- coding: utf-8 -*-
import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal


__all__ = ["find_rayleigh_damping_coeffs", "get_frequency_vector",
           "modal_assurance_criterion", "w2f", "f2w", "norm2",
           "modal_scale_factor", "modal_phase_collinearity",
           "mean_phase", "mean_phase_deviation", "find_psd_matrix",
           "find_positive_psd_matrix", "find_frf_matrix",
           "find_correlation_matrix", "find_modal_correlation_matrix",
           "accelerance2receptance", "receptance2accelerance", "Mode",
           "find_mac_matrix", "normalize_mode_shape", "find_free_decay",
           "find_spikes", "remove_spikes"]


def find_rayleigh_damping_coeffs(w, damping_ratios):
    """Rayleigh damping coefficients from target freqs and damping ratio

    Rayleigh damping is defined by the following relation

    .. math::

        C = aM + bK

    where :math:`C` is the damping matrix, :math:`M` is the mass
    matrix and :math:`K` is the stiffness matrix. The damping ratio
    :math:`\\xi` at angular frequency :math:`\\omega` is then given by
    the following equation:

    .. math::

       \\xi = \\frac{1}{2}(\\frac{a}{\\omega} + b\\omega)

    The damping coefficients is determined by specifying the desired
    damping ratio at two or more frequencies by the least square
    method.

    Arguments
    ---------
    w : 1darray
        Angular frequencies (rad/s) where the damping ratios are
        specified
    damping_ratios : 1darray
        The damping ratios (c / c_cr) at the specified frequencies.

    Returns
    -------
    a, b : float
        Rayleigh dampping coefficients
    """
    A = .5 * np.array([[1 / wn, wn]
                       for wn in w])
    return np.linalg.lstsq(A, damping_ratios, rcond=None)[0]


def w2f(w):
    "Convert angular frequency (rad/s) to frequency (Hz)"
    return w / (2*np.pi)


def f2w(f):
    "Convert frequency (Hz) to angular frequency (rad/s)"
    return f * (2*np.pi)


def modal_scale_factor(u, v):
    """Determine the scale factor between u and v

    Find the scale factor :math:`\\alpha` between :math:`u` and
    :math:`v` such that :math:`\\alpha u` has similar length and
    direction as :math:`v`.

    Argument
    --------
    u, v : 1darray
        Vectors to find the modal scale factor between

    Return
    ------
    complex
        The modal scale factor that makes the two vectors of
        similar length and phase.

    """
    u, v = np.asarray(u), np.asarray(v)
    return u.conj().dot(v) / np.linalg.norm(u)**2


def modal_phase_collinearity(u):
    """Modal phase collinearity of mode vector u

    Mode phase collinearity (MPC) quantifies the complexity of a
    mode vector. For classical normal modes, all dofs in a
    structure vibrate in phase with one another such that a maximum
    modal value is reached at the same instant for all dofs. MPC
    ranges from 0 to 1, where MPC=1 indicates that all dofs are in
    phase, and zero indicates out of phase dofs.

    Arguments
    ---------
    u : 1darray[complex]
        Mode shape vector

    Returns
    -------
    float
        Modal phase collinearity of the mode vector

    References
    ----------
    [Pappa1992] Pappa RS, Elliott KB, Schenk A (1992)
        A consistent-mode indicator for the eigensystem realization
        algorithm. NASA Report TM-107607
    """
    u = np.asarray(u)
    if u.size == 1:  # One dof is always in phase with itself
        return 1.
    S = np.cov(u.real, u.imag)
    l = np.linalg.eigvalsh(S)
    return (l[0]-l[1])**2/(l[0]+l[1])**2


def mean_phase(u):
    """Mean phase of mode vector u

    Mean phase (MP) is the angle of a linear line fitted through the
    mode shape in the complex plane.

    Arguments
    ---------
    u : 1darray[complex]
        Mode shape vector

    Returns
    -------
    float
        Mean phase of the mode vector

    References
    ----------
    [Reynders2012] Reynders, E., Houbrechts, J., De Roeck, G., 2012.
        Fully automated (operational) modal analysis. Mechanical
        Systems and Signal Processing 29, 228–250.
        https://doi.org/10.1016/j.ymssp.2012.01.007
    """
    u = np.asarray(u)
    U, s, VT = np.linalg.svd(np.c_[u.real, u.imag])
    V = VT.T
    return np.arctan2(V[0, 1], -V[1, 1])


def mean_phase_deviation(u):
    """Mean phase deviation of mode vector u

    Mean phase deviation (MPD) is the deviation in phase from the mean
    phase and is a measure of mode shape complexity.

    Arguments
    ---------
    u : 1darray[complex]
        Mode shape vector

    Returns
    -------
    float
        Mean phase deviation of the mode vector

    References
    ----------
    [Reynders2012] Reynders, E., Houbrechts, J., De Roeck, G., 2012.
        Fully automated (operational) modal analysis. Mechanical
        Systems and Signal Processing 29, 228–250.
        https://doi.org/10.1016/j.ymssp.2012.01.007
    """
    u = np.asarray(u)
    U, s, VT = np.linalg.svd(np.c_[u.real, u.imag])
    V = VT.T
    w = np.abs(u)
    num = u.real*V[1, 1] - u.imag*V[0, 1]
    den = np.sqrt(V[0, 1]**2+V[1, 1]**2)*np.abs(u)
    return np.sum(w*np.arccos(np.abs(num/den))) / np.sum(w)


def norm2(v):
    """Return the Euler norm of v.

    Return the Euler norm :math:`||v||_2`.

    Arguments
    ---------
    v : 1darray
        Vector to find the norm of.

    Returns
    -------
    float : Euler norm of v.
    """
    return np.linalg.norm(v, 2)


def get_frequency_vector(fs, n):
    return np.linspace(0., fs/2, n)


def modal_assurance_criterion(u, v):
    """Calculate the modal assurance criterion (MAC)

    MAC is the square of the linear correlation between two mode shapes
    and is a measure of the similarity of two different modes which varies
    between 0 and 1. MAC=1 means a perfect correlation between two vectors
    exists, while MAC=0 means no linear correlation.

    Arguments
    ---------
    u, v : 1darray
        Mode shapes to check the MAC for.

    Returns
    -------
    float
        MAC between two vectors u and v.
    """
    u = np.asarray(u)
    v = np.asarray(v)
    return np.abs(u.conj().T@v)**2 / (u.conj().T@u*v.conj().T@v).real


def find_mac_matrix(U, V=None):
    """Modal assurance criterion between all the modes of two sets

    Arguments
    ---------
    U : 2darray
        Mode shapes, where each row is a mode shape.
    V : Optional[2darray]
        Mode shapes to compare with, with the same number of columns as
        `U`. The modes of `U` are compared with each other by default.

    Returns
    -------
    2darray
        MAC where element (i, j) is the MAC between mode i of `U` and mode
        j of `V`, see `modal_assurance_criterion`.
    """
    U = np.atleast_2d(np.asarray(U))
    V = U if V is None else np.atleast_2d(np.asarray(V))
    if U.shape[1] != V.shape[1]:
        raise ValueError(
            "The mode shapes must have the same number of components, "
            "not {0} and {1}".format(U.shape[1], V.shape[1]))
    numerator = np.abs(U.conj() @ V.T)**2
    denominator = np.outer(np.sum(np.abs(U)**2, axis=1),
                           np.sum(np.abs(V)**2, axis=1))
    return numerator / denominator


def normalize_mode_shape(u, method="max", dof=None):
    """Scale a mode shape vector

    A mode shape has no natural length or phase, and is scaled by a
    (complex) number to compare or present it.

    Arguments
    ---------
    u : 1darray
        Mode shape vector
    method : str
        "max"
            The component with the largest absolute value becomes 1.
        "unit"
            The length (Euclidean norm) becomes 1, and the phase is
            kept.
        "real"
            The length becomes 1, and the vector is rotated in the
            complex plane by the mean phase such that it is as real as
            possible. The largest component of the real part is positive.
        "dof"
            The component with index `dof` becomes 1.
    dof : Optional[int]
        Index of the component for the method "dof"

    Returns
    -------
    1darray
        The scaled mode shape vector
    """
    u = np.asarray(u)
    if method == "max":
        return u / u[np.argmax(np.abs(u))]
    elif method == "unit":
        return u / np.linalg.norm(u)
    elif method == "real":
        v = u * np.exp(-1j*mean_phase(u)) / np.linalg.norm(u)
        if v.real[np.argmax(np.abs(v.real))] < 0:
            v = -v
        return v if np.iscomplexobj(u) else v.real
    elif method == "dof":
        if dof is None:
            raise ValueError("Give the index `dof` of the component")
        if u[dof] == 0:
            raise ValueError(
                "The component {0} of the mode shape is zero".format(dof))
        return u / u[dof]
    raise ValueError(
        'The method must be "max", "unit", "real" or "dof", not '
        "{0!r}".format(method))


def find_free_decay(y, fs, band=None, limit=.1):
    """Find the frequency and damping ratio of a mode from a free decay

    The free decay of one mode is

        y(t) = A exp(-xi w_n t) cos(w_d t + phi)

    The envelope and the phase of the measured signal are found by the
    Hilbert transform. A straight line is fitted to the logarithm of the
    envelope and another to the phase, which gives the decay rate
    `xi w_n` and the damped frequency `w_d`. The points are weighted by
    the envelope, and the decay is used until the envelope is below
    `limit` times its largest value, such that the part which is above
    the noise determines the result.

    The signal should contain one mode only. Use `band` to take out one
    mode of a signal with several modes. The method is meant for lightly
    damped modes, with a damping ratio below about 10 %: with higher
    damping there are too few periods to find the envelope from.

    Arguments
    ---------
    y : 1darray
        Free decay, i.e. the response after the loading has stopped.
    fs : float
        Sampling rate (Hz)
    band : tuple, optional
        Lowest and highest frequency (Hz) of a band-pass filter which is
        applied to the signal first (Butterworth of order 4, forwards and
        backwards). The band should be several times wider than the peak
        of the mode in a spectrum, since a narrow filter has a decay of
        its own.
    limit : float, optional
        The decay is used until its envelope is below this share of the
        largest value of the envelope.

    Returns
    -------
    f : float
        Undamped natural frequency (Hz)
    xi : float
        Damping ratio
    envelope : 1darray
        Envelope of the (filtered) signal, same length as `y`
    fit : 1darray
        The fitted envelope A exp(-xi w_n t), same length as `y`

    Raises
    ------
    ValueError
        If the signal is too short, i.e. less than three periods.
    """
    y = np.asarray(y, float)
    if y.ndim != 1:
        raise ValueError("The free decay must be one signal (1darray)")
    if not np.isfinite(y).all():
        raise ValueError("The free decay has missing or infinite values")
    y = y - y.mean()
    n = y.size
    if n < 8 or not np.any(y):
        raise ValueError("The free decay is too short")
    # The decay is mirrored about its start. The filter and the Hilbert
    # transform then see a signal without a jump at the start, which
    # would disturb the first periods.
    y = np.concatenate((y[:0:-1], y))
    if band is not None:
        if len(band) != 2:
            raise ValueError("The band must have two frequencies")
        low, high = band
        if not 0 < low < high < fs/2:
            raise ValueError(
                "The band must be between 0 and half the sampling rate, "
                "with the lowest frequency first")
        sos = scipy.signal.butter(4, (low, high), "bandpass", fs=fs,
                                  output="sos")
        if y.size <= 27:  # The padding of sosfiltfilt
            raise ValueError("The free decay is too short")
        y = scipy.signal.sosfiltfilt(sos, y)
    z = scipy.signal.hilbert(y)[n-1:]
    y = y[n-1:]
    envelope = np.abs(z)
    phase = np.unwrap(np.angle(z))
    t = np.arange(y.size)/fs
    # The period, from the mean frequency where the signal is strong
    rate = np.sum(envelope[1:]**2*np.abs(np.diff(phase)))/np.sum(
        envelope[1:]**2)
    period = int(np.ceil(2*np.pi/max(rate, 1e-12)))
    if y.size < 3*period:
        raise ValueError(
            "The free decay is too short, it must have three periods or "
            "more")
    # The transform is not reliable within about a period from the ends
    skip = min(period, y.size//8)
    # Only the part before the decay disappears in the noise is used
    smooth = np.convolve(envelope, np.ones(period)/period, "same")
    low = np.flatnonzero(smooth[skip:y.size-skip]
                         < limit*smooth[skip:y.size-skip].max())
    stop = y.size-skip if low.size == 0 else max(
        skip+low[0], min(skip+3*period, y.size-skip))
    part = slice(skip, stop)
    # polyfit multiplies the residuals by the weights
    weight = envelope[part]
    wd = abs(np.polyfit(t[part], phase[part], 1, w=weight)[0])
    slope, start = np.polyfit(t[part], np.log(envelope[part]), 1, w=weight)
    wn = np.sqrt(wd**2 + slope**2)
    return w2f(wn), -slope/wn, envelope, np.exp(start + slope*t)


def find_spikes(y, limit=10., width=2):
    """Find spikes in measurements, e.g. from a loose cable

    A spike is a sample far from the median of the samples closest to it,
    compared with how much the samples around it vary. The start of a free
    decay is not a spike, since the samples after it are also large. The
    force from a hammer can look like a spike.

    Arguments
    ---------
    y : 2darray
        Data where each row is a channel
    limit : float, optional
        How many times larger than the variation around it a spike is. The
        variation is what 80 % of about 50 samples around it are below.
    width : int, optional
        The largest number of samples in a spike

    Returns
    -------
    2darray[bool]
        True where there is a spike, with the same shape as `y`
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError("The data must be a matrix with a row per channel")
    if width != int(width) or width < 1:
        raise ValueError("The width must be a whole number, 1 or larger")
    if not limit > 0.:
        raise ValueError("The limit must be larger than 0")
    if not np.isfinite(y).all():
        raise ValueError("The data has missing values")
    if y.shape[1] < 4*(int(width) + 1):
        raise ValueError("The data is too short")
    spikes = np.zeros(y.shape, dtype=bool)
    for row, found in zip(y, spikes):
        # A very large spike can hide others, so look again without it
        for _ in range(10):
            new = _find_largest_spikes(
                _replace_by_lines(row, found), limit, int(width) + 1) & ~found
            if not new.any():
                break
            found |= new
    return spikes


def _find_largest_spikes(row, limit, gap):
    """The spikes of one channel, see `find_spikes`"""
    deviation = np.abs(row - scipy.ndimage.median_filter(
        row, size=2*gap - 1, mode="mirror"))
    found = np.zeros(row.size, dtype=bool)
    # A spike is rare, so few samples are left for the comparison
    candidates = np.flatnonzero(deviation > 5.*deviation.std())
    # Not the samples which are compared with the spike itself
    offsets = np.arange(2*gap + 1, 2*gap + 26)
    offsets = np.concatenate([-offsets[::-1], offsets])
    first, last = gap, row.size - gap - 1

    def compare(i, j):
        # The median follows a smooth signal except at its peaks, so the
        # variation is also found from a line between two samples
        bend = np.abs(row[j] - .5*(row[j-gap] + row[j+gap]))
        return deviation[i] > limit*np.quantile(
            np.maximum(deviation[j], bend), .8, axis=-1)
    inside = ((candidates + offsets[0] >= first)
              & (candidates + offsets[-1] <= last))
    i = candidates[inside]
    if i.size:
        found[i] = compare(i, i[:, None] + offsets)
    for i in candidates[~inside]:  # There are fewer samples near the ends
        j = i + offsets
        j = j[(j >= first) & (j <= last)]
        found[i] = j.size > 0 and compare(i, j)
    return found


def _replace_by_lines(row, found):
    """Straight lines between the samples beside those which are found"""
    if not found.any() or found.all():
        return row
    row = row.copy()
    index = np.arange(row.size)
    row[found] = np.interp(index[found], index[~found], row[~found])
    return row


def remove_spikes(y, limit=10., width=2):
    """Replace spikes by straight lines between the samples beside them

    Use it before a filter or a decimation, which spread a spike to the
    samples around it.

    Arguments
    ---------
    y : 2darray
        Data where each row is a channel, it is not changed
    limit, width : float, int
        See `find_spikes`

    Returns
    -------
    2darray
        The data without the spikes
    """
    spikes = find_spikes(y, limit, width)
    return np.array([_replace_by_lines(row, found) for row, found in zip(
        np.asarray(y, dtype=float), spikes)]).reshape(spikes.shape)


def find_psd_matrix(x, y, **kwargs):
    """Calculate PSD matrix for x and y.

    The convention is the same as in scipy.signal.csd, i.e. the first
    signal is conjugated,

        P[i, j] = E[conj(X_i) Y_j]

    where X_i and Y_j are the Fourier transforms of `x[i]` and `y[j]`.

    Arguments
    ---------
    x, y : 2darray
       Measurement matrix where each row corresponds to the entire time
       series of a measurement channel.
    kwargs : dict, optional
       All keyword arguments are passed to the scipy.signal.csd,
       see docstring of scipy.signal.csd.

    Returns
    -------
    3darray
       PSD matrix where the first and second axis refers to the
       degree of freedom of `x` and `y`, respectively and the third axis
       refers to the frequency.

    See Also
    --------
    find_positive_psd_matrix :
        Positive lag psd matrix for frequency based operational modal
        analysis.
    """
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    if _can_share_spectra(x, y, **kwargs):
        return _find_psd_matrix_once(x, y, **kwargs)
    # One call for each row of x, which is much faster than one call for
    # each element of the matrix since the spectra of y are found together.
    Pxy = np.array([scipy.signal.csd(xi[None, :], y, **kwargs)[1]
                    for xi in x])
    return Pxy


def _can_share_spectra(x, y, nperseg=256, noverlap=None, nfft=None,
                       detrend="constant", scaling="density", **kwargs):
    """True if `_find_psd_matrix_once` can be used, for the usual options"""
    return (set(kwargs) <= {"fs", "window"} and x.ndim == y.ndim == 2
            and x.dtype == y.dtype == np.float64
            and x.shape[1] == y.shape[1] and nperseg is not None
            and nperseg == int(nperseg) and 2 <= nperseg <= x.shape[1]
            and (noverlap is None or 0 <= noverlap < nperseg)
            and (nfft is None or nfft >= nperseg)
            and isinstance(kwargs.get("window", "hann"), (str, tuple))
            and (detrend is False or detrend == "constant")
            and scaling in ("density", "spectrum"))


def _find_psd_matrix_once(x, y, fs=1., window="hann", nperseg=256,
                          noverlap=None, nfft=None, detrend="constant",
                          scaling="density"):
    """The same as scipy.signal.csd for all pairs of the rows of x and y

    The Fourier transform of each channel is only found once, and not once
    for each channel of the other array.
    """
    nperseg = int(nperseg)
    step = nperseg - (nperseg//2 if noverlap is None else int(noverlap))
    nfft = nperseg if nfft is None else int(nfft)
    win = scipy.signal.get_window(window, nperseg)
    count = (x.shape[1] - nperseg)//step + 1

    def transform(z, first, last):
        """Spectra by frequency, channel and segment"""
        z = np.lib.stride_tricks.sliding_window_view(
            z[:, first*step:(last - 1)*step + nperseg], nperseg,
            axis=1)[:, ::step]
        if detrend:
            z = z - z.mean(axis=2, keepdims=True)
        return np.moveaxis(scipy.fft.rfft(z*win, nfft, axis=2), 2, 0)
    is_same = x is y or (x.shape == y.shape and np.may_share_memory(x, y)
                         and np.array_equal(x, y))
    # Some segments at a time, to use less memory
    size = max(1, int(2e7/(nfft*(len(x) + len(y)))))
    out = 0.
    for first in range(0, count, size):
        last = min(first + size, count)
        X = transform(x, first, last)
        Y = X if is_same else transform(y, first, last)
        out = out + X.conj() @ np.moveaxis(Y, 2, 1)
    out /= count*(fs*(win**2).sum() if scaling == "density"
                  else win.sum()**2)
    # The negative frequencies, all but zero and the Nyquist frequency
    out[1:-1 if nfft % 2 == 0 else None] *= 2
    return np.ascontiguousarray(np.moveaxis(out, 0, 2))


def find_positive_psd_matrix(x, y, nfft=2**9, window="rectangular"):
    """Calculate positive lag PSD matrix

    Calculate the positive lag PSD matrix as per [Cauberghe2004] (pg.
    47, fig. 3.8). Useful in combined deterministic-stochastic or
    stochastic frequency domain modal extraction methods such as LSCF
    and pLSCF.

    The convention is the same as in `find_psd_matrix`, i.e. element
    [i, j] corresponds to the correlation E[x_i(t) y_j(t+lag)] for
    lag >= 0. The response is thus on the second axis (`y`) and the
    reference on the first (`x`), which is opposite of the axes of a FRF
    matrix. Use `PolyReferenceLSCF.from_psd` to identify the modes, it
    accounts for the order of the axes.

    Arguments
    ---------
    x, y : 2darray
       Measurement matrix where each row corresponds to the entire time
       series of a measurement channel.
    nfft : int, optional
        Length of the block/segment used in estimation of PSD. Note that
        the number of samples from `x` and `y`, is half of `nfft`, i.e.
        `nperseg=nfft//2` and the segment is then zero padded.
    window : {'rectangular', 'exponential'}, optional
        Which window to apply to remove the negative lag coefficients.

    Returns
    -------
    3darray
       PSD matrix where the first and second axis refers to the
       degree of freedom of `x` and `y`, respectively and the third axis
       refers to the frequency.

    Raises
    ------
    ValueError
        Raised if `window` parameter is not `rectangular` or `exponential`.

    See Also
    --------
    find_psd_matrix :
        Conventional psd matrix.
    """
    Pxy = find_psd_matrix(x, y,
                          nperseg=nfft//2,
                          nfft=nfft,
                          noverlap=0,
                          window="boxcar",)
    Rxy = np.fft.irfft(Pxy)
    if window == "rectangular":
        win = scipy.signal.windows.boxcar(Rxy.shape[2])
        win[Rxy.shape[2]//2:] *= 0.
    elif window == "exponential":
        tau = - Rxy.shape[2] / np.log(.01)
        win = scipy.signal.windows.exponential(
            Rxy.shape[2], center=0, tau=tau, sym=False)
    else:
        raise ValueError(
            "`window` must be either `rectangular` or exponential`"
        )
    Rxy *= win
    return np.fft.rfft(Rxy)


def find_correlation_matrix(x, y, maxlag):
    """Estimate the correlations between x and y for lags from zero and up

    The signals are split into segments without overlap, and the
    correlations are the mean over the segments. The estimate is
    unbiased: the sum of the products for a lag is divided by the number
    of products.

    Arguments
    ---------
    x, y : 2darray
       Measurement matrix where each row corresponds to the entire time
       series of a measurement channel.
    maxlag : int
        Number of lags. The segments are twice as long, or as long as the
        signals if they are shorter than that.

    Returns
    -------
    3darray
        Correlation matrix where `R[i, j, k]` is the estimate of
        E[x_i(t) y_j(t+k)] for the lag of `k` samples. The mean value of
        each channel is removed first.

    See Also
    --------
    find_positive_psd_matrix :
        Fourier transform of the correlations for the positive lags.
    find_modal_correlation_matrix :
        The correlations which a set of modes can give.
    """
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    num_samples = min(x.shape[1], y.shape[1])
    maxlag = int(maxlag)
    if maxlag < 1 or num_samples < 1:
        raise ValueError("`maxlag` and the number of samples must be 1 or "
                         "larger")
    size = min(2*maxlag, num_samples)
    maxlag = min(maxlag, size)
    G = np.zeros((size + 1, x.shape[0], y.shape[0]), dtype=complex)
    count = num_samples // size
    # Some segments at a time, as matrix products for each frequency
    step = max(int(2**22 // ((size + 1)*max(len(x), len(y)))), 1)
    for first in range(0, count, step):
        last = min(first + step, count)
        part = slice(first*size, last*size)
        X, Y = (np.fft.rfft(
            z[:, part].reshape(len(z), last - first, size), 2*size)
            for z in (x, y))
        G += np.matmul(X.conj().transpose(2, 0, 1), Y.transpose(2, 1, 0))
    R = np.fft.irfft(np.moveaxis(G, 0, 2), 2*size)[:, :, :maxlag]
    return R / (count*(size - np.arange(maxlag)))


def find_modal_correlation_matrix(modes, R, fs):
    """Find the correlations which a set of modes can give

    The correlations of the response of a structure to white noise are a
    sum of decaying oscillations, one for each mode,

        R[i, j, k] = sum_r 2 Re(g_ri v_rj exp(lambda_r k / fs))

    where `lambda_r` is the eigenvalue and `v_r` the mode shape of mode
    `r`. The participation factors `g_r`, which tell how much each mode
    is excited, are found by least squares from the correlations `R` for
    the lags from 1 and up. Lag zero is left out since it also has the
    measurement noise.

    The result shows how much of the measurement the modes explain,
    e.g. by a comparison of the spectra of `R` and of the result.

    Arguments
    ---------
    modes : list[strid.Mode]
        The modes, with one element in the mode shape for each channel
        on the second axis of `R`.
    R : 3darray
        Correlation matrix where `R[i, j, k]` is the correlation between
        reference `i` and response `j` at the lag of `k` samples, as
        returned by `find_correlation_matrix`.
    fs : float
        Sampling rate (Hz)

    Returns
    -------
    3darray
        The correlations of the modes, with the shape of `R`.
    """
    R = np.asarray(R, dtype=float)
    if len(modes) == 0 or R.shape[2] < 2:
        return np.zeros_like(R)
    lags = np.arange(R.shape[2])
    B = np.array([np.outer(mode.eigenvector, np.exp(mode.eigenvalue/fs*lags))
                  for mode in modes])
    # Real unknowns: the real and the imaginary part of each factor
    D = np.concatenate([2*B.real, -2*B.imag]).reshape(2*len(modes), -1).T
    fitted = np.tile(lags > 0, R.shape[1])
    targets = R.reshape(R.shape[0], -1).T
    factors = np.linalg.lstsq(D[fitted], targets[fitted], rcond=None)[0]
    return (D @ factors).T.reshape(R.shape)


def find_frf_matrix(u, y, estimator="H1", **kwargs):
    """Estimate the FRF matrix from input and output.

    Estimate the FRF matrix from input `u` and output `y`. The FRF is
    defined as H = Y / U with the time convention exp(+i*omega*t), i.e.
    a delay of `T` seconds yields the FRF exp(-i*omega*T).

    Arguments
    ---------
    u, y : 2darray
        Input and output where each row contains the data points
        for a particular channel.

    estimator : str
        FRF estimator can be either `H1` or `H2`. The `H2`
        estimator requires an equal number of input and outputs
        to exist.

    kwargs :
       All keyword arguments are passed to the scipy.signal.csd,
       see docstring.

    Returns
    -------
    3darray
       FRF matrix where the first and second axis refers to the
       degree of freedom of `y` and `u`, respectively and the third axis
       refers to the frequency.

    Raises
    ------
    ValueError
        If the `H2` estimator is selected, but the number of inputs does not
        match the number of outputs.
    ValueError
        If estimator is not `H1` or `H2`.
    """
    if estimator.upper() == "H1":
        Sr = find_psd_matrix(u, u, **kwargs)
        Sl = find_psd_matrix(y, u, **kwargs)
    elif estimator.upper() == "H2":
        if u.shape[0] != y.shape[0]:
            raise ValueError(
                "# of inputs must match # of outputs for `H2` estimator."
            )
        Sr = find_psd_matrix(u, y, **kwargs)
        Sl = find_psd_matrix(y, y, **kwargs)
    else:
        raise ValueError(
            "FRF estimator must be either `H1` or `H2`."
        )
    H = np.moveaxis(np.array([
        np.linalg.solve(Sr[:, :, i].T, Sl[:, :, i].T).T
        for i in range(Sr.shape[2])]), 0, 2)
    # scipy.signal.csd conjugates the first signal, E[conj(X) Y], while the
    # estimators are defined with the second conjugated, E[X conj(Y)]. Both
    # Sl and Sr, and thus also H, are the conjugate of the sought matrices.
    return H.conj()


def accelerance2receptance(H, fs):
    """Convert accelerance to receptance.

    Convert the FRF matrix of accelerations, i.e. accelerance to a
    FRF matrix of displacements, i.e. receptance.

    .. math::

        H_u(\\omega) = \frac{H_\\ddot{u}(\\omega)}{\\omega^{2}}

    The operation is done in place and no value is returned.

    Arguments
    ---------
    H : 3darray
        Accelerance, first axis refers to the output,
        second axis to the input and third axis to the
        frequency.
    fs : float
        Sampling rate.
    """
    w = 2*np.pi*np.linspace(0., fs/2, H.shape[2])
    for i, wi in enumerate(w):
        if wi == 0.:
            continue
        H[:, :, i] /= -wi**2


def receptance2accelerance(H, fs):
    """Convert accelerance to receptance.

    Convert the FRF matrix of displacement, i.e. receptance to a FRF
    matrix of accelerations, i.e. accelerance.

    .. math::

        H_\\ddot{u}(\\omega) = H_u(\\omega) \\omega^{2}

    The operation is done in place and no value is returned.

    Arguments
    ---------
    H : 3darray
        Receptance, first axis refers to the output,
        second axis to the input and third axis to the
        frequency.
    fs : float
        Sampling rate.
    """
    w = 2*np.pi*np.linspace(0., fs/2, H.shape[2])
    for i, wi in enumerate(w):
        H[:, :, i] *= -wi**2


class ShearFrame(object):
    def __init__(self, n, m, k):
        """Create a shear frame object

        Define the shear frame with the mass `m` of each floor,
        stiffness `k` of each column, and the number of storeys
        `n`, see figure below.

                    m          DOF
                ========= --->  n
                |       |
              k |       | k
                |   m   |
                ========= --->  n-1
                |       |
              k |       | k
                |   m   |
                ========= --->  n-2
                |       |
                :       :
                :       :
                |   m   |
                ========= --->  3
                |       |
              k |       | k
                |   m   |
                ========= --->  2
                |       |
              k |       | k
                |   m   |
                ========= --->  1
                |       |
              k |       | k
                |       |
               +++     +++


        The natural frequencies and the modeshapes of this system
        can be determined analytically. The `r`th natural frequency
        of a shear frame is defined by

            w_r = 2 * sqrt(k / m) * sin(p * (2r-1) / 2) / (2n+1)

        and the `i`th element of the `r`th mode shape is defined by

            phi =  sin(i *pi*(2r-1)/(2n+1))

        Arguments
        ---------
        n : int
            Number of storeys and also the number of DOF of the dynamic
            system.
        m : float
            Mass of each floor
        k : float
            Stiffness of each column in each storey.
        """
        self.n = n
        self.m = m
        self.k = k
        self.M = np.eye(n) * m
        self.K = self._get_K()
        self.C = np.zeros_like(self.M)

    def _get_K(self):
        k, n = self.k, self.n
        K = np.zeros((n, n), float)
        for i in range(n):
            K[i, i] = 2 * k
            if i > 0:
                K[i-1, i] = -k
            if i < n-1:
                K[i+1, i] = -k
        K[-1, -1] = k
        return K

    def get_natural_frequency(self, r):
        """Returns the analytical natural frequency of mode `r`

        Arguments
        ---------
        r : int
            Mode to return the frequency for.

        Returns
        -------
        float
            Natural frequency of mode `r` in rad/s
        """
        k, m, n = self.k, self.m, self.n
        return 2 * np.sqrt(k / m) * np.sin(np.pi / 2 * (2*r-1) / (2*n+1))

    def get_mode_shape(self, r):
        """Returns the analytical mode shape of mode `r`

        Arguments
        ---------
        r : int
            Mode to return the mode shape for.

        Returns
        -------
        1darray
            Mode shape of mode `r`, the mode shape is normalized
            to have unit length.
        """
        x = np.array([np.sin(i*np.pi*(2*r-1)/(2*self.n+1))
                      for i in range(1, self.n+1)])
        return x / norm2(x)

    def set_rayleigh_damping_matrix(self, freqs, xis):
        """Set the damping matrix to the Rayleigh damping matrix

        Rayleigh damping is a classical damping matrix which defines
        the modal damping ratio x(w) by the following equation

            xi(w) = 1/2 * (a/w + b*w)

        where w is the frequency in rad/s and a and b are the Rayleigh
        damping coefficients. Specify the damping ratio for atleast two
        frequencies, if more than two damping ratios are specified, the
        Rayleigh damping coefficients are determined by least squre fitting.

        Arguments
        ---------
        freqs : 1darray
            Frequencies (rad/s) where the damping ratios are specified
        damping_ratios : 1darray
            The damping ratios (c / c_cr) at the specified frequencies.
        """
        a, b = find_rayleigh_damping_coeffs(freqs, xis)
        self._rayleigh_coeffs = (a, b)
        self.C = a*self.M + b*self.K

    def get_rayleigh_damping_ratio(self, r):
        """Returns the Rayleigh damping ratio of mode `r`

        It is assumed that Rayleigh damping is set, see
        set_rayleigh_damping_matrix method.

        Arguments
        ---------
        r : int
            Mode to return the damping ratio for.

        Returns
        -------
        float
            Damping ratio of mode `r`
        """

        a, b = self._rayleigh_coeffs
        w = self.get_natural_frequency(r)
        return .5*(a/w+b*w)

    @property
    def state_matrix(self):
        "CT State space  matrix (B)"
        M, C, K = self.M, self.C, self.K
        Z = np.zeros_like(M)
        I = np.eye(M.shape[0])
        A11 = -np.linalg.solve(M, C)
        A12 = -np.linalg.solve(M, K)
        A = np.r_[np.c_[A11, A12],
                  np.c_[I, Z]]
        return A

    @property
    def input_influence_matrix(self):
        "CT State space input influence matrix (B)"
        return np.r_[np.linalg.solve(self.M, np.eye(self.n)),
                     np.zeros((self.n, self.n))]

    def get_state_space_matrices(self):
        "Continous time state space matrices A, B, C, D"
        A = self.state_matrix
        B = self.input_influence_matrix
        n = self.n
        O = np.zeros((n, n))
        I = np.eye(n)
        C = np.r_[A[:n, :],
                  np.c_[I, O],
                  np.c_[O, I]]
        D = np.r_[np.linalg.solve(self.M, I),
                  O,
                  O]
        return A, B, C, D

    def simulate(self, t, F=None, d0=None, v0=None):
        """Obtain system response to load and initial conditions.

        Simulate the system response at time points `t` due to loads
        `F` and with initial displacements `d0` and velocities `v0`.

        Arguments
        ---------
        t : 1darray
            Time points to evaluate the system response.
        F : 2darray, optional
            Load matrix where each column corresponds to time points in
            `t` and each row is the load applied to a system dof. Fij is
            then the load applied to dof `i` at time `j`. Zeros is assumed
            if None.
        d0, v0 : 1darray, optional
            Initial displacment and velocity vector. Zeros is assumed
            if None.

        Returns
        -------
        A, V, D : 2darray
            Acceleration, velocity and displacement vector for the system.

        """
        n = self.n
        d0 = np.zeros(n) if d0 is None else d0
        v0 = np.zeros(n) if v0 is None else v0
        x0 = np.r_[v0, d0]

        sys = scipy.signal.StateSpace(*self.get_state_space_matrices())
        U = np.zeros((t.size, n)) if F is None else F.T

        _, y, _ = scipy.signal.lsim(sys, U, t, X0=x0)
        y = y.T
        A = y[:n, :]
        V = y[n:2*n, :]
        D = y[2*n:, :]
        return A, V, D


def rmfd2ss(N, D):
    """Convert RMFD model to state space model

    Convert a right matrix fraction description (RMFD)
    matrices N and D to state space matrices A, B, C, D.
    See [Reynders2012].

    Arguments
    ---------
    N, D : 3darrays
        Numerator and denominator matrices for RMFD model.

    Returns
    -------
    A, B, C, D : 2darrays
        State space matrices.

    References
    ----------
    [Reynders2012] Reynders, E., 2012. System Identification Methods
        for (Operational) Modal Analysis: Review and Comparison. Arch
        Computat Methods Eng 19, 51–124.
        https://doi.org/10.1007/s11831-012-9069-x
    """
    n, l, m = N.shape
    A = np.zeros((n*m, n*m))
    A[m:, :-m] = np.eye((n-1)*m)
    C = np.zeros((l, n*m))
    Np = N[-1]
    Dp = D[-1]
    for k, (Dk, Nk) in enumerate(zip(D[:-1][::-1], N[:-1][::-1])):
        DpDk = np.linalg.solve(Dp, Dk)
        A[:m, k*m:(k+1)*m] = -DpDk
        C[:, k*m:(k+1)*m] = Nk - Np@DpDk
    B = np.zeros((n*m, m))
    B[:m, :] = np.linalg.solve(Dp, np.eye(m))
    D = np.linalg.solve(Dp.T, Np.T).T
    return A, B, C, D


class Mode(object):
    def __init__(self, eigenvalue, eigenvector):
        """Mode converts eigenvalue/vector to vibration mode characteristics

        A mode defines a single degree of freedom dynamic system
        with frequency (f and w) and damping (xi) characteristics and mode
        shape vector (v).

        Arguments
        ---------
        eigenvalue : complex
            Eigenvalue (in continous time) of the mode.
        eigenvector : 1darray[float or complex]
            Eigenvector or modal vector.
        """
        self.eigenvalue = eigenvalue
        self.eigenvector = eigenvector

    @property
    def v(self):
        return self.eigenvector / np.linalg.norm(self.eigenvector, 2)

    @property
    def w(self):
        return self.eigenvalue.imag / np.sqrt(1-self.xi**2)

    @property
    def wd(self):
        return self.eigenvalue.imag

    @property
    def xi(self):
        u = self.eigenvalue
        return -u.real / np.abs(u)

    @property
    def f(self):
        return self.w / (2.0*np.pi)

    @property
    def fd(self):
        return self.wd / (2.*np.pi)

    @property
    def mean_phase_colinearity(self):
        return modal_phase_collinearity(self.v)

    @property
    def mpc(self):
        return self.mean_phase_colinearity

    @property
    def mean_phase(self):
        return mean_phase(self.v)

    @property
    def mp(self):
        return self.mean_phase

    @property
    def mean_phase_deviation(self):
        return mean_phase_deviation(self.v)

    @property
    def mpd(self):
        return self.mean_phase_deviation

    @classmethod
    def find_modes_from_ss(cls, A, C, fs):
        """Return modes from the (discrete) system matrices A and C

        This method finds all modes from the discrete state space system
        matrices A and C.

        Arguments
        ---------
        A : 2darray
            Discrete time state space matrix
        C : 2darray
            Output influence matrix
        fs : float
            Sampling rate

        Returns
        -------
        list
            List of modes (Mode objects)
        """
        lr, Q = np.linalg.eig(A)
        u = fs*np.log(lr)
        Phi = C.dot(Q)
        return [cls(ui, q) for ui, q in zip(u, Phi.T)]

    @classmethod
    def find_modes_from_rmfd(cls, N, D, fs):
        """Return modes from a the right matrix fraction description (RMFD).

        This method returns modes from the RMFD numerator and denominator
        matrices N and D.

        Arguments
        ---------
        N, D : 3darrays
            Numerator and denominator matrices for RMFD.
        fs : float
            Sampling rate

        Returns
        -------
        list
            List of modes (Mode objects)
        """
        A, B, C, D = rmfd2ss(N, D)
        return cls.find_modes_from_ss(A, C, fs)
