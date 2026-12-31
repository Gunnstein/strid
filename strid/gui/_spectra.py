# -*- coding: utf-8 -*-
"""Power spectral densities, their singular values and spectrograms

The spectra are remembered for the last arrays which were used. This module
does not depend on Qt.
"""
from collections import OrderedDict
import numpy as np
import scipy.signal
import strid

__all__ = ["find_psd", "find_singular_values", "find_spectrogram",
           "find_segment_length"]

_CACHE = OrderedDict()
_CACHE_SIZE = 12


def _remember(key, array, function):
    """The value of function(), which is kept for the same key and array"""
    key = key + (id(array), array.shape)
    if key in _CACHE and _CACHE[key][0] is array:
        _CACHE.move_to_end(key)
        return _CACHE[key][1]
    value = function()
    # The array is kept alive, such that its id is not used by another
    _CACHE[key] = (array, value)
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return value


def find_segment_length(num_samples, nperseg):
    """Length of the segments, not longer than the data"""
    return int(max(min(nperseg, num_samples), 2))


def find_psd(y, fs, nperseg=2048):
    """Power spectral density matrix of the channels, by Welch's method

    Arguments
    ---------
    y : 2darray
        Data where each row is a channel
    fs : float
        Sampling rate (Hz)
    nperseg : int
        Number of samples in each segment

    Returns
    -------
    f : 1darray
        Frequencies (Hz)
    psd : 3darray
        PSD matrix, the last axis is the frequency, see
        `strid.find_psd_matrix`.
    """
    nperseg = find_segment_length(y.shape[1], nperseg)

    def find():
        psd = strid.find_psd_matrix(y, y, fs=fs, nperseg=nperseg)
        return strid.get_frequency_vector(fs, psd.shape[2]), psd
    return _remember(("psd", fs, nperseg), y, find)


def find_singular_values(y, fs, nperseg=2048):
    """Singular values of the PSD matrix at each frequency

    The peaks of the first singular value are at the natural frequencies,
    and a second singular value which is also high tells that there are two
    modes close to each other.

    Returns
    -------
    f : 1darray
        Frequencies (Hz)
    s : 2darray
        Singular values in decreasing order, one row for each frequency
    """
    def find():
        f, psd = find_psd(y, fs, nperseg)
        return f, np.linalg.svd(np.moveaxis(psd, 2, 0), compute_uv=False)
    return _remember(("svd", fs, nperseg), y, find)


def find_spectrogram(x, fs, nperseg=256):
    """Spectrogram of a single channel

    Returns
    -------
    f, t : 1darray
        Frequencies (Hz) and times (s)
    values : 2darray
        Power spectral density, one row for each frequency
    """
    nperseg = find_segment_length(x.size, nperseg)
    return scipy.signal.spectrogram(x, fs=fs, nperseg=nperseg,
                                    noverlap=nperseg//2)
