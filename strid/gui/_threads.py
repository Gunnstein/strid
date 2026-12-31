# -*- coding: utf-8 -*-
"""Limit the threads of the linear algebra of numpy and scipy

OpenBLAS starts one thread for each logical processor. When another program
is busy too, the threads mostly wait for each other, and an identification
can be a hundred times slower. About half of them is as fast, and leaves
room for the window and other programs.
"""
import ctypes
import glob
import logging
import os

__all__ = ["find_default_threads", "find_libraries", "limit_threads"]

logger = logging.getLogger(__name__)

# The user has chosen the number if one of these is set
_VARIABLES = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS")


class _Library(object):
    """The OpenBLAS library of a package"""
    def __init__(self, path):
        self.path = path
        library = ctypes.CDLL(path)  # The one which is loaded already
        for prefix in ("scipy_openblas_", "openblas_"):
            for suffix in ("64_", ""):
                try:
                    self._get = library[prefix + "get_num_threads" + suffix]
                    self._set = library[prefix + "set_num_threads" + suffix]
                except AttributeError:
                    continue
                self._get.argtypes, self._get.restype = [], ctypes.c_int
                self._set.argtypes, self._set.restype = [ctypes.c_int], None
                return
        raise OSError("{0} has no function for the threads".format(path))

    @property
    def threads(self):
        return self._get()

    @threads.setter
    def threads(self, value):
        self._set(int(value))


def find_libraries():
    """The OpenBLAS libraries inside the packages of numpy and scipy

    The packages from PyPI have them. The list is empty for other builds,
    e.g. those of conda.
    """
    import numpy
    import scipy.linalg  # noqa: F401, loads the library
    libraries = []
    for package in (numpy, scipy):
        folder = os.path.dirname(package.__file__)
        for place in (folder + ".libs", os.path.join(folder, ".dylibs")):
            for path in sorted(glob.glob(os.path.join(
                    glob.escape(place), "*openblas*"))):
                try:
                    libraries.append(_Library(path))
                except OSError as error:
                    logger.debug("The threads are not limited: %s", error)
    return libraries


def find_default_threads():
    """Half of the logical processors, from 1 to 8"""
    return max(1, min((os.cpu_count() or 2)//2, 8))


def limit_threads():
    """Use fewer threads, if the user has not chosen the number

    Returns
    -------
    int or None
        The highest number of threads, None if nothing was changed
    """
    for name in _VARIABLES:
        if os.environ.get(name):
            logger.info("Threads of the linear algebra: %s is %s", name,
                        os.environ[name])
            return None
    limit, libraries = find_default_threads(), find_libraries()
    for library in libraries:
        library.threads = min(limit, library.threads)
    if not libraries:
        logger.info("The threads of the linear algebra are not limited, "
                    "OpenBLAS was not found in numpy and scipy")
        return None
    logger.info("Threads of the linear algebra: at most %d", limit)
    return limit
