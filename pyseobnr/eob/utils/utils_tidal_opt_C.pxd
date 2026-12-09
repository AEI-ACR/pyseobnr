
# cython: language_level=3, boundscheck=False, cdivision=True, wraparound=False
# cython: profile=False, linetrace=False, cpow=True

"""
Declarations of the tidal contributions to the A potential used by the SEOBNRv5THM
Hamiltonian, implemented and documented in ``utils_tidal_opt_C.pyx``: the
contribution of one body (``num`` = 1 or 2) at the separation ``r`` and its first
and second r-derivatives.
"""

from pyseobnr.eob.utils.containers cimport EOBParams

cpdef double tidal_contribution(
    EOBParams EOBpars,
    double r,
    int num)

cpdef (double, double) tidal_and_d_tidal_contribution(
    EOBParams EOBpars,
    double r,
    int num)

cpdef (double, double, double) tidal_and_d_tidal_and_d2_tidal_contribution(
    EOBParams EOBpars,
    double r,
    int num)
