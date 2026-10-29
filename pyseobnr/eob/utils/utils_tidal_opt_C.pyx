
# cython: language_level=3, boundscheck=False, cdivision=True, wraparound=False
# cython: profile=False, linetrace=False, cpow=True

"""
Tidal contributions to the A potential of the SEOBNRv5THM Hamiltonian
(:py:class:`~pyseobnr.eob.hamiltonian.Ham_align_v5T.Ham_align_DT_C`), see Sec. II A of
[Haberland2025]_.

The adiabatic quadrupolar and octupolar tidal terms are multiplied by effective Love
numbers k_eff (:py:func:`k_eff_amplification`), which describe the enhancement of the
tidal response near the resonances of the l=2 and l=3 f-modes of the stars (dynamical
tides), including the spin-induced shifts of the f-mode frequencies. All quantities are
in units of the total mass M.
"""

from libc.math cimport cos, sin, sqrt, M_PI

import numpy as np
from scipy.special.cython_special cimport fresnel as c_fresnel
from scipy.special import fresnel
from pyseobnr.eob.utils.containers cimport EOBParams


# Perturbative expansion of f(x) around the removable singularity at x = 1
f_keffresonant_pert = (
    np.poly1d(
        [
            -0.007120198902606311,
            0.01122256515775034,
            -0.006944444444444445,
            -0.1157407407407407,
            -0.0833333333333333
        ]
    )
)
# Perturbative expansion of f'(x) around the removable singularity at x = 1
df_keffresonant_pert = (
    np.poly1d(
        [
            0.01919764200071127,
            -0.02848079561042524,
            0.03366769547325102,
            -0.01388888888888889,
            -0.1157407407407407
        ]
    )
)
# Perturbative expansion of f''(x) around the removable singularity at x = 1
# ddf_keffresonant_pert = np.poly1d([0.01919764200071127*4, -0.02848079561042524*3,
#                                    0.03366769547325102*2, -0.01388888888888889])

cdef double pi = M_PI
cdef double _1_sqrt_2pi = 0.3989422804014326779399460599
cdef double _sqrt_pi_3 = sqrt(pi/(3))
cdef double four_sqrt_three_pi = 4./sqrt(3*pi)
cdef double prefactnine = 35840/(27.*sqrt(3*pi))
cdef double prefactfive = 64/(3.*sqrt(3*pi))
cdef double prefact = four_sqrt_three_pi

# =================================================================
#           FUNCTIONS TO INCLUDE DYNAMICAL TIDES AMPLIFICATION
# =================================================================

cpdef double tidal_contribution(EOBParams EOBpars,
                                double r,
                                int num):
    """
    Tidal contribution of one body to the A potential of the Hamiltonian: the sum of the
    quadrupolar (:py:func:`quadru_tidal_contribution`) and octupolar
    (:py:func:`octu_tidal_contribution`) parts, with the dynamical tides of the f-mode
    resonances included through the effective Love numbers (:py:func:`k_eff_amplification`).
    See Eq. (2) of http://arxiv.org/abs/1812.08643 and Sec. II A of [Haberland2025]_.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        double: The tidal contribution A_T to the A potential
    """
    # print(r)
    return quadru_tidal_contribution(EOBpars, r, num) + octu_tidal_contribution(EOBpars, r, num)

cpdef (double, double) tidal_and_d_tidal_contribution(EOBParams EOBpars,
                                                      double r,
                                                      int num):
    """
    Tidal contribution of one body to the A potential and its r-derivative, see
    :py:func:`tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double): A_T, dA_T/dr
    """
    cdef (double, double) quadrus, octus

    quadrus = quadru_and_d_quadru_tidal_contribution(EOBpars, r, num)
    octus = octu_and_d_octu_tidal_contribution(EOBpars, r, num)
    return (quadrus[0] + octus[0], quadrus[1] + octus[1])

cpdef (double, double, double) tidal_and_d_tidal_and_d2_tidal_contribution(EOBParams EOBpars,
                                                                           double r,
                                                                           int num):
    """
    Tidal contribution of one body to the A potential and its first two r-derivatives, see
    :py:func:`tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double, double): A_T, dA_T/dr, d^2A_T/dr^2
    """
    cdef (double, double, double) quadrus, octus

    quadrus = quadru_and_d_quadru_and_d2_quadru_tidal_contribution(EOBpars, r, num)
    octus = octu_and_d_octu_and_d2_octu_tidal_contribution(EOBpars, r, num)
    return (quadrus[0] + octus[0], quadrus[1] + octus[1], quadrus[2] + octus[2])

cpdef double quadru_tidal_contribution(EOBParams EOBpars,
                                       double r,
                                       int num):
    """
    Function to compute the quadrupolar tidal contribution to the radial potential of the Hamiltonian
    in an effective description due to the presence of f-mode resonance: the adiabatic quadrupolar
    tidal term at next-to-next-to-leading PN order, multiplied by the effective Love number of the
    l=2 f-mode (:py:func:`k_eff_amplification`).
    Implements the upper line of eq. (2) of http://arxiv.org/abs/1812.08643

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        double: The quadrupolar contribution to the A potential (0 if lambda2Tidal is 0)
    """
    cdef double X_this, X_other, lambda2Tidal, omega02, sqrteps2, spinshift

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal1
        omega02 = EOBpars.tidal_params.omega02Tidal1
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal1
    elif num == 2:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal2
        omega02 = EOBpars.tidal_params.omega02Tidal2
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal2
    else:
        raise ValueError("num must be either 1 or 2 to specify the object we are investigating!")
    if lambda2Tidal == 0.0:
        return 0.
    return (
        -3.*lambda2Tidal*k_eff_amplification(
            r, omega02, spinshift, sqrteps2, 2
        )*X_other/X_this/r**6*(
            1.+5./2.*X_this/r+(337./28.*X_this**2+X_this/8.+3.)/r**2
        )
    )

cpdef (double, double) quadru_and_d_quadru_tidal_contribution(EOBParams EOBpars,
                                                              double r,
                                                              int num):
    """
    Quadrupolar tidal contribution to the A potential and its r-derivative, see
    :py:func:`quadru_tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double): The contribution and its r-derivative
    """
    cdef double X_this, X_other, lambda2Tidal, omega02, sqrteps2, spinshift

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal1
        omega02 = EOBpars.tidal_params.omega02Tidal1
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal1
    else:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal2
        omega02 = EOBpars.tidal_params.omega02Tidal2
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal2
    if lambda2Tidal == 0.0:
        return (0., 0.)

    cdef double k_eff, dk_eff, r2, NNLO_terms, PN_terms, A_dyn_tides, dA_dyn_tides_dr

    k_eff, dk_eff = k_eff_amplification_and_dk_eff_amplification(r, omega02, spinshift, sqrteps2, 2)
    r2 = r*r

    NNLO_terms = 337./28.*X_this**2 + X_this/8. + 3.
    PN_terms = (1.+5./2.*X_this/r+NNLO_terms/r2)
    A_dyn_tides = -3.*lambda2Tidal*k_eff*X_other/X_this/r**6 * PN_terms
    dA_dyn_tides_dr = (
        (dk_eff/k_eff - 6./r - (5./2.*X_this/r2 + 2.*NNLO_terms / r**3) / PN_terms) * A_dyn_tides
    )
    return (A_dyn_tides, dA_dyn_tides_dr)

cpdef (double, double, double) quadru_and_d_quadru_and_d2_quadru_tidal_contribution(EOBParams EOBpars,
                                                                                    double r,
                                                                                    int num):
    """
    Quadrupolar tidal contribution to the A potential and its first two r-derivatives, see
    :py:func:`quadru_tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double, double): The contribution, its first and its second r-derivative
    """
    cdef double X_this, X_other, lambda2Tidal, omega02, sqrteps2, spinshift

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal1
        omega02 = EOBpars.tidal_params.omega02Tidal1
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal1
    else:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda2Tidal = EOBpars.tidal_params.lambda2Tidal2
        omega02 = EOBpars.tidal_params.omega02Tidal2
        sqrteps2 = EOBpars.tidal_params.sqrtepsilon2Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega02Tidal2
    if lambda2Tidal == 0.0:
        return (0., 0., 0.)

    cdef double k_eff, dk_eff, r2, NNLO_terms, PN_terms, A_dyn_tides, dA_dyn_tides_dr
    cdef double d2A_dyn_tides_dr2, deriv_terms

    k_eff, dk_eff, ddk_eff = (
        k_eff_amplification_and_dk_eff_amplification_and_ddk_eff_amplifcation(
            r, omega02, spinshift, sqrteps2, 2
        )
    )
    r2 = r*r

    NNLO_terms = 337./28.*X_this**2 + X_this/8. + 3.
    PN_terms = (1.+5./2.*X_this/r+NNLO_terms/r2)
    A_dyn_tides = -3.*lambda2Tidal*k_eff*X_other/X_this/r**6 * PN_terms
    deriv_terms = (dk_eff/k_eff - 6./r - (5./2.*X_this/r2 + 2.*NNLO_terms / r**3) / PN_terms)
    dA_dyn_tides_dr = deriv_terms * A_dyn_tides
    d2A_dyn_tides_dr2 = (
        (
            deriv_terms**2
            + ddk_eff/k_eff
            - (dk_eff/k_eff)**2
            + (6. + (5.*X_this/r + 6.*NNLO_terms/r2) / PN_terms) /r2
            - (5./2.*X_this/r2 + 2.*NNLO_terms / r**3)**2
            / PN_terms**2
        )
        * A_dyn_tides
    )
    return (A_dyn_tides, dA_dyn_tides_dr, d2A_dyn_tides_dr2)


cpdef double octu_tidal_contribution(EOBParams EOBpars,
                                     double r,
                                     int num):
    """
    Function to compute the octupolar tidal contribution to the radial potential of the Hamiltonian
    in an effective description due to the presence of f-mode resonance: the adiabatic octupolar
    tidal term at next-to-next-to-leading PN order, multiplied by the effective Love number of the
    l=3 f-mode (:py:func:`k_eff_amplification`).
    Implements the lower line of eq. (2) of http://arxiv.org/abs/1812.08643

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        double: The octupolar contribution to the A potential (0 if lambda3Tidal is 0)
    """
    cdef double X_this, X_other, lambda3Tidal, omega03, sqrteps3, spinshift

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal1
        omega03 = EOBpars.tidal_params.omega03Tidal1
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal1
    elif num == 2:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal2
        omega03 = EOBpars.tidal_params.omega03Tidal2
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal2
    else:
        raise ValueError("num must be either 1 or 2 to specify the object we are investigating!")
    if lambda3Tidal == 0.0:
        return 0.
    return (
        -15.*lambda3Tidal*k_eff_amplification(
            r, omega03, spinshift, sqrteps3, 3
        )*X_other/X_this/r**8*(
            1.+(-2. + 15./2.*X_this)/r+ (8./3. - 311./24.*X_this + 110.*X_this**2/3.)/r**2
        )
    )

cpdef (double, double) octu_and_d_octu_tidal_contribution(EOBParams EOBpars,
                                                          double r,
                                                          int num):
    """
    Octupolar tidal contribution to the A potential and its r-derivative, see
    :py:func:`octu_tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double): The contribution and its r-derivative
    """
    cdef double X_this, X_other, lambda3Tidal, omega03, sqrteps3

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal1
        omega03 = EOBpars.tidal_params.omega03Tidal1
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal1
    elif num == 2:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal2
        omega03 = EOBpars.tidal_params.omega03Tidal2
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal2
    else:
        raise ValueError("num must be either 1 or 2 to specify the object we are investigating!")
    if lambda3Tidal == 0.0:
        return (0., 0.)

    cdef double k_eff, dk_eff, r2, NNLO_terms, PN_terms, A_dyn_tides, dA_dyn_tides_dr

    k_eff, dk_eff = k_eff_amplification_and_dk_eff_amplification(r, omega03, spinshift, sqrteps3, 3)
    r2 = r*r

    NNLO_terms = (8./3. - 311./24.*X_this + 110.*X_this**2/3.)
    PN_terms = (1. + (-2. + 15./2.*X_this)/r + NNLO_terms/r2)
    A_dyn_tides = -15.*lambda3Tidal*k_eff*X_other/X_this/r**8 * PN_terms
    dA_dyn_tides_dr = (
        (dk_eff/k_eff - 8./r - ((15./2.*X_this - 2.)/r2 + 2.*NNLO_terms / r**3) / PN_terms) * A_dyn_tides
    )
    return (A_dyn_tides, dA_dyn_tides_dr)

cpdef (double, double, double) octu_and_d_octu_and_d2_octu_tidal_contribution(EOBParams EOBpars,
                                                                              double r,
                                                                              int num):
    """
    Octupolar tidal contribution to the A potential and its first two r-derivatives, see
    :py:func:`octu_tidal_contribution`.

    Args:
        EOBpars (EOBParams): The EOB parameters, with the tidal parameters normalized by
            the total mass (see :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt`)
        r (double): The EOB separation in units of the total mass, r/M
        num (int): 1 for the contribution of the primary, 2 for that of the secondary

    Returns:
        (double, double, double): The contribution, its first and its second r-derivative
    """
    cdef double X_this, X_other, lambda3Tidal, omega03, sqrteps3, spinshift

    if num == 1:
        X_this = EOBpars.p_params.X_1
        X_other = EOBpars.p_params.X_2
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal1
        omega03 = EOBpars.tidal_params.omega03Tidal1
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal1
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal1
    elif num == 2:
        X_this = EOBpars.p_params.X_2
        X_other = EOBpars.p_params.X_1
        lambda3Tidal = EOBpars.tidal_params.lambda3Tidal2
        omega03 = EOBpars.tidal_params.omega03Tidal2
        sqrteps3 = EOBpars.tidal_params.sqrtepsilon3Tidal2
        spinshift = EOBpars.tidal_params.spinshiftomega03Tidal2
    else:
        raise ValueError("num must be either 1 or 2 to specify the object we are investigating!")
    if lambda3Tidal == 0.0:
        return (0., 0., 0.)

    cdef double k_eff, dk_eff, r2, NNLO_terms, PN_terms, A_dyn_tides, dA_dyn_tides_dr
    cdef double d2A_dyn_tides_dr2, deriv_terms

    k_eff, dk_eff, ddk_eff = (
        k_eff_amplification_and_dk_eff_amplification_and_ddk_eff_amplifcation(
            r, omega03, spinshift, sqrteps3, 3
        )
    )
    r2 = r*r

    NNLO_terms = (8./3. - 311./24.*X_this + 110.*X_this**2/3)
    PN_terms = (1. + (-2. + 15./2.*X_this)/r + NNLO_terms/r2)
    A_dyn_tides = -15.*lambda3Tidal*k_eff*X_other/X_this/r**8 * PN_terms
    deriv_terms = (dk_eff/k_eff - 8./r - ((15./2.*X_this - 2.)/r2 + 2.*NNLO_terms / r**3) / PN_terms)
    dA_dyn_tides_dr = deriv_terms * A_dyn_tides

    d2A_dyn_tides_dr2 = (
        (
            deriv_terms**2
            + ddk_eff/k_eff
            - (dk_eff/k_eff)**2
            + (8. + ((15.*X_this - 4.)/r + 6.*NNLO_terms/r2) / PN_terms) /r2
            - ((15./2.*X_this - 2.)/r2 + 2.*NNLO_terms / r**3)**2
            / PN_terms**2
        )
        * A_dyn_tides
    )
    return (A_dyn_tides, dA_dyn_tides_dr, d2A_dyn_tides_dr2)

# =================================================================
#                        k_eff COMPUTATIONS
# =================================================================

cpdef double k_eff_amplification(double r, double omega_l, double spinshift, double sqrt_eps_l, int l):
    """
    Function to compute the enhancement of kltidal due to the presence of f-mode resonance,
    i.e. the effective Love number k_eff, in units of the adiabatic Love number.
    Implements (11) of https://arxiv.org/pdf/1702.02053.pdf (note typo: mOmega^2->(mOmega)^2),
    including the spin-induced shift of the f-mode frequency (http://arxiv.org/abs/2103.06100):
    k_eff = a + b [f(x) + (1 - spinshift/omega_l) sqrt(pi/3) / sqrt_eps_l x^2 Q(that)]
    with (a, b) = (1/4, 3/4) for l=2 and (3/8, 5/8) for l=3,
    x = (omega_l + spinshift) / (l Omega) (:py:func:`x_func_spin`), the Keplerian orbital
    frequency Omega = r^(-3/2), f(x) (:py:func:`f_spin`), that (:py:func:`that_func`) and
    Q(that) (:py:func:`Q_mix_v2`). Away from the resonance (x >> 1) k_eff tends to 1.
    Near resonance (abs(x-1) < 1e-2) f(x) and f'(x) are replaced by a perturbative expansion.
    Expected numerical precision: relative error of f 1e-10 (normal and perturbative),
    of f' 1e-8 (normal) and 1e-10 (perturbative).

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The angular frequency of the l-pole f-mode of the non-rotating star,
            in units of the total mass, omega_l_phys*M (0 for adiabatic tides)
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass
        sqrt_eps_l (double): The square-root of the l-mode perturbation parameter in the
            two-timescale expansion, see eq. (6.43) of http://arxiv.org/abs/1608.01907
        l (int): The multipole of the tidal contribution, 2 or 3

    Returns:
        double: k_eff (1 if omega_l is 0)
    """
    cdef double a, b, x, x2, x53, that, shiftrel, k_eff

    if omega_l == 0.:
        return 1.
    if l==2:
        a = 1./4
        b = 3./4
    elif l==3:
        a = 3./8
        b = 5./8
    else:
        raise ValueError("Only quadru- and octoupolar dynamical tides implemented: Choose l=2 or l=3!")
    x = x_func_spin(r, omega_l, spinshift, l)
    x2 = x*x
    x53 = x**(5./3.)

    shiftrel = spinshift/omega_l

    that = that_func(sqrt_eps_l, x53)
    k_eff = a + b * (f_spin(x, x2, x53, omega_l, spinshift)
                     + (1. - shiftrel) * _sqrt_pi_3/sqrt_eps_l*x2*Q_mix_v2(that))
    return k_eff

# This function does exactly the same as the LAL counterpart
cpdef double dk_eff_amplification(double r, double omega_l, double spinshift, double sqrt_eps_l, int l):
    """
    Function to compute the r-derivative of the effective Love number k_eff, see
    :py:func:`k_eff_amplification`.

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The angular frequency of the l-pole f-mode of the non-rotating star,
            in units of the total mass, omega_l_phys*M (0 for adiabatic tides)
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass
        sqrt_eps_l (double): The square-root of the l-mode perturbation parameter in the
            two-timescale expansion, see eq. (6.43) of http://arxiv.org/abs/1608.01907
        l (int): The multipole of the tidal contribution, 2 or 3

    Returns:
        double: dk_eff/dr (0 if omega_l is 0)
    """

    if omega_l == 0.:
        return 0.

    cdef double b, x, x2, x53, that
    cdef double x_r, that_x, resonant_term_x, shiftrel
    cdef double _cos_fact, _sin_fact, fresnel_term, fresnel_term_that, prefac, k_eff_r

    if l==2:
        b = 3./4
    elif l==3:
        b = 5./8
    else:
        raise ValueError("Only quadru- and octoupolar dynamical tides implemented: Choose l=2 or l=3!")
    x = x_func_spin(r, omega_l, spinshift, l)
    x_r = 3./2*x/r
    x2 = x*x
    x53 = x**(5./3.)

    shiftrel = spinshift/omega_l

    that = that_func(sqrt_eps_l, x53)
    that_x = -8./3./sqrt_eps_l * x53/x

    resonant_term_x = df_spin(x, x2, x53, omega_l, spinshift)

    fresnel_term, fresnel_term_that = dQ_dthat_and_Q_v2(that)

    prefac = (1.-shiftrel) * _sqrt_pi_3/sqrt_eps_l

    k_eff_r = b * (resonant_term_x + prefac*(x2*fresnel_term_that*that_x + 2*x*fresnel_term)) * x_r

    return k_eff_r

# This function does exactly the same as the LAL counterpart
cpdef (double, double) k_eff_amplification_and_dk_eff_amplification(
    double r,
    double omega_l,
    double spinshift,
    double sqrt_eps_l,
    int l
):
    """
    Function to compute the effective Love number k_eff and its r-derivative, see
    :py:func:`k_eff_amplification`.

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The angular frequency of the l-pole f-mode of the non-rotating star,
            in units of the total mass, omega_l_phys*M (0 for adiabatic tides)
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass
        sqrt_eps_l (double): The square-root of the l-mode perturbation parameter in the
            two-timescale expansion, see eq. (6.43) of http://arxiv.org/abs/1608.01907
        l (int): The multipole of the tidal contribution, 2 or 3

    Returns:
        (double, double): k_eff, dk_eff/dr
    """
    cdef double a, b, x, x2, x53, that
    cdef double x_r, that_x, resonant_term_x, shiftrel
    cdef double _cos_fact, _sin_fact, fresnel_term, fresnel_term_that, prefac, k_eff_r
    if omega_l == 0.:
        return (1., 0.)

    if l==2:
        a = 1./4
        b = 3./4
    elif l==3:
        a = 3./8
        b = 5./8
    else:
        raise ValueError("Only quadru- and octoupolar dynamical tides implemented: Choose l=2 or l=3!")
    x = x_func_spin(r, omega_l, spinshift, l)
    x_r = 3./2.*x/r
    x2 = x*x
    x53 = x**(5./3.)

    shiftrel = spinshift/omega_l

    that = that_func(sqrt_eps_l, x53)
    that_x = -8./3./sqrt_eps_l * x53/x

    resonant_term = f_spin(x, x2, x53, omega_l, spinshift)
    resonant_term_x = df_spin(x, x2, x53, omega_l, spinshift)  # df/dx

    fresnel_term, fresnel_term_that = dQ_dthat_and_Q_v2(that)

    prefac = (1.-shiftrel) * _sqrt_pi_3/sqrt_eps_l

    k_eff = a + b * (resonant_term + prefac*x2*fresnel_term)

    k_eff_r = b * (resonant_term_x + prefac*(x2*fresnel_term_that*that_x + 2*x*fresnel_term)) * x_r

    return (k_eff, k_eff_r)

# This function does exactly the same as the LAL counterpart
cpdef (double, double, double) k_eff_amplification_and_dk_eff_amplification_and_ddk_eff_amplifcation(
    double r,
    double omega_l,
    double spinshift,
    double sqrt_eps_l,
    int l
):
    """
    Function to compute the effective Love number k_eff and its first two r-derivatives, see
    :py:func:`k_eff_amplification`. The second derivative is computed by a finite difference
    of :py:func:`dk_eff_amplification` with a relative step of 1e-6 in r.

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The angular frequency of the l-pole f-mode of the non-rotating star,
            in units of the total mass, omega_l_phys*M (0 for adiabatic tides)
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass
        sqrt_eps_l (double): The square-root of the l-mode perturbation parameter in the
            two-timescale expansion, see eq. (6.43) of http://arxiv.org/abs/1608.01907
        l (int): The multipole of the tidal contribution, 2 or 3

    Returns:
        (double, double, double): k_eff, dk_eff/dr, d^2k_eff/dr^2
    """
    cdef double a, b, x, x2, x53, that
    cdef double x_r, that_x, resonant_term_x, shiftrel
    cdef double _cos_fact, _sin_fact, fresnel_term, fresnel_term_that, prefac, k_eff_r
    cdef double k_eff_diff

    if omega_l == 0.:
        return (1., 0., 0.)

    if l==2:
        a = 1./4
        b = 3./4
    elif l==3:
        a = 3./8
        b = 5./8
    else:
        raise ValueError("Only quadru- and octoupolar dynamical tides implemented: Choose l=2 or l=3!")
    x = x_func_spin(r, omega_l, spinshift, l)
    x_r = 3./2*x/r  # dx/dr
    x2 = x*x
    x53 = x**(5./3.)

    shiftrel = spinshift/omega_l

    that = that_func(sqrt_eps_l, x53)
    that_x = -8./3./sqrt_eps_l * x53/x  # dthat/dx

    resonant_term = f_spin(x, x2, x53, omega_l, spinshift)
    resonant_term_x = df_spin(x, x2, x53, omega_l, spinshift)  # df/dx

    fresnel_term, fresnel_term_that = dQ_dthat_and_Q_v2(that)

    prefac = (1.-shiftrel) * _sqrt_pi_3/sqrt_eps_l

    k_eff = a + b * (resonant_term + prefac*x2*fresnel_term)

    k_eff_r = b * (resonant_term_x + prefac*(x2*fresnel_term_that*that_x + 2.*x*fresnel_term)) * x_r

    k_eff_diff = dk_eff_amplification(r*(1.+1e-6), omega_l, spinshift, sqrt_eps_l, l)

    k_eff_rr = (k_eff_diff - k_eff_r)*1e6/r  # Numerical derivative is much faster and equivalent

    return (k_eff, k_eff_r, k_eff_rr)

cpdef double that_func(double sqrt_eps, double x53):
    """
    Rescaled time to the resonance of the two-timescale expansion,
    that = 8 (1 - x^(5/3)) / (5 sqrt_eps), which vanishes at the resonance x = 1 and is
    negative before it.

    Args:
        sqrt_eps (double): The square-root of the perturbation parameter of the l-mode
        x53 (double): x^(5/3), see :py:func:`x_func_spin`

    Returns:
        double: that
    """
    return 8./(5*sqrt_eps)*(1.-x53)

cpdef double Q(double that):
    """
    Q(that) = cos(3 that^2/8) (1 + 2 S) - sin(3 that^2/8) (1 + 2 C), with the Fresnel integrals
    S and C evaluated at that / (2 sqrt(pi/3)), describes the resonant part of k_eff.
    For that <= -26 its asymptotic expansion -4/sqrt(3 pi)/that is used, with a linear
    transition in [-26, -25].
    Not used by the model, superseded by :py:func:`Q_mix_v2`.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        double: Q(that)
    """
    cdef double S, C, approximation, exact
    if that <= -26:
        return -four_sqrt_three_pi/that
    if that <= -25:
        approximation = -four_sqrt_three_pi/that
        S, C = fresnel(0.5*that/_sqrt_pi_3)
        exact = cos(3./8*that**2)*(1+2*S) - sin(3./8*that**2)*(1+2*C)
        return (-25 - that) * approximation + (that + 26) * exact
    else:
        S, C = fresnel(0.5*that/_sqrt_pi_3)
        return cos(3./8*that**2)*(1+2*S) - sin(3./8*that**2)*(1+2*C)

cpdef double Q_mix(double that):
    """
    Q(that) as in :py:func:`Q`, with a cosine transition to the asymptotic expansion in
    [-45, -44].
    Not used by the model, superseded by :py:func:`Q_mix_v2`.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        double: Q(that)
    """
    # We choose a cosine transition for smoothness of the function, and the
    # transition interval [-45, -44] is chosen such that:
    # Max. relative error of Q: <1.422923101003295e-06
    # Max. absolute error of Q: <4.2135928007142054e-08
    # Max. relative error of dQ/dthat: <1e-4
    # Max. absolute error of dQ/dthat: <1e-7
    cdef double S, C, approximation, exact
    if that <= -45:
        return -four_sqrt_three_pi/that
    if that <= -44:  # PLS CHECK
        approximation = -four_sqrt_three_pi/that
        S, C = fresnel(0.5*that/_sqrt_pi_3)
        exact = cos(3./8*that**2)*(1+2*S) - sin(3./8*that**2)*(1+2*C)
        return (.5 - .5*cos(pi*(-44 - that))) * approximation + (.5 - .5*cos(pi*(that + 45))) * exact
    else:
        S, C = fresnel(0.5*that/_sqrt_pi_3)
        return cos(3./8*that**2)*(1+2*S) - sin(3./8*that**2)*(1+2*C)

cpdef double Q_mix_v2(double that):
    """
    Q(that) = cos(3 that^2/8) (1 + 2 S) - sin(3 that^2/8) (1 + 2 C), with the Fresnel integrals
    S and C evaluated at that / (2 sqrt(pi/3)), describes the resonant part of k_eff.
    For abs(that) >= 10 the asymptotic expansions before (up to that^-9) and after the resonance
    (including the oscillating term 2 sqrt(2) cos(3 that^2/8 + pi/4)) are used, with cosine
    transitions in [-10, -9] and [9, 10].
    This is the version used in :py:func:`k_eff_amplification`.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        double: Q(that)
    """
    # We choose a cosine transition for smoothness of the function, and the
    # transition interval [-45, -44] is chosen such that:
    # Max. relative error of Q: <1.422923101003295e-06
    # Max. absolute error of Q: <4.2135928007142054e-08
    # Max. relative error of dQ/dthat: <1e-4
    # Max. absolute error of dQ/dthat: <1e-7
    cdef double inv_t, inv_t2, inv_t4, inv_t5, inv_t9
    cdef double S, C, approximation, exact
    if that <= -10.0:
        # Here we use the Taylor expansion in the beginning
        inv_t = 1.0 / that
        inv_t2 = inv_t * inv_t
        inv_t4 = inv_t2 * inv_t2
        inv_t5 = inv_t4 * inv_t
        inv_t9 = inv_t5 * inv_t4
        return -prefact*inv_t + prefactfive*inv_t5 - prefactnine*inv_t9
    if that <= -9.0:
        # Here we transition to the full equation
        inv_t = 1.0 / that
        inv_t2 = inv_t * inv_t
        inv_t4 = inv_t2 * inv_t2
        inv_t5 = inv_t4 * inv_t
        inv_t9 = inv_t5 * inv_t4
        approximation = -prefact*inv_t + prefactfive*inv_t5 - prefactnine*inv_t9
        c_fresnel(0.5*that/_sqrt_pi_3, &S, &C)
        exact = cos(3./8*that**2)*(1.+2.*S) - sin(3./8*that**2)*(1.+2.*C)
        return (.5 + .5*cos(pi*(that + 10.))) * approximation + (.5 - .5*cos(pi*(that + 10.))) * exact
    if that <= 9.0:
        # Here we use the full equation
        c_fresnel(0.5*that/_sqrt_pi_3, &S, &C)
        return cos(3./8*that**2)*(1.+2.*S) - sin(3./8*that**2)*(1.+2.*C)
    if that <= 10.0:
        # Here we transition to the Taylor expansion in the end
        approximation = (-prefact/that + prefactfive/that**5 - prefactnine/that**9
                         + 2*sqrt(2)*cos(3*that**2/8 + pi/4))
        c_fresnel(0.5*that/_sqrt_pi_3, &S, &C)
        exact = cos(3./8*that**2)*(1.+2.*S) - sin(3./8*that**2)*(1.+2.*C)
        return (.5 + .5*cos(pi*(that - 9.))) * exact + (.5 - .5*cos(pi*(that - 9.))) * approximation
    else:
        # Here we use the Taylor expansion in the end
        return (-prefact/that + prefactfive/that**5 - prefactnine/that**9
                + 2*sqrt(2)*cos(3*that**2/8 + pi/4))

cpdef double dQ_dthat(double that):
    """
    Derivative dQ/dthat of :py:func:`Q_mix`.
    Not used by the model, superseded by :py:func:`dQ_dthat_and_Q_v2`.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        double: dQ/dthat
    """
    # REDUNDANT
    # This is a legacy function which is not being used
    # in the computation
    if that <= -45:
        return four_sqrt_three_pi/that**2

    cdef double S, C
    cdef double fresnel_arg, sincosarg
    cdef double cos_fact, sin_fact

    cdef double approximation, exact, d_approximation, d_exact

    cdef double fresnel_term_that

    if that <= -44:

        approximation = -four_sqrt_three_pi/that
        d_approximation = four_sqrt_three_pi/that**2

        fresnel_arg = 0.5*that/_sqrt_pi_3
        S, C = fresnel(fresnel_arg)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        exact = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        d_exact = -3./4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        return pi/2*(
            sin(pi*(that + 45))*exact - sin(pi*(-that - 55))*approximation
            ) + (.5 - .5*cos(pi*(-44 - that))) * d_approximation + (.5 - .5*cos(pi*(that + 45))) * d_exact

    else:
        fresnel_arg = 0.5*that/_sqrt_pi_3
        S, C = fresnel(fresnel_arg)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        fresnel_term_that = -3/4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        return fresnel_term_that

cpdef (double, double) dQ_dthat_and_Q(that):
    """
    Q(that) and its derivative, with the transition of :py:func:`Q_mix`.
    Not used by the model, superseded by :py:func:`dQ_dthat_and_Q_v2`.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        (double, double): Q, dQ/dthat
    """
    if that <= -45:
        return (-four_sqrt_three_pi/that, four_sqrt_three_pi/that**2)

    cdef double S, C
    cdef double fresnel_arg, sincosarg
    cdef double cos_fact, sin_fact

    cdef double approximation, exact, d_approximation, d_exact
    cdef double transition, d_transition

    cdef double fresnel_term, fresnel_term_that
    if that <= -44:
        approximation = -four_sqrt_three_pi/that
        d_approximation = four_sqrt_three_pi/that**2

        fresnel_arg = 0.5*that/_sqrt_pi_3
        S, C = fresnel(fresnel_arg)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        exact = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        d_exact = -3/4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        d_transition = (
            pi/2*(sin(pi*(that + 45))*exact - sin(pi*(-that - 44))*approximation)
            + (.5 - .5*cos(pi*(-44 - that)))
            * d_approximation
            + (.5 - .5*cos(pi*(that + 45)))
            * d_exact
        )
        transition = (.5 - .5*cos(pi*(-44 - that))) * approximation + (.5 - .5*cos(pi*(that + 45))) * exact
        return (transition, d_transition)

    else:
        fresnel_arg = 0.5*that/_sqrt_pi_3
        S, C = fresnel(fresnel_arg)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        fresnel_term = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        fresnel_term_that = -3/4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        return (fresnel_term, fresnel_term_that)

cpdef (double, double) dQ_dthat_and_Q_v2(that):

    """
    Q(that) and its derivative, with the asymptotic expansions and transitions of
    :py:func:`Q_mix_v2`. This is the version used for the r-derivatives of k_eff.

    Args:
        that (double): The rescaled time to the resonance, see :py:func:`that_func`

    Returns:
        (double, double): Q, dQ/dthat
    """
    cdef double Q, dQ
    cdef double inv_t, inv_t2, inv_t4, inv_t5, inv_t6, inv_t9, inv_t10

    cdef double S, C
    cdef double fresnel_arg, sincosarg
    cdef double cos_fact, sin_fact

    cdef double approximation, exact, d_approximation, d_exact
    cdef double transition, d_transition

    cdef double fresnel_term, fresnel_term_that

    if that <= -10.0:
        inv_t = 1.0 / that
        inv_t2 = inv_t * inv_t
        inv_t4 = inv_t2 * inv_t2
        inv_t5 = inv_t4 * inv_t
        inv_t6 = inv_t4 * inv_t2
        inv_t9 = inv_t5 * inv_t4
        inv_t10 = inv_t5 * inv_t5
        Q = -prefact*inv_t + prefactfive*inv_t5 - prefactnine*inv_t9
        dQ = +prefact*inv_t2 -5*prefactfive*inv_t6 + 9*prefactnine*inv_t10
        return (Q, dQ)

    if that <= -9.0:
        inv_t = 1.0 / that
        inv_t2 = inv_t * inv_t
        inv_t4 = inv_t2 * inv_t2
        inv_t5 = inv_t4 * inv_t
        inv_t6 = inv_t4 * inv_t2
        inv_t9 = inv_t5 * inv_t4
        inv_t10 = inv_t5 * inv_t5
        approximation = -prefact*inv_t + prefactfive*inv_t5 - prefactnine*inv_t9
        d_approximation = +prefact*inv_t2 -5*prefactfive*inv_t6 + 9*prefactnine*inv_t10

        fresnel_arg = 0.5*that/_sqrt_pi_3
        c_fresnel(fresnel_arg, &S, &C)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        exact = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        d_exact = -3/4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        d_transition = (pi/2.*(-sin(pi*(that + 10))*approximation
                               + sin(pi*(that + 10))*exact)
                        + (.5 + .5*cos(pi*(that + 10))) * d_approximation
                        + (.5 - .5*cos(pi*(that + 10))) * d_exact)
        transition = (.5 + .5*cos(pi*(that + 10))) * approximation + (.5 - .5*cos(pi*(that + 10))) * exact
        return (transition, d_transition)
    if that <= 9.0:
        fresnel_arg = 0.5*that/_sqrt_pi_3
        c_fresnel(fresnel_arg, &S, &C)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        fresnel_term = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        fresnel_term_that = -3/4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        return (fresnel_term, fresnel_term_that)
    if that <= 10.0:
        approximation = (-prefact/that + prefactfive/that**5 - prefactnine/that**9
                         + 2.*sqrt(2)*cos(3.*that**2./8. + pi/4))
        d_approximation = (prefact/that**2 - 5*prefactfive/that**6 + 9*prefactnine/that**10
                           - 3./sqrt(2)*sin(3*that**2/8 + pi/4)*that)

        fresnel_arg = 0.5*that/_sqrt_pi_3
        c_fresnel(fresnel_arg, &S, &C)
        sincosarg = 3./8*that**2
        cos_fact = cos(sincosarg)
        sin_fact = sin(sincosarg)
        exact = cos_fact*(1+2*S) - sin_fact*(1+2*C)  # Q(x)
        d_exact = -3./4. * that * (cos_fact*(1+2*C) + sin_fact*(1+2*S))  # dQ/dthat
        d_transition = (pi/2*(-sin(pi*(that - 9))*exact
                              + sin(pi*(that - 9))*approximation)
                        + (.5 + .5*cos(pi*(that - 9))) * d_exact
                        + (.5 - .5*cos(pi*(that - 9))) * d_approximation)
        transition = (.5 + .5*cos(pi*(that - 9))) * exact + (.5 - .5*cos(pi*(that - 9))) * approximation
        return (transition, d_transition)
    else:
        Q = (-prefact/that + prefactfive/that**5 - prefactnine/that**9
             + 2*sqrt(2)*cos(3*that**2/8 + pi/4))
        dQ = (prefact/that**2 - 5*prefactfive/that**6 + 9*prefactnine/that**10
              - 3/sqrt(2)*sin(3*that**2/8 + pi/4)*that)
        return (Q, dQ)

cpdef double x_func(double r, double omega_l, int l):
    """
    Ratio of the f-mode frequency to l times the Keplerian orbital frequency r^(-3/2),
    x = omega_l r^(3/2) / l, without the spin-induced shift.
    Not used by the model, see :py:func:`x_func_spin`.

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The f-mode angular frequency, in units of the total mass
        l (int): The multipole, 2 or 3

    Returns:
        double: x
    """
    return omega_l/l*r**(3./2)

cpdef double x_func_spin(double r, double omega_l, double spinshift, int l):
    """
    Ratio of the spin-shifted f-mode frequency to l times the Keplerian orbital frequency
    r^(-3/2), x = (omega_l + spinshift) r^(3/2) / l. The resonance is at x = 1, and x > 1
    before it.

    Args:
        r (double): The EOB separation in units of the total mass, r/M
        omega_l (double): The f-mode angular frequency, in units of the total mass
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass
        l (int): The multipole, 2 or 3

    Returns:
        double: x
    """
    return (omega_l + spinshift)/l*r**(3./2)

cpdef double f(double x, double x2, double x53):
    """
    Non-resonant part of the effective Love number without spin shift,
    f(x) = x^2 (1 / (x^2 - 1) + 5 / (6 (1 - x^(5/3)))), regular at x = 1, where the
    perturbative expansion ``f_keffresonant_pert`` is used for abs(x - 1) < 1e-2.
    Not used by the model, see :py:func:`f_spin`.

    Args:
        x (double): See :py:func:`x_func_spin`
        x2 (double): x^2
        x53 (double): x^(5/3)

    Returns:
        double: f(x)
    """
    if abs(x-1.) < 1e-2:
        return f_keffresonant_pert(x-1.)
    else:
        return x2*(1./(x2-1.)+5./6/(1.-x53))

cpdef double df(double x, double x2, double x53):
    """
    Derivative df/dx of :py:func:`f`, with the perturbative expansion
    ``df_keffresonant_pert`` for abs(x - 1) < 1e-2.
    Not used by the model, see :py:func:`df_spin`.

    Args:
        x (double): See :py:func:`x_func_spin`
        x2 (double): x^2
        x53 (double): x^(5/3)

    Returns:
        double: df/dx
    """
    if abs(x-1.) < 1e-2:
        return df_keffresonant_pert(x-1.)
    else:
        return 2.*x*(-1./(x2 - 1.)/(x2 - 1.) + 5./6.*(1. - 1./6.*x53)/(1. - x53)/(1. - x53))

cpdef double f_spin_pert(double z, double omegal, double spinshift):
    """
    Expansion of :py:func:`f_spin` to fourth order in z = x - 1 around the removable
    singularity at the resonance x = 1.

    Args:
        z (double): x - 1
        omegal (double): The f-mode angular frequency, in units of the total mass
        spinshift (double): The spin-induced shift of omegal, in units of the total mass

    Returns:
        double: f(x)
    """
    cdef double[5] p
    p[0] = -0.08333333333333333*((omegal - 3*spinshift)*(omegal - spinshift))/omegal**2
    p[1] = (
        -0.004629629629629629*(
            (omegal - spinshift)*(25*omegal**2 - 54*omegal*spinshift - 27*spinshift**2)
        )/omegal**3
    )
    p[2] = (
        -0.006944444444444444*(
            omegal**4 + 8*omegal**3*spinshift - 18*omegal**2*spinshift**2 + 9*spinshift**4
        )/omegal**4
    )
    p[3] = (
        (
            (omegal - spinshift)*(1309*omegal**4 - 7290*omegal**2*spinshift**2 + 3645*spinshift**4)
        )/(
            116640.*omegal**5
        )
    )
    p[4] = ((omegal - spinshift)*(-1661*omegal**5 + 3645*omegal**4*spinshift + 7290*omegal**3*spinshift**2
                                  - 7290*omegal**2*spinshift**3 - 3645*omegal*spinshift**4
                                  + 3645*spinshift**5))/(233280.*omegal**6)
    return (((p[4]*z + p[3])*z + p[2])*z + p[1])*z + p[0]

cpdef double df_spin_pert(double z, double omegal, double spinshift):
    """
    Derivative df/dx of :py:func:`f_spin_pert`.

    Args:
        z (double): x - 1
        omegal (double): The f-mode angular frequency, in units of the total mass
        spinshift (double): The spin-induced shift of omegal, in units of the total mass

    Returns:
        double: df/dx
    """
    cdef double[4] p
    p[0] = (
        -0.004629629629629629*(
            (omegal - spinshift)*(25*omegal**2 - 54*omegal*spinshift - 27*spinshift**2)
        )/omegal**3
    )
    p[1] = (
        2*(
            -0.006944444444444444*(
                omegal**4 + 8*omegal**3*spinshift - 18*omegal**2*spinshift**2 + 9*spinshift**4
            )/omegal**4
        )
    )
    p[2] = (
        3*(
            (omegal - spinshift)*(1309*omegal**4 - 7290*omegal**2*spinshift**2 + 3645*spinshift**4)
        )/(
            116640.*omegal**5
        )
    )
    p[3] = 4*((omegal - spinshift)*(-1661*omegal**5 + 3645*omegal**4*spinshift
                                    + 7290*omegal**3*spinshift**2 - 7290*omegal**2*spinshift**3
                                    - 3645*omegal*spinshift**4 + 3645*spinshift**5))/(233280.*omegal**6)
    return ((p[3]*z + p[2])*z + p[1])*z + p[0]

cpdef double f_spin(double x, double x2, double x53, double omega_l, double spinshift):
    """
    Non-resonant part f(x) of the effective Love number with the spin-shifted f-mode
    frequency, see :py:func:`k_eff_amplification`. It is regular at the resonance x = 1,
    where the expansion :py:func:`f_spin_pert` is used for abs(x - 1) < 1e-2.

    Args:
        x (double): See :py:func:`x_func_spin`
        x2 (double): x^2
        x53 (double): x^(5/3)
        omega_l (double): The f-mode angular frequency, in units of the total mass
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass

    Returns:
        double: f(x)
    """
    if abs(x-1.) < 1e-2:
        return f_spin_pert(x-1., omega_l, spinshift)
    else:
        return (
            (
                (
                    -omega_l + spinshift
                )*x2*(
                    5/(omega_l*(-1 + x53)) + 6./(omega_l + spinshift*(-1 + x)**2 - omega_l*x2)
                )
            )/6.
        )

cpdef double df_spin(double x, double x2, double x53, double omega_l, double spinshift):
    """
    Derivative df/dx of :py:func:`f_spin`, with the expansion :py:func:`df_spin_pert` for
    abs(x - 1) < 1e-2.

    Args:
        x (double): See :py:func:`x_func_spin`
        x2 (double): x^2
        x53 (double): x^(5/3)
        omega_l (double): The f-mode angular frequency, in units of the total mass
        spinshift (double): The spin-induced shift of omega_l, in units of the total mass

    Returns:
        double: df/dx
    """
    if abs(x-1.) < 1e-2:
        return df_spin_pert(x-1., omega_l, spinshift)
    else:
        return (
            (
                (
                    -omega_l + spinshift
                )*x*(
                    (-25*x53)/(3.*omega_l*(-1 + x53)**2)
                    + (
                        12*x*(spinshift + omega_l*x - spinshift*x)
                    )/(
                        omega_l + spinshift*(-1 + x)**2 - omega_l*x2
                    )**2
                    + 2*(5/(omega_l*(-1 + x53)) + 6/(omega_l + spinshift*(-1 + x)**2 - omega_l*x2))
                )
            )/6.
        )
