"""
Unit tests of the quasi-universal relations used by SEOBNRv5THM
(``pyseobnr/eob/utils/universal_relations.py``).

Each function is evaluated at one or two inputs and compared to a hardcoded value.
Where possible the input is chosen such that the value follows by hand from the
coefficients in the source (e.g. an input of 1 for the fits in the logarithm of the
input); the other values are regression values.

The relations that also exist in LALSimulation (``LALSimUniversalRelations.c``) are
compared to it in the same test:

* the octupolar tidal deformability, the l=3 f-mode frequency and the spin-induced
  quadrupole and octupole are the same fits and agree with LAL to the last bits. They
  are not bit-identical because the quartic polynomial of the fits is evaluated in
  Horner form here and as ``c0 + c1*x + c2*x*x + c3*x*x*x + c4*x*x*x*x`` in LAL: with
  LAL's form the values are identical. The relative tolerance of 1e-14 used for these
  comparisons is above the largest relative difference found over 4001 log-spaced
  points in the range of each relation (3.7e-15, for the octupolar tidal
  deformability);
* the l=2 f-mode frequency is a different fit than the one of LAL, see
  :py:func:`test_omega02_from_lambda2`.
"""

import lalsimulation

import pytest

from pyseobnr.eob.utils.universal_relations import (
    Compactness,
    FractionalSpinningMomentOfInertia,
    KeplerianMomentOfInertia,
    LowestFmodeResonance,
    NSStoppingConditions,
    OmegaKeplerian,
    OmegaVSChi,
    SimpleTransitionFunction,
    SpinningMomentOfInertia,
    UniversalRelationlambda3TidalVSlambda2Tidal,
    UniversalRelationMomentOfInertiaVSlambda2Tidal,
    UniversalRelationomega02TidalVSlambda2Tidal,
    UniversalRelationomega03TidalVSlambda3Tidal,
    UniversalRelationQuadMonVSlambda2Tidal,
    UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole,
    UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole,
    UniversalRelationSpinShiftomega02VSlambda2Tidal,
    UniversalRelationSpinShiftomega03VSlambda2Tidal,
    polyfit_universal_relation,
    smooth_step,
)

from .helpers import create_tidal_eob_params


def test_smooth_step():
    """Transition from 0 at a to 1 at b"""
    assert smooth_step(0.0, 0.0, 10.0) == 0.0
    assert smooth_step(10.0, 0.0, 10.0) == 1.0
    # symmetric around the middle of the window
    assert smooth_step(5.0, 0.0, 10.0) == 0.5
    assert smooth_step(2.5, 0.0, 10.0) == 0.06496916912866406

    # flip transitions from 1 to 0, and the bounds can be given in any order
    assert smooth_step(2.5, 0.0, 10.0, flip=True) == 0.935030830871336
    assert smooth_step(2.5, 10.0, 0.0) == 0.06496916912866406


def test_polyfit_universal_relation():
    """Quartic polynomial of the fits, coefficients from the lowest order"""
    # 1 + 2*2 + 3*4 + 4*8 + 5*16
    assert polyfit_universal_relation(2.0, [1.0, 2.0, 3.0, 4.0, 5.0]) == 129.0


def test_lambda3_from_lambda2():
    """Octupolar tidal deformability from the quadrupolar one (Yagi 2014)"""
    assert UniversalRelationlambda3TidalVSlambda2Tidal(0.0) == 0.0
    # cubic continuation of the fit below lambda2 = 0.01
    assert UniversalRelationlambda3TidalVSlambda2Tidal(0.005) == 0.001557701996139413
    # ln(1) = 0: exp(-1.15)
    assert UniversalRelationlambda3TidalVSlambda2Tidal(1.0) == 0.3166367693790533
    assert UniversalRelationlambda3TidalVSlambda2Tidal(400.0) == 714.5684185855742

    with pytest.raises(ValueError, match="lambda2bar must be non-negative"):
        UniversalRelationlambda3TidalVSlambda2Tidal(-1.0)

    # same fit and same continuation as LAL
    for lambda2bar in (0.005, 0.5, 1.0, 400.0, 3000.0):
        assert UniversalRelationlambda3TidalVSlambda2Tidal(lambda2bar) == pytest.approx(
            lalsimulation.SimUniversalRelationlambda3TidalVSlambda2Tidal(lambda2bar),
            rel=1e-14,
            abs=0,
        )


def test_omega02_from_lambda2():
    """l=2 f-mode frequency from the quadrupolar tidal deformability
    (Sotani & Kumar 2021)"""
    # cubic continuation of the fit below lambda2 = 1: its value at 0
    assert UniversalRelationomega02TidalVSlambda2Tidal(0.0) == 0.19080067100008258
    assert UniversalRelationomega02TidalVSlambda2Tidal(0.5) == 0.18879096312497312
    # log10(1) = 0: 4.2590 * 2 pi * 1.4 * 0.004925490947641268
    assert UniversalRelationomega02TidalVSlambda2Tidal(1.0) == pytest.approx(
        0.18452918743119687, rel=1e-15, abs=0
    )
    assert UniversalRelationomega02TidalVSlambda2Tidal(400.0) == pytest.approx(
        0.0788793757590633, rel=1e-15, abs=0
    )

    # This relation is deliberately not the one of LAL, although it carries the same
    # name:
    # * here: Sotani & Kumar 2021 (arXiv:2109.08145), Eq. (7), a quintic in
    #   log10(lambda2), continued by a cubic below lambda2 = 1;
    # * LAL (used by SEOBNRv4T): Chan et al. 2014 (arXiv:1408.3789), Eq. (3.5), a
    #   quartic in ln(lambda2), held constant below lambda2 = 1 and above
    #   lambda2 = exp(9) ~ 8103.
    # Both fits quote an accuracy of about 1% and agree to that level where both rest
    # on data (lambda2 = 400, 5000). The larger differences come from the constant
    # continuation of LAL (lambda2 = 0.5, 25000).
    # The differences below are (pyseobnr - LAL) / LAL.
    for lambda2bar, relative_difference in (
        (0.5, 3.731e-2),
        (400.0, 2.920e-3),
        (5000.0, -9.462e-3),
        (2.5e4, -2.642e-1),
    ):
        value = UniversalRelationomega02TidalVSlambda2Tidal(lambda2bar)
        value_lal = lalsimulation.SimUniversalRelationomega02TidalVSlambda2Tidal(
            lambda2bar
        )
        assert value != value_lal
        assert (value - value_lal) / value_lal == pytest.approx(
            relative_difference, rel=1e-3, abs=0
        )


def test_omega03_from_lambda3():
    """l=3 f-mode frequency from the octupolar tidal deformability (Chan et al. 2014)"""
    # below the fitted range the polynomial is evaluated at ln(lambda3) = -1:
    # 0.2245 + 0.015 - 0.001412 - 0.0001832 - 0.000005561
    assert UniversalRelationomega03TidalVSlambda3Tidal(0.1) == 0.237899239
    # ln(1) = 0: first coefficient
    assert UniversalRelationomega03TidalVSlambda3Tidal(1.0) == 0.2245
    # above the fitted range, at ln(lambda3) = 10:
    # 0.2245 - 0.15 - 0.1412 + 0.1832 - 0.05561
    assert UniversalRelationomega03TidalVSlambda3Tidal(1e6) == pytest.approx(
        0.06089, rel=1e-15, abs=0
    )
    # inside the fitted range
    assert UniversalRelationomega03TidalVSlambda3Tidal(1000.0) == 0.10123120258808262
    # lambda3 of a star with lambda2 = 400 (see test_lambda3_from_lambda2)
    assert (
        UniversalRelationomega03TidalVSlambda3Tidal(714.5684185855742)
        == 0.10656707744343143
    )

    with pytest.raises(ValueError, match="lambda3bar must be non-negative"):
        UniversalRelationomega03TidalVSlambda3Tidal(-1.0)

    # same fit and same clamping as LAL
    for lambda3bar in (0.1, 1.0, 1000.0, 1e6):
        assert UniversalRelationomega03TidalVSlambda3Tidal(lambda3bar) == pytest.approx(
            lalsimulation.SimUniversalRelationomega03TidalVSlambda3Tidal(lambda3bar),
            rel=1e-14,
            abs=0,
        )


def test_spin_induced_quadrupole_from_lambda2():
    """Spin-induced quadrupole coefficient from the quadrupolar tidal deformability
    (Yagi & Yunes 2017)"""
    # black hole limit
    assert UniversalRelationQuadMonVSlambda2Tidal(0.0) == 1.0
    # cubic continuation of the fit below lambda2 = 1
    assert UniversalRelationQuadMonVSlambda2Tidal(0.5) == 1.1466032945176121
    # ln(1) = 0: exp(0.1940)
    assert UniversalRelationQuadMonVSlambda2Tidal(1.0) == 1.2140962829562332
    assert UniversalRelationQuadMonVSlambda2Tidal(400.0) == 5.526988462074971

    with pytest.raises(ValueError, match="Expected lambda2bar to be non-negative"):
        UniversalRelationQuadMonVSlambda2Tidal(-1.0)

    # same fit and same continuation as LAL
    for lambda2bar in (0.0, 0.5, 1.0, 400.0, 3000.0):
        assert UniversalRelationQuadMonVSlambda2Tidal(lambda2bar) == pytest.approx(
            lalsimulation.SimUniversalRelationQuadMonVSlambda2Tidal(lambda2bar),
            rel=1e-14,
            abs=0,
        )


def test_spin_induced_octupole_from_quadrupole():
    """Spin-induced octupole coefficient from the spin-induced quadrupole one
    (Yagi & Yunes 2017)"""
    # ln(1) = 0: exp(0.003131)
    assert (
        UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(1.0)
        == 1.0031359067001229
    )
    assert (
        UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(5.0)
        == 9.839440820442974
    )

    # same fit as LAL
    for qm_def in (1.0, 2.0, 5.0, 10.0):
        assert UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(
            qm_def
        ) == pytest.approx(
            lalsimulation.SimUniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(
                qm_def
            ),
            rel=1e-14,
            abs=0,
        )


def test_spin_induced_hexadecapole_from_quadrupole():
    """Spin-induced hexadecapole coefficient from the spin-induced quadrupole one
    (Yagi & Yunes 2017)"""
    # note: LAL has no such relation

    # ln(1) = 0: exp(-0.02287)
    assert (
        UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole(1.0)
        == 0.9773895361543934
    )
    assert (
        UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole(5.0)
        == 58.42024295894073
    )


def test_moment_of_inertia_from_lambda2():
    """Moment of inertia of the non-rotating star (Yagi & Yunes 2017)"""
    # ln(1) = 0: exp(1.496)
    assert UniversalRelationMomentOfInertiaVSlambda2Tidal(1.0) == 4.463798119812358
    assert UniversalRelationMomentOfInertiaVSlambda2Tidal(400.0) == 12.393229936095475


def test_simple_transition_function():
    """cutoff * tanh(x / cutoff)"""
    assert SimpleTransitionFunction(0.0) == 0.0
    # 0.9 * tanh(0.5 / 0.9), odd in x
    assert SimpleTransitionFunction(0.5) == 0.45420515794967115
    assert SimpleTransitionFunction(-0.5) == -0.45420515794967115
    # limited to the cutoff
    assert SimpleTransitionFunction(100.0) == 0.9
    # 0.5 * tanh(1)
    assert SimpleTransitionFunction(0.5, cutoff=0.5) == 0.3807970779778824


def test_compactness():
    """Compactness from the quadrupolar tidal deformability (Yagi & Yunes 2017)"""
    # linear continuation of the fit below lambda2 = 1, from the black hole value
    assert Compactness(0.0) == 0.5
    # 0.5 - 0.5 * (0.5 - 0.360)
    assert Compactness(0.5) == 0.43
    # ln(1) = 0: first coefficient
    assert Compactness(1.0) == 0.360
    assert Compactness(400.0) == 0.1726108500082392


def test_omega_keplerian():
    """Mass-shedding angular frequency of a star from its compactness"""
    assert OmegaKeplerian(0.15) == 0.0394372131899089
    # compactness of a star with lambda2 = 400 (see test_compactness)
    assert OmegaKeplerian(0.1726108500082392) == 0.04909609806657668


def test_keplerian_moment_of_inertia():
    """Moment of inertia of a star rotating at the Keplerian frequency
    (Krueger & Voelkel 2023)"""
    # I * C^3 = 1, ln(1) = 0: exp(-2.661) / 0.5^6
    assert KeplerianMomentOfInertia(8.0, 0.5) == 4.472211743063453
    assert KeplerianMomentOfInertia(12.4, 0.17) == 23.481706725952243


def test_spinning_moment_of_inertia():
    """Moment of inertia of a rotating star (Krueger & Voelkel 2023)"""
    # no rotation
    assert FractionalSpinningMomentOfInertia(0.0) == 0.0
    # 0.4864/4 + 0.4542/16 - 0.4218/64 + 0.4797/256
    assert FractionalSpinningMomentOfInertia(0.5) == 0.145270703125
    # Keplerian frequency: 0.4864 + 0.4542 - 0.4218 + 0.4797
    assert FractionalSpinningMomentOfInertia(1.0) == pytest.approx(
        0.9985, rel=1e-15, abs=0
    )

    # I_star + (I_K - I_star) * FractionalSpinningMomentOfInertia
    assert SpinningMomentOfInertia(10.0, 20.0, 0.0) == 10.0
    assert SpinningMomentOfInertia(10.0, 20.0, 0.5) == 11.45270703125
    assert SpinningMomentOfInertia(10.0, 20.0, 1.0) == 19.985


def test_omega_vs_chi():
    """Rotation frequency of a star from its spin"""
    # OmegaVSChi solves for the rotation frequency with scipy.optimize.fsolve and
    # the last bits depend on the path of the iterations, hence the relative
    # tolerance of 1e-12 (e.g. the values for the spins 0.1 and -0.1 differ by 9e-16
    # relative, as the initial guess carries the sign of the spin)
    assert OmegaVSChi(400.0, 0.0) == 0.0

    # slightly below the slow rotation value chi / I = 0.1 / 12.393229936095475 =
    # 0.00806892154149004 as the moment of inertia increases with the rotation
    assert OmegaVSChi(400.0, 0.1) == pytest.approx(
        0.007965692251129183, rel=1e-12, abs=0
    )
    # abs(Omega) is returned
    assert OmegaVSChi(400.0, -0.1) == pytest.approx(
        0.007965692251129183, rel=1e-12, abs=0
    )
    assert OmegaVSChi(400.0, 0.5) == pytest.approx(
        0.031867753245994855, rel=1e-12, abs=0
    )

    # lambda2 < 1 is replaced by 1
    assert OmegaVSChi(1.0, 0.1) == pytest.approx(0.02229894932187585, rel=1e-12, abs=0)
    assert OmegaVSChi(0.5, 0.1) == OmegaVSChi(1.0, 0.1)


def test_spin_shift_omega02():
    """Spin shift of the l=2 f-mode frequency (Krueger & Kokkotas 2020)"""
    # note: LAL has no such relation

    # a star with lambda2 = 400 and its l=2 f-mode frequency
    # (see test_omega02_from_lambda2)
    lambda2 = 400.0
    omega02 = 0.0788793757590633

    # no shift without spin, nor for adiabatic tides
    assert UniversalRelationSpinShiftomega02VSlambda2Tidal(lambda2, 0.0, omega02) == 0.0
    assert UniversalRelationSpinShiftomega02VSlambda2Tidal(lambda2, 0.1, 0.0) == 0.0

    # the shift has the sign of the spin, the fit has different coefficients for
    # the two signs.
    # The relative tolerance of 1e-12 is the one of the rotation frequency of the
    # star, see test_omega_vs_chi.
    assert UniversalRelationSpinShiftomega02VSlambda2Tidal(
        lambda2, 0.1, omega02
    ) == pytest.approx(0.01039582828042019, rel=1e-12, abs=0)
    assert UniversalRelationSpinShiftomega02VSlambda2Tidal(
        lambda2, -0.1, omega02
    ) == pytest.approx(-0.010515367796889434, rel=1e-12, abs=0)

    # limited to 0.9 times the f-mode frequency
    assert UniversalRelationSpinShiftomega02VSlambda2Tidal(
        lambda2, -0.7, 0.01
    ) == pytest.approx(-0.009, rel=1e-12, abs=0)


def test_spin_shift_omega03():
    """Spin shift of the l=3 f-mode frequency (Steinhoff et al. 2021)"""
    # note: LAL has no such relation

    # a star with lambda2 = 400 and its l=3 f-mode frequency
    # (see test_omega03_from_lambda3)
    lambda2 = 400.0
    omega03 = 0.10656707744343143

    # no shift without spin, nor for adiabatic tides
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(lambda2, 0.0, omega03) == 0.0
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(lambda2, 0.1, 0.0) == 0.0

    # 5/2 Omega with the rotation frequency Omega of test_omega_vs_chi, through the
    # transition function: slightly below 5/2 * 0.007965692251129183 =
    # 0.01991423062782296. The shift is odd in the spin.
    # The relative tolerance of 1e-12 is the one of the rotation frequency of the
    # star, see test_omega_vs_chi.
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(
        lambda2, 0.1, omega03
    ) == pytest.approx(0.019632901771682386, rel=1e-12, abs=0)
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(
        lambda2, -0.1, omega03
    ) == pytest.approx(-0.019632901771682386, rel=1e-12, abs=0)

    # limited to 0.9 times the f-mode frequency: the limit is approached with tanh
    # and is not reached exactly
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(
        lambda2, 0.7, 0.01
    ) == pytest.approx(0.008999999992752186, rel=1e-12, abs=0)
    assert UniversalRelationSpinShiftomega03VSlambda2Tidal(lambda2, 0.7, 0.01) < 0.009


def test_lowest_fmode_resonance():
    """Orbital frequency of the first f-mode resonance over l=2, 3 and both bodies"""

    # BNS: the resonance of each f-mode is at (omega0l + spinshiftomega0l) / l
    eob_params = create_tidal_eob_params(
        m_1=1.0,
        m_2=1.0,
        chi_1=0.1,
        chi_2=-0.1,
        omega=0.01,
        tidal_parameters={
            # (0.04 + 0.004) / 2 = 0.022
            "omega02Tidal1": 0.04,
            "spinshiftomega02Tidal1": 0.004,
            # (0.05 - 0.002) / 2 = 0.024
            "omega02Tidal2": 0.05,
            "spinshiftomega02Tidal2": -0.002,
            # (0.054 + 0.006) / 3 = 0.02: the lowest
            "omega03Tidal1": 0.054,
            "spinshiftomega03Tidal1": 0.006,
            # (0.066 - 0.003) / 3 = 0.021
            "omega03Tidal2": 0.066,
            "spinshiftomega03Tidal2": -0.003,
        },
    )
    assert LowestFmodeResonance(eob_params.tidal_params) == pytest.approx(
        0.02, rel=1e-15, abs=0
    )

    # NSBH: the body 1 is a black hole, it has no f-mode and is ignored
    eob_params = create_tidal_eob_params(
        m_1=1.0,
        m_2=1.0,
        chi_1=0.1,
        chi_2=-0.1,
        omega=0.01,
        tidal_parameters={
            # (0.05 - 0.002) / 2 = 0.024
            "omega02Tidal2": 0.05,
            "spinshiftomega02Tidal2": -0.002,
            # (0.066 - 0.003) / 3 = 0.021: the lowest
            "omega03Tidal2": 0.066,
            "spinshiftomega03Tidal2": -0.003,
        },
    )
    assert LowestFmodeResonance(eob_params.tidal_params) == pytest.approx(
        0.021, rel=1e-15, abs=0
    )

    # BBH: no resonance
    eob_params = create_tidal_eob_params(
        m_1=1.0, m_2=1.0, chi_1=0.1, chi_2=-0.1, omega=0.01, tidal_parameters={}
    )
    assert LowestFmodeResonance(eob_params.tidal_params) == float("inf")


def test_ns_stopping_conditions():
    """Orbital frequencies at which the dynamics is stopped: the first one from the
    tidal coupling constant kappa2T, the second one from the f-mode resonances"""

    # equal mass BNS with kappa2T = 3 * (50 + 50) = 300
    eob_params = create_tidal_eob_params(
        m_1=1.0,
        m_2=1.0,
        chi_1=0.1,
        chi_2=-0.1,
        omega=0.01,
        tidal_parameters={
            "lambda2Tidal1": 50.0,
            "lambda2Tidal2": 50.0,
            # l=2 resonances at (0.04 + 0.004) / 2 = 0.022 and
            # (0.05 - 0.002) / 2 = 0.024
            "omega02Tidal1": 0.04,
            "spinshiftomega02Tidal1": 0.004,
            "omega02Tidal2": 0.05,
            "spinshiftomega02Tidal2": -0.002,
            # l=3 resonances at (0.054 + 0.006) / 3 = 0.02 and
            # (0.066 - 0.003) / 3 = 0.021
            "omega03Tidal1": 0.054,
            "spinshiftomega03Tidal1": 0.006,
            "omega03Tidal2": 0.066,
            "spinshiftomega03Tidal2": -0.003,
        },
    )
    omega_nr, omega_resonance = NSStoppingConditions(eob_params)
    # 0.3596 * (1 + 2.4384e-2 * 300 - 1.7167e-5 * 300^2) / (1 + 6.8865e-2 * 300) / 2
    assert omega_nr == 0.05620058477804198
    # the lowest l=2 resonance: the l=3 ones are not considered for a BNS
    assert omega_resonance == pytest.approx(0.022, rel=1e-15, abs=0)

    # same BNS with kappa2T = 3 * (100 + 100) = 600 > 500: the first condition does
    # not apply and is set to 1 / 2
    eob_params.tidal_params.lambda2Tidal1 = 100.0
    eob_params.tidal_params.lambda2Tidal2 = 100.0
    omega_nr, omega_resonance = NSStoppingConditions(eob_params)
    assert omega_nr == 0.5
    assert omega_resonance == pytest.approx(0.022, rel=1e-15, abs=0)

    # NSBH with X_1 = 0.6, X_2 = 0.4 where the body 1 is a black hole:
    # kappa2T = 3 * 50 * 0.6 / 0.4 = 225
    eob_params = create_tidal_eob_params(
        m_1=1.5,
        m_2=1.0,
        chi_1=0.1,
        chi_2=-0.1,
        omega=0.01,
        tidal_parameters={
            "lambda2Tidal2": 50.0,
            # l=2 resonance at (0.05 - 0.002) / 2 = 0.024
            "omega02Tidal2": 0.05,
            "spinshiftomega02Tidal2": -0.002,
            # l=3 resonance at (0.066 - 0.003) / 3 = 0.021
            "omega03Tidal2": 0.066,
            "spinshiftomega03Tidal2": -0.003,
        },
    )
    omega_nr, omega_resonance = NSStoppingConditions(eob_params)
    # 0.3596 * (1 + 2.4384e-2 * 225 - 1.7167e-5 * 225^2) / (1 + 6.8865e-2 * 225) / 2
    assert omega_nr == pytest.approx(0.06123171932523474, rel=1e-15, abs=0)
    # the lowest of the l=2 and l=3 resonances of the neutron star
    assert omega_resonance == pytest.approx(0.021, rel=1e-15, abs=0)

    # BBH: no condition applies
    eob_params = create_tidal_eob_params(
        m_1=1.0, m_2=1.0, chi_1=0.1, chi_2=-0.1, omega=0.01, tidal_parameters={}
    )
    assert NSStoppingConditions(eob_params) == [0.5, 1.0]
