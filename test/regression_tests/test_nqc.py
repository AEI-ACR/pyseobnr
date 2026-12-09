from __future__ import annotations

from unittest.mock import patch

import numpy as np

import pytest

from pyseobnr.eob.fits.EOB_fits import (
    NQC_MIN_AMPLITUDE_FACTOR,
    EOBCalculateNQCCoefficients_freeattach_BNS,
    EOBNonQCCorrectionImpl,
)
from pyseobnr.generate_waveform import generate_modes_opt


def EOBNonQCCorrection(
    r: np.ndarray,
    phi: np.ndarray | None,
    pr: np.ndarray,
    pphi: np.ndarray,
    omega: np.ndarray,
    coeffs: dict,
) -> np.ndarray:
    """
    Evaluate the NQC correction, given the coefficients.

    Previous implementation, kept here for correctness checks. See
    :py:class:`~pyseobnr.eob.fits.EOB_fits.EOBNonQCCorrectionImpl` for reference
    documentation

    """
    sqrtR = np.sqrt(r)
    rOmega = r * omega
    rOmegaSq = rOmega * rOmega
    p = pr
    mag = 1.0 + (p * p / rOmegaSq) * (
        coeffs["a1"]
        + coeffs["a2"] / r
        + (coeffs["a3"] + coeffs["a3S"]) / (r * sqrtR)
        + coeffs["a4"] / (r * r)
        + coeffs["a5"] / (r * r * sqrtR)
    )
    phase = coeffs["b1"] * p / rOmega + p * p * p / rOmega * (
        coeffs["b2"] + coeffs["b3"] / sqrtR + coeffs["b4"] / r
    )

    nqc = mag * np.exp(1j * phase)
    return nqc


def test_nqc_coefficients():
    """Checks equivalence of 2 implementations of the apply nqc corrections"""

    q = 5.3
    chi_1 = 0.9
    chi_2 = 0.3
    omega0 = 0.0137

    class MyException(Exception):
        pass

    with patch(
        "pyseobnr.generate_waveform.SEOBNRv5HM.apply_nqc_corrections"
    ) as p_apply_nqc_corrections:

        p_apply_nqc_corrections.side_effect = MyException

        with pytest.raises(MyException):
            _, _, model = generate_modes_opt(q, chi_1, chi_2, omega0, debug=True)

        p_apply_nqc_corrections.assert_called_once()
        args, kwargs = p_apply_nqc_corrections.call_args

        hlms = args[0] if "hlms" not in kwargs else kwargs["hlms"]
        nqc_coeffs = args[1] if "nqc_coeffs" not in kwargs else kwargs["nqc_coeffs"]
        polar_dynamics = (
            args[2] if "polar_dynamics" not in kwargs else kwargs["polar_dynamics"]
        )

    keys = set(nqc_coeffs.keys()) & set(hlms.keys())

    r, pr, omega_orb = polar_dynamics
    nqc_apply = EOBNonQCCorrectionImpl(r=r, phi=None, pr=pr, pphi=None, omega=omega_orb)

    for k in sorted(keys):
        nqc_coeffs_mode = nqc_coeffs[k]
        correction1 = EOBNonQCCorrection(r, None, pr, None, omega_orb, nqc_coeffs_mode)
        correction2 = nqc_apply.get_nqc_multiplier(coeffs=nqc_coeffs_mode)

        np.testing.assert_array_almost_equal(
            np.abs(correction1), np.abs(correction2), decimal=10
        )
        np.testing.assert_array_almost_equal(
            np.angle(correction1), np.angle(correction2), decimal=10
        )


def _bns_nqc_fit(q1: np.ndarray, time: np.ndarray, t_attach: float, nr_amp: float):
    """Run the BNS amplitude NQC fit on synthetic dynamics of constant amplitude 1,
    with the given q1 = (p_r / (r Omega))**2 along them."""
    r = np.full_like(time, 10.0)
    omega_orb = np.full_like(time, 0.03)
    pr = -np.sqrt(q1) * r * omega_orb  # infalling, q1 recovered exactly
    amplitude = np.ones_like(time)
    phase = -2.0 * omega_orb * time
    fits_dict = dict(amp=nr_amp, damp=0.0, omega=0.06, domega=1e-4)
    coeffs = EOBCalculateNQCCoefficients_freeattach_BNS(
        amplitude,
        phase,
        r,
        pr,
        omega_orb,
        2,
        2,
        t_attach,  # time_peak
        time,
        1.4,
        1.3,
        0.0,
        0.0,
        0.0,  # nrDeltaT: the attachment is at time_peak
        fits_dict,
    )
    return coeffs, fits_dict


def test_bns_nqc_negative_a1_bound_ignores_dynamics_after_attachment():
    """A negative a1 is bounded by q1 up to the attachment only: the dynamics
    after it are replaced by the merger model, and a larger q1 there must not
    clamp the coefficient and miss the fitted amplitude at the attachment."""
    time = np.linspace(0.0, 400.0, 4001)
    t_attach = 250.0
    q1_attach = 0.01
    # flat up to the attachment, then growing to 50 times its value there
    q1 = q1_attach + 0.49 * np.clip((time - t_attach - 20.0) / 60.0, 0.0, 1.0) ** 2
    nr_amp = 0.8  # below the amplitude 1 of the modes: a1 < 0

    coeffs, fits_dict = _bns_nqc_fit(q1, time, t_attach, nr_amp)

    a1_expected = (nr_amp - 1.0) / q1_attach  # -20, Eq.(10) of T1100433v2 with a2 = 0
    np.testing.assert_allclose(coeffs["a1"], a1_expected, rtol=1e-9)
    # the fitted input value is enforced, hence not rewritten
    assert fits_dict["amp"] == nr_amp
    # the correction stays well above the bound where the waveform is kept,
    # and would be negative after the attachment, which does not matter
    kept = time <= t_attach
    assert np.min(1.0 + coeffs["a1"] * q1[kept]) > 0.5
    assert np.min(1.0 + coeffs["a1"] * q1[~kept]) < 0.0


def test_bns_nqc_negative_a1_bounded_by_dynamics_before_attachment():
    """A negative a1 that would drive the correction below
    NQC_MIN_AMPLITUDE_FACTOR before the attachment is clamped, and the amplitude
    actually reached is recorded in the fits."""
    time = np.linspace(0.0, 400.0, 4001)
    t_attach = 250.0
    q1_attach = 0.01
    q1_bump = 0.1  # an earlier excursion of p_r, 100 M before the attachment
    q1 = q1_attach + (q1_bump - q1_attach) * np.exp(-(((time - 150.0) / 10.0) ** 2))
    nr_amp = 0.8

    coeffs, fits_dict = _bns_nqc_fit(q1, time, t_attach, nr_amp)

    a1_min = (NQC_MIN_AMPLITUDE_FACTOR - 1.0) / q1_bump  # -9 > -20
    np.testing.assert_allclose(coeffs["a1"], a1_min, rtol=1e-9)
    np.testing.assert_allclose(
        np.min(1.0 + coeffs["a1"] * q1), NQC_MIN_AMPLITUDE_FACTOR, rtol=1e-9
    )
    # amplitude reached at the attachment: amp + a1 * q1LM(t_attach)
    np.testing.assert_allclose(fits_dict["amp"], 1.0 + a1_min * q1_attach, rtol=1e-9)
