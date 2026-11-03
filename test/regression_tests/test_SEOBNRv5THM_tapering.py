"""
Tests of the merger-ringdown tapering of SEOBNRv5THM
(:py:func:`~pyseobnr.eob.waveform.compute_hlms.compute_tidal_tapering_v5T`),
on the arrays it returns for given systems.
"""

import numpy as np

import pytest

import pyseobnr.models.SEOBNRv5THM as model_thm
from pyseobnr.eob.waveform.compute_hlms import unwrap_mode_phase
from pyseobnr.generate_waveform import GenerateWaveform


def _tapered_modes(monkeypatch, params: dict):
    """Returns the time array (t_attach at 0) and modes returned by
    ``compute_tidal_tapering_v5T`` when generating ``params``."""
    captured = []
    tapering = model_thm.compute_tidal_tapering_v5T

    def capture(*args, **kwargs):
        result = tapering(*args, **kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(model_thm, "compute_tidal_tapering_v5T", capture)
    GenerateWaveform(params).generate_td_modes()
    return captured[-1]


def _bns_params(sampling_rate: float, **kwargs) -> dict:
    return {
        "mass1": 1.4,
        "mass2": 1.3,
        "spin1z": 0.0,
        "spin2z": 0.0,
        "lambda2Tidal1": 400.0,
        "lambda2Tidal2": 500.0,
        "f22_start": 200.0,
        "deltaT": 1.0 / sampling_rate,
        "approximant": "SEOBNRv5THM",
        "mode_array": [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3)],
        **kwargs,
    }


def _one_sided_derivatives(t, phase, t_junction, side, n_points=12, degree=4):
    """First and second derivatives at ``t_junction`` of a polynomial fitted to
    the ``n_points`` samples strictly on one side of it."""
    if side == "left":
        sel = np.flatnonzero(t <= t_junction)[-n_points:]
    else:
        sel = np.flatnonzero(t > t_junction)[:n_points]
    poly = np.polynomial.Polynomial.fit(t[sel] - t_junction, phase[sel], degree)
    return poly.deriv(1)(0.0), poly.deriv(2)(0.0)


def test_unwrap_mode_phase_above_nyquist():
    """The phase of a mode whose phase changes by more than pi between two
    samples is recovered from its carrier, where ``np.unwrap`` loses 2 pi per
    sample."""
    t = np.arange(0.0, 3000.0, 20.0)
    omega_orb = 0.01 + 0.07 * (t / t[-1]) ** 3
    phi_orb = np.concatenate(([0.0], np.cumsum(0.5 * (omega_orb[1:] + omega_orb[:-1]))))
    phi_orb *= t[1] - t[0]
    m = 4
    # slowly varying deviation from the carrier
    phase_true = -m * phi_orb + 0.3 * np.sin(t / 700.0)
    mode = (1 + t / 1e4) * np.exp(1j * phase_true)

    # m omega dt goes above pi: np.unwrap is wrong
    assert np.max(m * omega_orb * (t[1] - t[0])) > np.pi
    assert np.max(np.abs(np.unwrap(np.angle(mode)) - phase_true)) > 1.0

    phase = unwrap_mode_phase(mode, m, phi_orb)
    offset = phase_true[0] - phase[0]
    assert offset / (2 * np.pi) == pytest.approx(np.round(offset / (2 * np.pi)))
    np.testing.assert_allclose(phase + offset, phase_true, rtol=0, atol=1e-10)

    # without carrier, falls back to np.unwrap
    np.testing.assert_array_equal(unwrap_mode_phase(mode, m), np.unwrap(np.angle(mode)))


def test_tapering_22_independent_of_sampling_rate(monkeypatch):
    """At 1024 Hz, the (2,2) mode of this BNS changes by more than pi between
    two output samples before the fine dynamics start: the tapered (2,2) mode
    still agrees with the one at 4096 Hz on the common samples."""
    params = {"mass1": 1.2, "mass2": 1.2, "lambda2Tidal1": 1000.0}
    params["lambda2Tidal2"] = 1000.0
    t_coarse, h_coarse = _tapered_modes(monkeypatch, _bns_params(1024.0, **params))
    t_ref, h_ref = _tapered_modes(monkeypatch, _bns_params(4096.0, **params))

    n = min(len(t_coarse), len(t_ref[::4]))
    np.testing.assert_allclose(t_coarse[:n], t_ref[::4][:n], rtol=0, atol=1e-6)

    # the problem is present: at 1024 Hz the phase of the (2,2) mode changes by
    # more than pi between two samples (taken from the 4096 Hz phase)
    sel = (t_coarse[:n] >= -600) & (t_coarse[:n] <= 0)
    phase_ref = np.unwrap(np.angle(h_ref[(2, 2)]))[::4][:n][sel]
    assert np.max(np.abs(np.diff(phase_ref))) > np.pi

    h22_coarse = h_coarse[(2, 2)][:n][sel]
    h22_ref = h_ref[(2, 2)][::4][:n][sel]
    assert np.max(np.abs(h22_coarse - h22_ref)) / np.max(np.abs(h22_ref)) < 1e-3


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"mass1": 1.8, "mass2": 1.2, "lambda2Tidal1": 200.0, "lambda2Tidal2": 1200.0},
    ],
    ids=["1.4+1.3", "1.8+1.2"],
)
def test_tapering_higher_modes_phase_c2(monkeypatch, params):
    """The phase of the higher modes and its first two derivatives are
    continuous at t_attach - 12M, where the transition to the asymptotic
    frequency starts."""
    t, hlms = _tapered_modes(monkeypatch, _bns_params(65536.0, **params))
    assert t[1] - t[0] < 1.5

    for mode, h in hlms.items():
        if mode == (2, 2) or not np.any(h):
            continue
        phase = np.unwrap(np.angle(h))
        d1_left, d2_left = _one_sided_derivatives(t, phase, -12.0, "left")
        d1_right, d2_right = _one_sided_derivatives(t, phase, -12.0, "right")

        # The one-sided fits on ~13M of samples resolve the derivatives to about
        # 1e-4 (first) and 2e-3 (second) relative: the second derivative used to
        # jump by 20-35% for these systems
        assert d1_right == pytest.approx(d1_left, rel=1e-3), mode
        assert d2_right == pytest.approx(d2_left, rel=1e-2), mode
