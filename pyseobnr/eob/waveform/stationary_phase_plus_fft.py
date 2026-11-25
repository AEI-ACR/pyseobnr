"""
Frequency-domain modes of SEOBNRv5THM with the stationary phase approximation (SPA)
combined with a fast Fourier transform (FFT), see [Haberland2026]_.

Each mode is evaluated with the SPA (:py:func:`get_SPA_spline_fast`) on the sparse
dynamics as long as the SPA is accurate, and with an FFT of the tapered time-domain
mode for the late inspiral and merger
(:py:func:`compute_fd_polarizations_via_spa_plus_fft`); the two parts are joined at a
transition frequency chosen for each mode.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pygsl_lite import spline
from scipy.fft import fft, fftfreq
from scipy.interpolate import CubicSpline


def conditioning_window(dt: np.ndarray, tapers) -> np.ndarray:
    """The start tapers of LAL's SimInspiralTDConditionStage1 and 2: a product of
    rising Hann windows of lengths ``tapers``, as a function of the time ``dt``
    since the start of the dynamics (same units)."""
    window = np.ones_like(dt)
    for length in tapers:
        rising = dt < length
        window[rising] *= 0.5 - 0.5 * np.cos(np.pi * dt[rising] / length)
    return window


def _spa_support(dfrequency: float) -> float:
    """Two standard deviations of the SPA integrand at a point with frequency
    derivative ``dfrequency``; infinite (no SPA, FFT only) if df/dt <= 0."""
    if dfrequency > 0:
        return 2.0 / np.sqrt(2 * np.pi * dfrequency)
    return np.inf


def get_SPA_spline_fast(
    t_old: np.ndarray,
    f_new: np.ndarray,
    modes_dict: dict[tuple[int, int], Any],
    phi_orb: np.ndarray,
    t_min: float,
    t_attachment: float,
    conditioning_tapers=None,
) -> tuple[
    dict[tuple[int, int], np.ndarray],
    dict[tuple[int, int], int],
    dict[tuple[int, int], float],
]:
    """A way to generate the SPA FD waveform for each mode based on the sparse
    dynamics array, while checking some proxys for the accuracy of the SPA on
    the fly and terminating it appropriately to be then combined with the FFT

    Args:
        t_old: The times of the sparse dynamics grid
        f_new: The dense frequency grid on which we want to
            evaluate the FD waveform
        modes_dict: The modes evaluated on the
            sparse dynamics grid, corresponding to t_old
        phi_orb: The unwrapped orbital phase of the sparse
            dynamics grid
        t_min: The maximal time until which we would evaluate the
            waveform to have the pre-merger model be contained in the FFT part
        t_attachment: The time of merger/peak of the 22-mode
        conditioning_tapers: The lengths of the start tapers of the time-domain
            conditioning (see :py:func:`conditioning_window`), or None for no taper

    Returns:
        The SPA modes, the dynamics index from which on each mode is Fourier
        transformed (5 supports before its SPA stop, the taper of the FFT not
        included), and the SPA support (``2 sigma``, in M) at the stop of each
        mode.

    Notes:

        The scheme follows Sec. II of [Haberland2026]_ (arXiv:2606.02690), with
        numerical choices that differ from the ones written in the paper. With
        :math:`\\sigma = \\frac{1}{\\sqrt{d\\omega/dt}}` the standard deviation of
        the SPA integrand of a mode:

        * the SPA support is ``2 sigma`` (paper, Eq. (11): ``3 sigma``);
        * the SPA of a mode stops at the earliest of ``t_min`` (``t_attachment -
          500 M`` in the model, as in the paper) and the point before its frequency
          stops rising (as in the paper). If the merger is then closer than one
          support (``2 sigma``) to that stop, the stop is moved back by 3 supports
          (``6 sigma``). In Eq. (12) of the paper, the SPA instead stops at the
          first time whose ``3 sigma`` support reaches the merger;
        * the mode is Fourier transformed from 5 supports (``10 sigma``) before its
          SPA stop, minus the length of the taper of the FFT (set by the model:
          500 M, or one support if that is longer). In Eq. (21) of the paper the
          FFT starts ``3 sigma + 2000 M`` before the SPA stop, the 2000 M being
          the length of the taper: there is no 2000 M window in this implementation.
    """

    num_sparse_dynamics = np.size(t_old)

    Pio4 = np.pi / 4.0
    twoPi = 2 * np.pi

    # Setup orbital phase interpolation as carrier signal
    intrp_orb = spline.cspline(num_sparse_dynamics)
    intrp_orb.init(t_old, phi_orb)

    # Setup first frequency derivative to be used later for omega
    dphi_orb_interp = intrp_orb.eval_deriv_e_vector(t_old)

    intrp_amp = spline.cspline(num_sparse_dynamics)
    intrp_phase = spline.cspline(num_sparse_dynamics)

    # The FD waveform points of each mode
    result_SPA: dict[tuple[int, int], np.ndarray] = {}
    # The frequencies on which to evaluate each mode in FD
    frequencies_SPA = {}
    # The idx from which we start the FFT for each mode
    start_idx_fft: dict[tuple[int, int], int] = {}
    # The SPA support at the stop of each mode
    support_fft: dict[tuple[int, int], float] = {}

    # The SPA of every mode stops at t_min at the latest: this is the region
    # which we would like to compute via the FFT due to the phenomenological
    # pre-merger model (first condition of Eq. (12) in arXiv:2606.02690, with
    # t_min = t_attachment - 500 M in the model). The per-mode conditions in the
    # loop below can only move the stop earlier.
    # The last point of the dynamics with t_old[stop_idx_time] <= t_min
    stop_idx_time = int(np.searchsorted(t_old, t_min, side="right")) - 1

    for ell, m in modes_dict:
        item = modes_dict[(ell, m)]

        # This is our carried mode
        tmp = item * np.exp(1j * m * phi_orb)
        amp_old = np.abs(tmp)
        phase_old = np.unwrap(np.angle(tmp))

        # It can happen under special conditions that the amplitude of the
        # waveform mode crosses zero, which makes the phase jump by pi if not
        # taken into account for through naive use of just np.abs
        # So here we make the phase continuous again by checking the maximum
        # and make the amplitude be negative
        # Assumption: Usually the carried phase is on the order of ~1.5 rad,
        # so a jump would leave an imprint of ~1.5 rad
        if phase_old[-1] - phase_old[0] > 1.5:
            # Assumption: We could see a discontinuity at the 2.5 rad level
            if np.any(phase_old[1:] - phase_old[:-1] > 2.5):
                # Assumption: This happens only once
                idx = np.argmax(phase_old[1:] - phase_old[:-1] > 2.5)
                amp_old[idx + 1 :] *= -1
                phase_old[idx + 1 :] -= np.pi

        # Step 1: Evaluate the splines at the original points for the
        # First and second derivatives, which we need for the adiabacity
        intrp_amp.init(t_old, amp_old)
        intrp_phase.init(t_old, phase_old)
        result_frequency = (
            -intrp_phase.eval_deriv_e_vector(t_old) + m * dphi_orb_interp
        ) / twoPi
        result_dfrequency = (
            -intrp_phase.eval_deriv2_e_vector(t_old)
            + m * intrp_orb.eval_deriv2_e_vector(t_old)
        ) / twoPi

        stop_idx = stop_idx_time
        # SPA also stops where the mode frequency stops rising (df/dt <= 0);
        # one of the SPA-stop conditions of Eq. (12) in arXiv:2606.02690.
        # The stop point itself is checked too, as the support below is
        # evaluated there.
        if not np.all(result_dfrequency[3 : stop_idx + 1] > 0):
            stop_idx = np.where(result_dfrequency[3 : stop_idx + 1] <= 0)[0][0] + 1
            # The +1 is because we started from index 3 and want to be
            # conservative and want to stop before we run into issues

        # Characteristic width (2 times std-dev, where std-dev = sigma = 1/sqrt(2*pi*df/dt))
        # of the SPA Gaussian integrand: sets how much extra we must keep for the FFT.
        #
        # Relates to the 3-sigma (~99% volume) SPA support in Eq. (11) of arXiv:2606.02690,
        # but here the prefactor is 2, not 3 as in Eq. (11) of arXiv:2606.02690 (function _spa_support).
        integrand_support = _spa_support(result_dfrequency[stop_idx])

        # If the merger is within the support (2 sigma) of the stop, the SPA
        # waveform degrades there: move the stop back by 3 supports (6 sigma)
        # and recompute the support at the new stop.
        # Difference to the paper: in Eq. (12) of arXiv:2606.02690 the SPA stops
        # at the first time whose 3 sigma support reaches the merger; here the
        # condition is only tested at the stop found above, and answered by a
        # fixed step back.
        if (t_attachment - t_old[stop_idx]) < integrand_support:
            ref = t_old[stop_idx]
            # (not before point 3, from where on df/dt > 0 is checked)
            stop_idx = max(np.searchsorted(t_old, (ref - 3 * integrand_support)), 3)
            integrand_support = _spa_support(result_dfrequency[stop_idx])

        # The FFT of the mode is used from the SPA stop on. Its segment starts
        # 5 supports (10 sigma) before the stop, so that the FFT is clean at the
        # transition frequency. The model then starts the segment earlier still,
        # by the length of the taper applied to its start (500 M, or one support
        # if longer: see taper_length in SEOBNRv5THM and
        # compute_fd_polarizations_via_spa_plus_fft).
        # Difference to the paper: Eq. (21) of arXiv:2606.02690 starts the FFT
        # 3 sigma + 2000 M before the SPA stop, the 2000 M being tapered.
        start_idx_fft[(ell, m)] = int(
            np.searchsorted(t_old, t_old[stop_idx] - 5 * integrand_support)
        )
        support_fft[(ell, m)] = integrand_support

        # Define the maximum frequency of the SPA as the waveform frequency
        # on the coarse dynamics grid where we reach our threshold
        f_max_SPA = result_frequency[stop_idx]

        # The start frequency is the frequency in the coarse dynamics array
        # which is just below the required minimum frequency array
        # This has to be contained in the dynamics due to the safe-guard in the
        # f_22_start, but we try to cut two data points to have better derivatives
        # in the spline
        start_idx = max(int(np.searchsorted(result_frequency, f_new[0])) - 2, 0)
        start_ellm = 0

        # The m > 2 modes start above f_new[0], at their frequency at the start of
        # the dynamics (zero below), and are tapered there like the time-domain
        # waveform is by the conditioning of generate_fd_polarizations (below)
        if result_frequency[start_idx] > f_new[0]:
            start_idx = 3  # df/dt > 0 is checked from point 3 on
            start_ellm = np.searchsorted(f_new, result_frequency[start_idx])

        if start_idx >= stop_idx:
            result_SPA[(ell, m)] = []

            # Guard against the case where we don't perform an SPA at all
            continue

        # We try to extend by two data points to have better
        # derivatives in the spline, as long as the frequency keeps rising
        stop_idx = np.min((stop_idx + 2, num_sparse_dynamics))
        while (stop_idx - start_idx > 2) and (
            result_frequency[stop_idx - 1] <= result_frequency[stop_idx - 2]
        ):
            stop_idx -= 1

        # This is how many points we'll be using for the interpolation
        n_old = stop_idx - start_idx

        # start_ellm + ind_max_SPA is the index of the new frequency array until
        # which we compute the SPA, so
        # f_new[start_ellm + ind_max_SPA - 1] < f_max_SPA <= f_new[start_ellm + ind_max_SPA]
        # and f_max_SPA is the start of the FFT.
        #
        # Our time reference:
        # * SPA is on [f_new[start_ellm], f_new[start_ellm + ind_max_SPA])
        #   (open on the right, hence excluding f_new[start_ellm + ind_max_SPA])
        # * FFT is on [f_new[start_ellm + ind_max_SPA], f_new[-1]]
        #   (including f_new[start_ellm + ind_max_SPA])
        ind_max_SPA = np.searchsorted(f_new[start_ellm:], f_max_SPA)

        frequencies_SPA[(ell, m)] = f_new[start_ellm : start_ellm + ind_max_SPA]

        # Step 2: Interpolate all quantities to new frequency grid
        intrp_freq_time = spline.cspline(int(n_old))
        intrp_freq_time.init(
            result_frequency[start_idx:stop_idx], t_old[start_idx:stop_idx]
        )

        t_new = intrp_freq_time.eval_e_vector(frequencies_SPA[(ell, m)])

        phi_orb_interp_new = intrp_orb.eval_e_vector(t_new)
        result_phase_new = -intrp_phase.eval_e_vector(t_new) + m * phi_orb_interp_new
        result_amp_new = intrp_amp.eval_e_vector(t_new)
        ddphi_orb_interp_new = intrp_orb.eval_deriv2_e_vector(t_new)
        result_dfrequency_new = (
            -intrp_phase.eval_deriv2_e_vector(t_new) + m * ddphi_orb_interp_new
        ) / twoPi

        # Step 3: Actually compute the SPA
        # Our t = 0 is when t_new = t_attachment
        psi_f = (
            result_phase_new
            + Pio4
            - twoPi * frequencies_SPA[(ell, m)] * (t_new - t_attachment)
        )
        ampli_f = result_amp_new / np.sqrt(abs(result_dfrequency_new))
        if conditioning_tapers is not None:
            ampli_f *= conditioning_window(t_new - t_old[0], conditioning_tapers)

        result_SPA[(ell, m)] = np.pad(ampli_f * np.exp(1j * psi_f), (start_ellm, 0))

    return result_SPA, start_idx_fft, support_fft


def compute_fd_polarizations_via_spa_plus_fft(
    t_full: np.ndarray,
    hlms_full: dict[tuple[int, int], np.ndarray],
    t_new: np.ndarray,
    delta_T: float,
    taper_length: dict,
    t_attach: float,
    frequencies: np.ndarray,
    result_SPA: dict[tuple[int, int], np.ndarray],
    start_idx_fft: dict[tuple[int, int], int],
    dynamics: np.ndarray,
    conditioning_tapers=None,
) -> dict:
    """The function to combine the SPA of the inspiral with the FFT of the
    late-inspiral, pre-merger and post-merger tapering for SEOBNRv5THM,
    performed mode-by-mode.

    Args:
        t_full: The equidistant time array of the tapered pre-merger waveform
        hlms_full: The full waveform modes of the tapered pre-merger waveform (corresponding to t_full)
        t_new: The fine equidistant dynamics time grid
        delta_T: The time step of both t_full and t_new
        taper_length: The length (in M) of the tapering at the start of the FFT of each
            mode: the FFT segment of a mode starts this much before ``start_idx_fft``.
        t_attach: The attachment time of SEOBNRv5THM
        frequencies: The frequencies on which we want to evaluate the final FD waveform
        result_SPA: The FD waveform modes of the SPA evaluated on the frequencies up to the
            transition-frequency
        start_idx_fft: For each mode, the index of the dynamics from which on the mode is Fourier
            transformed, as returned by :py:func:`get_SPA_spline_fast`
        dynamics: The dynamics array (coarse and fine parts) from which the SPA was computed;
            only its time column is used
        conditioning_tapers: The lengths of the start tapers of the time-domain
            conditioning (see :py:func:`conditioning_window`), or None for no taper

    Returns:
        The FD waveform modes using SPA and FFT combined, evaluated on frequencies
    """
    # Each mode is Fourier transformed on its own segment, which starts
    # `taper_length` before the dynamics point `start_idx_fft` of the mode (itself
    # 5 SPA supports = 10 sigma before the SPA stop, see get_SPA_spline_fast).
    # The first `taper_length` of the segment is tapered with a rising half-Hann
    # window, the Hanning window of Eq. (14) in arXiv:2606.02690, so that the
    # taper ends where the 10 sigma margin begins.
    # Difference to the paper: there, the taper and the step back from the SPA
    # stop are 2000 M for all modes (Eq. (21)); here `taper_length` is set per
    # mode by the model to 500 M, or to the SPA support at the stop if longer.
    waveform_modes = {}
    num_fine_waveform = np.size(t_full)
    for ell, m in hlms_full:

        # We only need to do something if the FFT region
        # is non-empty
        if np.size(frequencies) > np.size(result_SPA[(ell, m)]):

            t_FFT_start = dynamics[start_idx_fft[ell, m], 0] - taper_length[(ell, m)]
            # The last sample with t_new <= t_FFT_start and, as for the
            # FFT_start_idx of the model, never before the first sample
            start_idx_fft_ellm = max(
                int(np.searchsorted(t_new, t_FFT_start, side="right")) - 1, 0
            )

            mode = hlms_full[(ell, m)][start_idx_fft_ellm:]
            N_filled = np.size(result_SPA[(ell, m)])
            num_fine_waveform_ellm = num_fine_waveform - start_idx_fft_ellm

            # A segment that would start before the dynamics (short signals) starts
            # with them instead; it is then tapered as the time-domain waveform is by
            # the conditioning, and padded more, as its FFT is used down to ~f_min
            starts_with_dynamics = t_FFT_start < dynamics[0, 0]
            if starts_with_dynamics and conditioning_tapers is not None:
                mode *= conditioning_window(
                    t_new[start_idx_fft_ellm]
                    + delta_T * np.arange(num_fine_waveform_ellm)
                    - dynamics[0, 0],
                    conditioning_tapers,
                )
            else:
                window_length = int(np.floor(taper_length[(ell, m)] / delta_T))
                window = 0.5 - 0.5 * np.cos(
                    np.pi / window_length * np.arange(window_length)
                )
                mode[:window_length] = mode[:window_length] * window

            # Next we want to pad to a power of two to get free resolution and
            # have a correct f_max
            # Compute next power of two
            pad_factor = 4 if starts_with_dynamics else 1
            next_pow2 = 1 << int(pad_factor * num_fine_waveform_ellm - 1).bit_length()
            # Compute padding size
            pad_width = next_pow2 - num_fine_waveform_ellm
            # Pad with zeros at the end
            tapered_mode = np.pad(mode, (0, pad_width), mode="constant")

            frequencies_ellm = fftfreq(next_pow2, delta_T)

            t_shift = t_attach - t_new[start_idx_fft_ellm]
            time_shift_fft = np.exp(1j * 2 * np.pi * t_shift * frequencies_ellm)

            # Due to our definition of the mode orientation
            # the FFT will be interesting to us for negative
            # frequencies
            mode_fd = delta_T * fft((tapered_mode.conj()), next_pow2) * time_shift_fft

            only_pos_freqs = frequencies_ellm[: int(next_pow2 / 2)]
            only_pos_fd = mode_fd[: int(next_pow2 / 2)]
            only_pos_fd_full = mode_fd.copy()
            only_pos_fd_full[int(next_pow2 / 2) :] = 0.0

            frequencies_to_evaluate = frequencies[N_filled:]
            start_ellm = max(
                int(np.searchsorted(only_pos_freqs, frequencies[N_filled])) - 2,
                0,
            )

            val_at_freq = CubicSpline(
                only_pos_freqs[start_ellm:],
                only_pos_fd[start_ellm:],
            )(frequencies_to_evaluate)

            waveform_modes[f"{ell},{m}"] = np.concatenate(
                (result_SPA[(ell, m)], val_at_freq)
            )

        else:
            waveform_modes[f"{ell},{m}"] = result_SPA[(ell, m)]
    return waveform_modes
