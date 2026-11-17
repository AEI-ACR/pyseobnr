from __future__ import annotations

import logging
import numbers
import re
import warnings
from copy import deepcopy
from typing import Any, Callable, Final

import lal
import numpy as np
from pygsl_lite import spline
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ..eob.dynamics.integrate_ode_tidal import compute_dynamics_opt_tidal
from ..eob.dynamics.postadiabatic_C import Kerr_ISCO
from ..eob.dynamics.postadiabatic_C_fast import (
    compute_combined_dynamics as compute_combined_dynamics_fast,
)
from ..eob.fits import GSF_amplitude_fits, NR_deltaT, NR_deltaT_NS, a6_NS, dSO
from ..eob.fits.EOB_fits import NQC_DIP_MARGIN, NQC_MAX_AMPLITUDE_FACTOR, NQC_MAX_DIP
from ..eob.fits.fits_Hamiltonian import NR_deltaT_Tidal
from ..eob.hamiltonian import Hamiltonian
from ..eob.utils.containers import EOBParams
from ..eob.utils.universal_relations import (
    LowestFmodeResonance,
    NSStoppingConditions,
    UniversalRelationlambda3TidalVSlambda2Tidal,
    UniversalRelationomega02TidalVSlambda2Tidal,
    UniversalRelationomega03TidalVSlambda3Tidal,
    UniversalRelationQuadMonVSlambda2Tidal,
    UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole,
    UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole,
    UniversalRelationSpinShiftomega02VSlambda2Tidal,
    UniversalRelationSpinShiftomega03VSlambda2Tidal,
    smooth_step,
)
from ..eob.waveform.compute_hlms import (
    BNS_NQC_correction,
    apply_nqc_corrections,
    compute_tidal_tapering_v5T,
    concatenate_modes,
    interpolate_modes_fast,
    orbital_phase_interpolant,
)
from ..eob.waveform.stationary_phase_plus_fft import (
    compute_fd_polarizations_via_spa_plus_fft,
    get_SPA_spline_fast,
)
from ..eob.waveform.waveform import compute_hlms as compute_hlms_new
from ..eob.waveform.waveform import compute_newtonian_prefixes
from .model import Model
from .SEOBNRv5Base import SEOBNRv5ModelBase

logger = logging.getLogger(__name__)


def _time_of_separation(
    intrp_r: spline.cspline, t_fine: np.ndarray, r_fine: np.ndarray, r_target: float
) -> float:
    """Time at which the splined separation first crosses ``r_target``.

    The crossing is bracketed by the two knots of ``r_fine`` around the first
    sign change and solved on the spline (``intrp_r``, initialised on
    ``t_fine``, ``r_fine``) with Brent's method: the exact crossing of the
    interpolant, where the former scan of a 1e-3 M grid returned the nearest
    grid point. Without a crossing in the fine dynamics (``r_target`` is reached
    before or after them) the closest knot is returned, as the scan did.

    Args:
        intrp_r: GSL cubic spline of ``r_fine`` over ``t_fine``
        t_fine (np.ndarray): times of the fine dynamics
        r_fine (np.ndarray): separation on the fine dynamics
        r_target (float): the separation to locate

    Returns:
        float: the time of the crossing
    """
    delta = r_fine - r_target
    crossings = np.flatnonzero(np.sign(delta[:-1]) != np.sign(delta[1:]))
    if len(crossings) == 0:
        return t_fine[np.abs(delta).argmin()]
    i = crossings[0]
    return brentq(
        lambda t: intrp_r.eval_e(t) - r_target, t_fine[i], t_fine[i + 1], xtol=1e-12
    )


class SEOBNRv5THM_opt(Model, SEOBNRv5ModelBase):  # noqa: N801
    """
    Represents an aligned-spin waveform model for binary neutron stars, built on the
    binary-black-hole model SEOBNRv5HM.

    Compared to SEOBNRv5HM, the model includes

    * adiabatic and dynamical (f-mode) tides of quadrupolar and octupolar order and the
      spin-induced quadrupole, octupole and hexadecapole of each star in the Hamiltonian
      (:py:class:`~pyseobnr.eob.hamiltonian.Ham_align_v5T.Ham_align_DT_C`),
    * tidal contributions to the factorized modes and the radiation-reaction force,
    * a merger time calibrated to binary-neutron-star numerical-relativity simulations,
      a phenomenological model of the pre-merger (2,2) mode, and a tapering of all modes
      after the merger instead of a ringdown.

    Matter parameters that are not given are computed from the quadrupolar tidal
    deformabilities through quasi-universal relations
    (:py:mod:`pyseobnr.eob.utils.universal_relations`). A body with vanishing tidal
    deformability is treated as a black hole. Negative tidal deformabilities are only
    accepted with the setting ``allow_negative_tides``.

    The model is described in [Haberland2025]_; its frequency-domain version (stationary
    phase approximation combined with an FFT of the late inspiral and merger, used when
    the setting ``stationary_phase_approximation`` is ``True``) in [Haberland2026]_.
    """

    def __init__(
        self,
        q: float,
        chi_1: float,
        chi_2: float,
        omega0: float,
        H: Hamiltonian,  # noqa: N806
        RR: Callable,  # noqa: N806
        settings: dict[Any, Any] = None,
        lambda2Tidal1: float = 0.0,  # noqa: N806
        lambda2Tidal2: float = 0.0,  # noqa: N806
        omega02Tidal1: float | None = None,  # noqa: N806
        omega02Tidal2: float | None = None,  # noqa: N806
        spinshiftomega02Tidal1: float | None = None,  # noqa: N806
        spinshiftomega02Tidal2: float | None = None,  # noqa: N806
        lambda3Tidal1: float | None = None,  # noqa: N806
        lambda3Tidal2: float | None = None,  # noqa: N806
        omega03Tidal1: float | None = None,  # noqa: N806
        omega03Tidal2: float | None = None,  # noqa: N806
        spinshiftomega03Tidal1: float | None = None,  # noqa: N806
        spinshiftomega03Tidal2: float | None = None,  # noqa: N806
        CES21: float | None = None,  # noqa: N806
        CES22: float | None = None,  # noqa: N806
        CBS31: float | None = None,  # noqa: N806
        CBS32: float | None = None,  # noqa: N806
        CES41: float | None = None,  # noqa: N806
        CES42: float | None = None,  # noqa: N806
        BBH_model=None,
    ) -> None:
        """
        Initialize the aligned-spin SEOBNRv5THM (tidal) approximant.

        All matter parameters of a body are dimensionless and normalized by the mass of
        that body (:math:`G=c=1`). The defaults ``None`` let the model compute the
        parameter from quasi-universal relations
        (:py:mod:`pyseobnr.eob.utils.universal_relations`), see
        :py:meth:`_apply_universal_relations`.
        If ``lambda2Tidal1`` (``lambda2Tidal2``) is 0, the primary (secondary) is a black
        hole: its other matter parameters take their black-hole values unless they are
        given. Negative tidal deformabilities raise a ``ValueError`` unless the setting
        ``allow_negative_tides`` is ``True``; a body with negative ``lambda2Tidal`` is
        then treated like a black hole with that deformability.

        :param q: Mass ratio :math:`m_1/m_2 \\ge 1`.
        :param chi_1: Dimensionless z-component of the primary spin.
        :param chi_2: Dimensionless z-component of the secondary spin.
        :param omega0: Initial orbital frequency (geometric units, M=1). It is lowered (with
            a warning) to at most 0.015 and to at most :math:`1.4^{-3/2}` times the
            orbital frequency of the first f-mode resonance (see
            :py:func:`~pyseobnr.eob.utils.universal_relations.LowestFmodeResonance`), and
            to the reference frequency ``f_ref`` of the settings if that is lower.
        :param H: Hamiltonian class to use, instantiated with the EOB parameters of the
            model (:py:class:`~pyseobnr.eob.hamiltonian.Ham_align_v5T.Ham_align_DT_C`).
        :param RR: Radiation-reaction force to use.
        :param settings: Model settings overriding the defaults of
            :py:meth:`_default_settings`: ``M`` (total mass in solar masses, 3), ``dt``
            (time spacing in seconds), ``postadiabatic`` (``True``), ``return_modes``
            (``[(2, 2), (2, 1), (3, 3), (4, 4)]``), ``spinshift`` and ``spinmultipoles``
            (``True``, include the spin-induced shifts of the f-mode frequencies and the
            spin-induced multipoles), ``allow_negative_tides`` (``False``, accept
            negative tidal deformabilities). Other keys read by the model include ``f_ref``
            (reference frequency in Hz), ``lmax``, ``lmax_nyquist``, ``PA_order``,
            ``tol_PA``, ``rtol_ode``, ``atol_ode``, ``step_back``, ``DeltaT`` (overrides
            the NR-calibrated time between the reference point and the merger),
            ``tau_phase``, ``extra_PN_terms``, ``extra_tidal_terms`` and, for the
            frequency-domain version, ``stationary_phase_approximation``, ``frequency_array`` and
            ``conditioning_tapers``.
        :param lambda2Tidal1: Quadrupolar adiabatic tidal deformability of the primary,
            :math:`\\Lambda_{2} = \\frac{2}{3} k_2 C^{-5}` with Love number :math:`k_2`
            and compactness :math:`C`. 0 for a black hole; negative values need the
            setting ``allow_negative_tides``.
        :param lambda2Tidal2: Quadrupolar adiabatic tidal deformability of the secondary,
            as ``lambda2Tidal1``.
        :param omega02Tidal1: Angular frequency :math:`m_1 \\omega_{02}` of the quadrupolar
            f-mode of the non-rotating primary. ``None`` (default) for the
            quasi-universal relation with ``lambda2Tidal1``, 0. for adiabatic tides. The
            resonance is at ``omega02Tidal1 + spinshiftomega02Tidal1``.
        :param omega02Tidal2: Same as ``omega02Tidal1`` for the secondary.
        :param spinshiftomega02Tidal1: Spin-induced shift of the quadrupolar f-mode
            angular frequency of the primary, in units of :math:`1/m_1`. ``None``
            (default) for the quasi-universal relation with ``lambda2Tidal1``, ``chi_1``
            and the f-mode frequency, 0. to ignore this effect.
        :param spinshiftomega02Tidal2: Same as ``spinshiftomega02Tidal1`` for the secondary.
        :param lambda3Tidal1: Octupolar adiabatic tidal deformability of the primary,
            :math:`\\Lambda_{3} = \\frac{2}{15} k_3 C^{-7}`. ``None`` (default) for the
            quasi-universal relation with ``lambda2Tidal1``, 0. to switch off octupolar
            (adiabatic and dynamical) tides.
        :param lambda3Tidal2: Same as ``lambda3Tidal1`` for the secondary.
        :param omega03Tidal1: Angular frequency :math:`m_1 \\omega_{03}` of the octupolar
            f-mode of the non-rotating primary. ``None`` (default) for the
            quasi-universal relation with the octupolar deformability, 0. for adiabatic
            octupolar tides.
        :param omega03Tidal2: Same as ``omega03Tidal1`` for the secondary.
        :param spinshiftomega03Tidal1: Spin-induced shift of the octupolar f-mode angular
            frequency of the primary, in units of :math:`1/m_1`. ``None`` (default) for
            the quasi-universal relation, 0. to ignore this effect.
        :param spinshiftomega03Tidal2: Same as ``spinshiftomega03Tidal1`` for the secondary.
        :param CES21: Spin-induced quadrupole (quadrupole-monopole) coefficient
            :math:`\\kappa_1 = C_{ES^2}` of the primary. ``None`` (default) for the
            quasi-universal relation with ``lambda2Tidal1``, 1. for the black-hole value.
        :param CES22: Same as ``CES21`` for the secondary.
        :param CBS31: Spin-induced octupole coefficient :math:`C_{BS^3}` of the primary.
            ``None`` (default) for the quasi-universal relation with ``CES21``, 1. for the
            black-hole value.
        :param CBS32: Same as ``CBS31`` for the secondary.
        :param CES41: Spin-induced hexadecapole coefficient :math:`C_{ES^4}` of the
            primary. ``None`` (default) for the quasi-universal relation with ``CES21``,
            1. for the black-hole value.
        :param CES42: Same as ``CES41`` for the secondary.
        :param BBH_model: Not used to compute the waveform
            (:py:func:`~pyseobnr.generate_waveform.generate_modes_opt` passes ``None``).
            If given, the NQC coefficients of this model are stored in the attribute
            ``BBH_NQCs``.
        """

        super().__init__()

        self.settings = self._default_settings()
        # If we were given settings, override the defaults
        if settings is not None:
            self.settings.update(**settings)

        self.use_nqcs = self.settings["use_nqcs"]

        self.M = self.settings["M"]
        self.q = q

        self.chi_1 = chi_1
        self.chi_2 = chi_2

        self.chi1_v = np.array([0.0, 0.0, self.chi_1])
        self.chi2_v = np.array([0.0, 0.0, self.chi_2])

        self.NR_deltaT = 0

        self.RR = RR

        self.m_1 = q / (1.0 + q)
        self.m_2 = 1.0 / (1 + q)

        # self.nu = self.m_1 * self.m_2 / (self.m_1 + self.m_2) ** 2
        self.nu = q / (1.0 + q) ** 2

        if BBH_model is not None:
            self.BBH_NQCs = BBH_model.nqc_coeffs
            self.nqc_coeffs = BBH_model.nqc_coeffs

        self._check_matter_parameters(
            lambda2Tidal1=lambda2Tidal1,
            lambda2Tidal2=lambda2Tidal2,
            omega02Tidal1=omega02Tidal1,
            omega02Tidal2=omega02Tidal2,
            spinshiftomega02Tidal1=spinshiftomega02Tidal1,
            spinshiftomega02Tidal2=spinshiftomega02Tidal2,
            lambda3Tidal1=lambda3Tidal1,
            lambda3Tidal2=lambda3Tidal2,
            omega03Tidal1=omega03Tidal1,
            omega03Tidal2=omega03Tidal2,
            spinshiftomega03Tidal1=spinshiftomega03Tidal1,
            spinshiftomega03Tidal2=spinshiftomega03Tidal2,
            CES21=CES21,
            CES22=CES22,
            CBS31=CBS31,
            CBS32=CBS32,
            CES41=CES41,
            CES42=CES42,
        )

        # Using Universal relations if necessary
        self._apply_universal_relations(
            lambda2Tidal1,
            lambda2Tidal2,
            omega02Tidal1,
            omega02Tidal2,
            spinshiftomega02Tidal1,
            spinshiftomega02Tidal2,
            lambda3Tidal1,
            lambda3Tidal2,
            omega03Tidal1,
            omega03Tidal2,
            spinshiftomega03Tidal1,
            spinshiftomega03Tidal2,
            CES21,
            CES22,
            CBS31,
            CBS32,
            CES41,
            CES42,
            self.chi_1,
            self.chi_2,
        )

        # For the input value fits we also need the (not rescaled) kappa^T_2
        # parameter that is often used in the literature
        self.kappaT = (
            3
            * self.nu
            * (self.m_1**3 * self.lambda2Tidal1 + self.m_2**3 * self.lambda2Tidal2)
        )

        # Rescaling the dimensionless quantities originally normalized as e.g.
        # m_A * omega_{0l,A} to the EOB definition in terms of the total mass
        # M * omega_{0l,A} (and similarly for all other quantites)
        self.lambda2Tidal1 = self.lambda2Tidal1 * pow(self.m_1, 5)
        self.lambda2Tidal2 = self.lambda2Tidal2 * pow(self.m_2, 5)
        self.omega02Tidal1 = self.omega02Tidal1 / self.m_1
        self.omega02Tidal2 = self.omega02Tidal2 / self.m_2
        self.lambda3Tidal1 = self.lambda3Tidal1 * pow(self.m_1, 7)
        self.lambda3Tidal2 = self.lambda3Tidal2 * pow(self.m_2, 7)
        self.omega03Tidal1 = self.omega03Tidal1 / self.m_1
        self.omega03Tidal2 = self.omega03Tidal2 / self.m_2
        if self.settings["spinshift"]:
            self.spinshiftomega02Tidal1 = self.spinshiftomega02Tidal1 / self.m_1
            self.spinshiftomega02Tidal2 = self.spinshiftomega02Tidal2 / self.m_2
            self.spinshiftomega03Tidal1 = self.spinshiftomega03Tidal1 / self.m_1
            self.spinshiftomega03Tidal2 = self.spinshiftomega03Tidal2 / self.m_2
        else:
            self.spinshiftomega02Tidal1 = 0.0
            self.spinshiftomega02Tidal2 = 0.0
            self.spinshiftomega03Tidal1 = 0.0
            self.spinshiftomega03Tidal2 = 0.0
        if not self.settings["spinmultipoles"]:
            self.CES21 = 1.0
            self.CES22 = 1.0
            self.CBS31 = 1.0
            self.CBS32 = 1.0
            self.CES41 = 1.0
            self.CES42 = 1.0

        self._check_fmode_resonances()

        # Calculating the small parameter $\epsilon$ as in eq. 5a of
        # http://arxiv.org/abs/1812.08643 - there's no need to recompute it later
        self.sqrtepsilon2Tidal1 = np.sqrt(
            256.0
            * self.nu
            / 5
            * ((self.omega02Tidal1 + self.spinshiftomega02Tidal1) / 2) ** (5 / 3)
        )
        self.sqrtepsilon2Tidal2 = np.sqrt(
            256.0
            * self.nu
            / 5
            * ((self.omega02Tidal2 + self.spinshiftomega02Tidal2) / 2) ** (5 / 3)
        )

        self.sqrtepsilon3Tidal1 = np.sqrt(
            256.0
            * self.nu
            / 5
            * ((self.omega03Tidal1 + self.spinshiftomega03Tidal1) / 3) ** (5 / 3)
        )
        self.sqrtepsilon3Tidal2 = np.sqrt(
            256.0
            * self.nu
            / 5
            * ((self.omega03Tidal2 + self.spinshiftomega03Tidal2) / 3) ** (5 / 3)
        )

        # Deal with reference and starting frequencies
        self.f_ref = self.settings.get(
            "f_ref", omega0 / (self.M * lal.MTSUN_SI * np.pi)
        )

        # Start at omega = 0.015 at the latest, chosen arbitrarily as a point where
        # a lot of the NR simulations start, and outside 1.4 times the radius
        # r = omega^(-2/3) of the first f-mode resonance (omega <= 0.60 omega_res_min),
        # where the post-adiabatic route hands over to the ODE for the same reason:
        # closer to it the tidal response is no longer adiabatic, and for
        # deformable, counter-rotating stars the circular orbits already end there.
        self.omega_res_min = LowestFmodeResonance(self)
        omega_start = min(omega0, 0.015, self.omega_res_min / 1.4**1.5)
        if omega_start < omega0:
            logger.warning("Short waveform, changing omega0")
            omega0 = omega_start
        self.f0 = omega0 / (self.M * lal.MTSUN_SI * np.pi)
        self.omega0 = omega0

        if np.abs(self.f_ref - self.f0) > 1e-10:
            # The reference frequency is not the same as the starting frequency
            # If the starting frequency is smaller than the reference frequency,
            # we don't need to adjust anything here, and will account for this
            # with a phase shift of the dynamics.
            # If the reference frequency is _less_ than the starting frequency
            # then just change the starting frequency to the reference frequency
            if self.f_ref < self.f0:
                self.omega0 = self.f_ref * (self.M * lal.MTSUN_SI * np.pi)
                self.f0 = self.omega0 / (self.M * lal.MTSUN_SI * np.pi)

        # The choice of step-back is determined by the range of
        # NR_deltaT in the parameter space of application.
        # The largest value is reached for maximum q and
        # maximum negative spins. The default choice of 250
        # is valid for q<=100 and spins between -1 and 1
        self.step_back = self.settings.get("step_back", 250.0)
        self.chi_S = (self.chi_1 + self.chi_2) / 2
        self.chi_A = (self.chi_1 - self.chi_2) / 2
        self.ap = self.m_1 * self.chi_1 + self.m_2 * self.chi_2
        self.am = self.m_1 * self.chi_1 - self.m_2 * self.chi_2
        self.dt = self.settings["dt"]
        self.delta_T = self.dt / (self.M * lal.MTSUN_SI)
        self.f_nyquist = 0.5 / self.delta_T

        # print(f"In SI units, dt = {self.dt}. In geometric units, with M={self.M}, delta_T={self.delta_T}")
        self.prefixes = compute_newtonian_prefixes(self.m_1, self.m_2)

        self.tplspin = (1 - 2 * self.nu) * self.chi_S + (self.m_1 - self.m_2) / (
            self.m_1 + self.m_2
        ) * self.chi_A

        self.phys_pars = dict(
            m_1=self.m_1,
            m_2=self.m_2,
            chi_1=self.chi_1,
            chi_2=self.chi_2,
            a1=abs(self.chi_1),
            a2=abs(self.chi_2),
            chi1_v=self.chi1_v,
            chi2_v=self.chi2_v,
            H_val=0.0,  # Only used in SEOBNRv5PHM
            lN=np.array([0.0, 0.0, 1.0]),  # Only used in SEOBNRv5PHM
            lambda2Tidal1=self.lambda2Tidal1,
            lambda2Tidal2=self.lambda2Tidal2,
            omega02Tidal1=self.omega02Tidal1,
            omega02Tidal2=self.omega02Tidal2,
            spinshiftomega02Tidal1=self.spinshiftomega02Tidal1,
            spinshiftomega02Tidal2=self.spinshiftomega02Tidal2,
            lambda3Tidal1=self.lambda3Tidal1,
            lambda3Tidal2=self.lambda3Tidal2,
            omega03Tidal1=self.omega03Tidal1,
            omega03Tidal2=self.omega03Tidal2,
            spinshiftomega03Tidal1=self.spinshiftomega03Tidal1,
            spinshiftomega03Tidal2=self.spinshiftomega03Tidal2,
            sqrtepsilon2Tidal1=self.sqrtepsilon2Tidal1,
            sqrtepsilon2Tidal2=self.sqrtepsilon2Tidal2,
            sqrtepsilon3Tidal1=self.sqrtepsilon3Tidal1,
            sqrtepsilon3Tidal2=self.sqrtepsilon3Tidal2,
            omega=self.omega0,
            omega_circ=self.omega0,
            CES21=self.CES21,
            CES22=self.CES22,
            CBS31=self.CBS31,
            CBS32=self.CBS32,
            CES41=self.CES41,
            CES42=self.CES42,
        )

        # Figure out which modes need to be
        # i) computed
        # ii) returned
        # The situation where those match can be e.g. when the user
        # asks for mixed modes so we must compute all the modes
        # that are needed even if we will not return them

        # All the modes we will need to output
        self.return_modes = self.settings.get("return_modes", None)

        # Check that the modes are valid, i.e. something we
        # can return
        self.max_ell_returned = self._validate_modes(settings)
        # By default only the l = 2 modes are checked: the higher modes may be aliased
        self.lmax_nyquist = self.settings.get("lmax_nyquist", 2)
        # Now deal with which mixed modes the user wants, if any

        # self.mixed_modes = [(3, 2), (4, 3)]
        # self.mixed_modes = [x for x in self.mixed_modes if x in self.return_modes]

        # All the modes we need to compute. This can be a larger list
        # than the returned modes, e.g. when we need certain modes to
        # do mode mixing
        self.computed_modes = deepcopy(self.return_modes)
        # Make sure the array contains what we need
        # self._ensure_consistency()

        self._initialize_params(phys_pars=self.phys_pars)
        # Initialize the Hamiltonian
        self.H = H(self.eob_pars)

        # validate some of the parameters as the settings have been set
        self._validate_convention_parameters()

        self.settings["postadiabatic_type"] = self.settings.get(
            "postadiabatic_type", "analytic"
        )
        if self.settings["postadiabatic_type"] not in ["analytic"]:
            raise ValueError("Incorrect value for postadiabatic_type")
        self.PA_order: Final = self.settings.get("PA_order", 8)

    def _default_settings(self) -> dict[str, Any]:
        """
        Default settings of the model.

        * ``M``: total mass in solar masses (3),
        * ``dt``: time spacing of the returned modes, in seconds,
        * ``postadiabatic``: use the post-adiabatic dynamics for the early inspiral
          (``True``),
        * ``return_modes``: modes to return (``[(2, 2), (2, 1), (3, 3), (4, 4)]``); the
          model can return any of the modes (2,2), (2,1), (3,3), (3,2), (4,4), (4,3) and
          (5,5), and the (2,2) mode has to be included,
        * ``spinshift``: include the spin-induced shifts of the f-mode frequencies
          (``True``); if ``False`` they are set to 0,
        * ``spinmultipoles``: include the spin-induced multipoles of the neutron stars
          (``True``); if ``False`` their coefficients are set to the black-hole value 1,
        * ``allow_negative_tides``: accept negative tidal deformabilities
          ``lambda2Tidal`` and ``lambda3Tidal`` (``False``: they raise a ``ValueError``),
        * ``debug`` and ``use_nqcs`` are not used by this model.

        :returns: the dictionary of default settings.
        """
        settings = dict(
            M=3.0,  # Total mass in solar masses
            dt=1.4776472842923804e-05,  # Desired time spacing, *in seconds*
            debug=False,  # Run in debug mode
            postadiabatic=True,  # Use postadiabatic?
            # (3, 2), (4, 3) and (5, 5) are available on request
            return_modes=[(2, 2), (2, 1), (3, 3), (4, 4)],
            use_nqcs=True,  # Use NQCs?
            spinshift=True,  # Use spinshift in keff?
            spinmultipoles=True,
            allow_negative_tides=False,
        )
        return settings

    def _initialize_params(
        self, *, phys_pars: dict | None, eob_pars: EOBParams | None = None
    ):
        """
        Re-initialize all parameters to make sure everything is reset.

        The EOB parameters are created with the tidal parameters
        (``tidal_model=True``), and the flux options ``extra_PN_terms`` and
        ``extra_tidal_terms`` (tidal contributions to the modes and the flux)
        are read from the settings.
        """
        assert eob_pars is None
        super()._initialize_params(
            phys_pars=phys_pars,
            eob_pars=EOBParams(
                phys_pars,
                {},
                mode_array=list(self.computed_modes),
                tidal_model=True,
            ),
        )

        assert self.eob_pars.tidal_params is not None

        self.eob_pars.flux_params.extra_PN_terms = self.settings.get(
            "extra_PN_terms", True
        )
        self.eob_pars.flux_params.extra_tidal_terms = self.settings.get(
            "extra_tidal_terms", True
        )

    def _validate_convention_parameters(self) -> None:
        if self.settings.get(
            "convention_coprecessing_phase22_set_to_0_at_reference_frequency", False
        ):
            raise ValueError(
                "Convention 'convention_coprecessing_phase22_set_to_0_at_reference_frequency' "
                "not supported by the model SEOBNRv5THM"
            )

        if self.settings.get(
            "convention_t0_set_to_0_at_coprecessing_amplitude22_peak", False
        ):
            raise ValueError(
                "Convention 'convention_t0_set_to_0_at_coprecessing_amplitude22_peak' "
                "not supported by the model SEOBNRv5THM"
            )

    def __call__(self):
        """
        Waveform model evaluation.

        Sets the time between the reference point of the dynamics and the merger,
        ``NR_deltaT`` (the binary-neutron-star fit
        :py:func:`~pyseobnr.eob.fits.fits_Hamiltonian.NR_deltaT_Tidal` plus the spin
        dependence of SEOBNRv5HM, unless given as the setting ``DeltaT``), the
        calibration coefficients of the Hamiltonian and the second-order self-force
        amplitude coefficients, and then computes the waveform with
        :py:meth:`_evaluate_model`.
        """
        # Initialize the containers
        self._initialize_params(phys_pars=self.phys_pars)

        # Compute the shift from reference point to peak of (2,2) mode
        NR_deltaT_fit_BBH = NR_deltaT_NS(self.nu) + NR_deltaT(  # noqa: N806
            self.nu, self.ap, self.am
        )
        self.NR_deltaT_BBH = NR_deltaT_fit_BBH

        self.NR_deltaT = self.settings.get(
            "DeltaT",
            (
                NR_deltaT_Tidal(self.nu, self.kappaT)
                + NR_deltaT(self.nu, self.ap, self.am)
            ),
        )

        if self.NR_deltaT > 300:
            self.step_back += self.NR_deltaT
        # Set the Hamiltonian coefficients
        self._set_H_coeffs()
        # Set the GSF contributions to the waveform
        gsf_coeffs = GSF_amplitude_fits(self.nu)
        keys = gsf_coeffs.keys()
        # The following is just a fancy way of passing the coeffs
        for key in keys:
            tmp = re.findall(r"h(\d)(\d)_v(\d+)", key)
            if tmp:
                l, m, v = [int(x) for x in tmp[0]]
                self.eob_pars.flux_params.extra_coeffs[l, m, v] = gsf_coeffs[key]
            else:
                tmp = re.findall(r"h(\d)(\d)_vlog(\d+)", key)
                if tmp:
                    l, m, v = [int(x) for x in tmp[0]]
                    self.eob_pars.flux_params.extra_coeffs_log[l, m, v] = gsf_coeffs[
                        key
                    ]
        self._evaluate_model()

    def _apply_universal_relations(
        self,
        lambda2Tidal1,  # noqa: N806
        lambda2Tidal2,  # noqa: N806
        omega02Tidal1,  # noqa: N806
        omega02Tidal2,  # noqa: N806
        spinshiftomega02Tidal1,  # noqa: N806
        spinshiftomega02Tidal2,  # noqa: N806
        lambda3Tidal1,  # noqa: N806
        lambda3Tidal2,  # noqa: N806
        omega03Tidal1,  # noqa: N806
        omega03Tidal2,  # noqa: N806
        spinshiftomega03Tidal1,  # noqa: N806
        spinshiftomega03Tidal2,  # noqa: N806
        CES21,  # noqa: N806
        CES22,  # noqa: N806
        CBS31,  # noqa: N806
        CBS32,  # noqa: N806
        CES41,  # noqa: N806
        CES42,  # noqa: N806
        chi_1,
        chi_2,
    ):
        """
        Set the matter parameters of both bodies, computing those given as ``None``
        from quasi-universal relations (see Appendix A of [Haberland2025]_ and
        :py:mod:`pyseobnr.eob.utils.universal_relations`):

        * ``omega02Tidal`` from ``lambda2Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationomega02TidalVSlambda2Tidal`),
        * ``spinshiftomega02Tidal`` from ``lambda2Tidal``, the spin and ``omega02Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationSpinShiftomega02VSlambda2Tidal`),
        * ``lambda3Tidal`` from ``lambda2Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationlambda3TidalVSlambda2Tidal`),
        * ``omega03Tidal`` from ``lambda3Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationomega03TidalVSlambda3Tidal`),
        * ``spinshiftomega03Tidal`` from ``lambda2Tidal``, the spin and ``omega03Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationSpinShiftomega03VSlambda2Tidal`),
        * ``CES2`` from ``lambda2Tidal``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationQuadMonVSlambda2Tidal`),
        * ``CBS3`` and ``CES4`` from ``CES2``
          (:py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole`,
          :py:func:`~pyseobnr.eob.utils.universal_relations.UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole`).

        Each relation uses the values of the previous lines, whether given or computed.
        A body with ``lambda2Tidal = 0`` is a black hole, and a body with negative
        ``lambda2Tidal`` is no neutron star either: no relation is used for them, the
        parameters that are not given take their black-hole values (0 for the f-mode
        frequencies, their shifts and the octupolar deformability, 1 for the
        spin-induced multipole coefficients). Negative ``lambda2Tidal`` or
        ``lambda3Tidal`` raise a ``ValueError`` unless the setting
        ``allow_negative_tides`` is ``True``. The parameters are stored as attributes,
        still normalized by the mass of each body.
        """

        if not self.settings["allow_negative_tides"]:
            for name, value in (
                ("lambda2Tidal1", lambda2Tidal1),
                ("lambda2Tidal2", lambda2Tidal2),
                ("lambda3Tidal1", lambda3Tidal1),
                ("lambda3Tidal2", lambda3Tidal2),
            ):
                if value is not None and value < 0.0:
                    raise ValueError(
                        f"{name} = {value} is negative. Negative tidal deformabilities "
                        "are only accepted with the setting allow_negative_tides=True."
                    )

        self.lambda2Tidal1 = lambda2Tidal1
        self.lambda2Tidal2 = lambda2Tidal2

        if lambda2Tidal1 > 0.0:
            if omega02Tidal1 is None:
                self.omega02Tidal1 = UniversalRelationomega02TidalVSlambda2Tidal(
                    lambda2Tidal1
                )
            else:
                self.omega02Tidal1 = omega02Tidal1

            if spinshiftomega02Tidal1 is None:
                self.spinshiftomega02Tidal1 = (
                    UniversalRelationSpinShiftomega02VSlambda2Tidal(
                        lambda2Tidal1, chi_1, self.omega02Tidal1
                    )
                )
            else:
                self.spinshiftomega02Tidal1 = spinshiftomega02Tidal1

            if lambda3Tidal1 is None:
                self.lambda3Tidal1 = UniversalRelationlambda3TidalVSlambda2Tidal(
                    lambda2Tidal1
                )
            else:
                self.lambda3Tidal1 = lambda3Tidal1

            if omega03Tidal1 is None:
                self.omega03Tidal1 = UniversalRelationomega03TidalVSlambda3Tidal(
                    self.lambda3Tidal1
                )
            else:
                self.omega03Tidal1 = omega03Tidal1

            if spinshiftomega03Tidal1 is None:
                self.spinshiftomega03Tidal1 = (
                    UniversalRelationSpinShiftomega03VSlambda2Tidal(
                        self.lambda2Tidal1, chi_1, self.omega03Tidal1
                    )
                )
            else:
                self.spinshiftomega03Tidal1 = spinshiftomega03Tidal1

            if CES21 is None:
                self.CES21 = UniversalRelationQuadMonVSlambda2Tidal(lambda2Tidal1)
                CES21 = self.CES21  # noqa: N806
            else:
                self.CES21 = CES21

            if CBS31 is None:
                self.CBS31 = (
                    UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(CES21)
                )
            else:
                self.CBS31 = CBS31

            if CES41 is None:
                self.CES41 = (
                    UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole(
                        CES21
                    )
                )
            else:
                self.CES41 = CES41
        else:
            # Black hole or negative deformability: no quasi-universal relations,
            # black-hole values for the parameters that are not given
            self.omega02Tidal1 = 0.0 if omega02Tidal1 is None else omega02Tidal1
            self.spinshiftomega02Tidal1 = (
                0.0 if spinshiftomega02Tidal1 is None else spinshiftomega02Tidal1
            )
            self.lambda3Tidal1 = 0.0 if lambda3Tidal1 is None else lambda3Tidal1
            self.omega03Tidal1 = 0.0 if omega03Tidal1 is None else omega03Tidal1
            self.spinshiftomega03Tidal1 = (
                0.0 if spinshiftomega03Tidal1 is None else spinshiftomega03Tidal1
            )
            self.CES21 = 1.0 if CES21 is None else CES21
            self.CBS31 = 1.0 if CBS31 is None else CBS31
            self.CES41 = 1.0 if CES41 is None else CES41

        if lambda2Tidal2 > 0.0:
            if omega02Tidal2 is None:
                self.omega02Tidal2 = UniversalRelationomega02TidalVSlambda2Tidal(
                    lambda2Tidal2
                )
            else:
                self.omega02Tidal2 = omega02Tidal2
            if spinshiftomega02Tidal2 is None:
                self.spinshiftomega02Tidal2 = (
                    UniversalRelationSpinShiftomega02VSlambda2Tidal(
                        lambda2Tidal2, chi_2, self.omega02Tidal2
                    )
                )
            else:
                self.spinshiftomega02Tidal2 = spinshiftomega02Tidal2

            if lambda3Tidal2 is None:
                self.lambda3Tidal2 = UniversalRelationlambda3TidalVSlambda2Tidal(
                    lambda2Tidal2
                )
            else:
                self.lambda3Tidal2 = lambda3Tidal2

            if omega03Tidal2 is None:
                self.omega03Tidal2 = UniversalRelationomega03TidalVSlambda3Tidal(
                    self.lambda3Tidal2
                )
            else:
                self.omega03Tidal2 = omega03Tidal2

            if spinshiftomega03Tidal2 is None:
                self.spinshiftomega03Tidal2 = (
                    UniversalRelationSpinShiftomega03VSlambda2Tidal(
                        self.lambda2Tidal2, chi_2, self.omega03Tidal2
                    )
                )
            else:
                self.spinshiftomega03Tidal2 = spinshiftomega03Tidal2

            if CES22 is None:
                self.CES22 = UniversalRelationQuadMonVSlambda2Tidal(lambda2Tidal2)
                CES22 = self.CES22  # noqa: N806
            else:
                self.CES22 = CES22

            if CBS32 is None:
                self.CBS32 = (
                    UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(CES22)
                )
            else:
                self.CBS32 = CBS32

            if CES42 is None:
                self.CES42 = (
                    UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole(
                        CES22
                    )
                )
            else:
                self.CES42 = CES42
        else:
            self.omega02Tidal2 = 0.0 if omega02Tidal2 is None else omega02Tidal2
            self.spinshiftomega02Tidal2 = (
                0.0 if spinshiftomega02Tidal2 is None else spinshiftomega02Tidal2
            )
            self.lambda3Tidal2 = 0.0 if lambda3Tidal2 is None else lambda3Tidal2
            self.omega03Tidal2 = 0.0 if omega03Tidal2 is None else omega03Tidal2
            self.spinshiftomega03Tidal2 = (
                0.0 if spinshiftomega03Tidal2 is None else spinshiftomega03Tidal2
            )
            self.CES22 = 1.0 if CES22 is None else CES22
            self.CBS32 = 1.0 if CBS32 is None else CBS32
            self.CES42 = 1.0 if CES42 is None else CES42

        # additional checks
        for omega_v in 2, 3:
            for tidal_v in 1, 2:
                current_spin_shift = f"spinshiftomega{omega_v:02}Tidal{tidal_v}"
                current_omega = f"omega{omega_v:02}Tidal{tidal_v}"
                if (
                    getattr(self, current_omega) != 0
                    and abs(
                        getattr(self, current_spin_shift) / getattr(self, current_omega)
                    )
                    > 0.9
                ):
                    warnings.warn(
                        f"{current_spin_shift}/{current_omega} > 0.9: the waveform"
                        " generation can fail and is not supported"
                    )

        return

    def _set_H_coeffs(self):  # noqa: N806
        """
        Set the calibration coefficients ``a6`` and ``dSO`` of the Hamiltonian to the
        SEOBNRv5HM values, calibrated to quasi-circular binary-black-hole NR waveforms
        (they are not recalibrated with matter).
        """
        # Actual coeffs inside the Hamiltonian
        a6_fit = a6_NS(self.nu)
        dSO_fit = dSO(self.nu, self.ap, self.am)  # noqa: N806

        self.H.calibration_coeffs.a6 = a6_fit
        self.H.calibration_coeffs.dSO = dSO_fit

    def _check_matter_parameters(self, **matter):
        """
        Raise a ``ValueError`` for a matter parameter that is not a finite real number
        (``None`` selects the quasi-universal relation for all but ``lambda2Tidal``),
        for a negative f-mode frequency and for a spin-induced multipole coefficient
        that is not positive. The sign of the tidal deformabilities is checked in
        :py:meth:`_apply_universal_relations`.
        """
        for name, value in matter.items():
            if value is None and not name.startswith("lambda2Tidal"):
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{name} = {value!r} is not a real number.")
            if not np.isfinite(value):
                raise ValueError(f"{name} = {value} is not finite.")
            if name.startswith(("omega02Tidal", "omega03Tidal")) and value < 0.0:
                raise ValueError(
                    f"{name} = {value} is negative. f-mode frequencies are positive, "
                    "or 0. for adiabatic tides."
                )
            if name.startswith(("CES2", "CBS3", "CES4")) and value <= 0.0:
                raise ValueError(
                    f"{name} = {value} is not positive. Spin-induced multipole "
                    "coefficients are positive (1. for a black hole)."
                )

    def _check_fmode_resonances(self):
        """
        Raise a ``ValueError`` if a spin-shifted f-mode frequency is not positive, or if
        an f-mode frequency of 0 (adiabatic tides) has a spin shift: the effective Love
        numbers ignore that shift, but the f-mode resonance that limits the starting
        frequency and the post-adiabatic dynamics would not.
        """
        for ell in (2, 3):
            for body, mass in ((1, self.m_1), (2, self.m_2)):
                # back from total-mass units to the units of the input
                omega = getattr(self, f"omega0{ell}Tidal{body}") * mass
                shift = getattr(self, f"spinshiftomega0{ell}Tidal{body}") * mass
                if omega == 0.0 and shift != 0.0:
                    raise ValueError(
                        f"spinshiftomega0{ell}Tidal{body} = {shift:.6g}, but "
                        f"omega0{ell}Tidal{body} = 0. (adiabatic tides) has no "
                        "f-mode to shift."
                    )
                if omega > 0.0 and omega + shift <= 0.0:
                    raise ValueError(
                        f"The spin-shifted f-mode frequency omega0{ell}Tidal{body} + "
                        f"spinshiftomega0{ell}Tidal{body} = {omega:.6g} + {shift:.6g} "
                        "is not positive."
                    )

    def _warn_if_merger_undersampled(self, f_resolved: float, resolved_by: str):
        """
        Log a warning if a returned mode ``(l, m)`` with ``l <= lmax_nyquist`` merges
        above ``f_resolved`` (in units of ``1/M``), as SEOBNRv5HM refuses a ringdown
        above the Nyquist frequency. The merger frequency of a mode is ``m / 2`` times
        the (2,2) merger frequency of the NR fit.
        """
        modes = [mode for mode in self.return_modes if mode[0] <= self.lmax_nyquist]
        if not modes:
            return
        ell, emm = max(modes, key=lambda mode: mode[1])
        f_merger = emm / 2 * self.fits_dict["omega"] / (2 * np.pi)
        if f_merger > f_resolved:
            to_hz = 1.0 / (self.M * lal.MTSUN_SI)
            logger.warning(
                f"The ({ell},{emm}) mode merges at {f_merger * to_hz:.0f} Hz (NR fit), "
                f"above {resolved_by} ({f_resolved * to_hz:.0f} Hz): the merger is "
                "aliased. Decrease deltaT, increase f_max in the frequency domain, or "
                "adjust lmax_nyquist (2 checks only the l = 2 modes, 1 disables it)."
            )

    def _evaluate_model(self):
        """
        Evaluation of the model.

        1. Compute the dynamics, with the post-adiabatic approximation in the early
           inspiral if the setting ``postadiabatic`` is ``True``, and the ODE integration
           up to the end of the inspiral (peak of the orbital frequency, turning point of
           :math:`p_r`, or a minimal separation). The post-adiabatic part ends at the
           latest at 1.4 times the orbital radius of the first f-mode resonance.
        2. If the reference frequency differs from the starting frequency, shift the
           orbital phase to 0 at the reference frequency.
        3. Find the attachment (merger) time: ``NR_deltaT`` before the time at which the
           separation equals twice the Kerr ISCO radius of the remnant, at the latest
           the end of the dynamics. For :math:`\\kappa_2^T < 20` it is blended with the
           SEOBNRv5HM attachment time, and if :math:`p_r` has a pronounced turning point
           before it, the model attaches there instead.
        4. Compute the modes on the dynamics and apply the non-quasi-circular correction,
           a single amplitude coefficient for the (2,2) mode
           (:py:func:`~pyseobnr.eob.waveform.compute_hlms.BNS_NQC_correction`); it is
           switched off if it would amplify the mode by more than
           :py:data:`~pyseobnr.eob.fits.EOB_fits.NQC_MAX_AMPLITUDE_FACTOR` anywhere up to
           the attachment, and otherwise lowered where it would give the amplitude a
           second peak before the merger (a fall below an earlier value of more than
           :py:data:`~pyseobnr.eob.fits.EOB_fits.NQC_MAX_DIP`).
        5. Time domain: interpolate the modes to the time step of the settings and attach
           the pre-merger model of the (2,2) mode and the tapering of all modes
           (:py:func:`~pyseobnr.eob.waveform.compute_hlms.compute_tidal_tapering_v5T`).
           Frequency domain (setting ``stationary_phase_approximation``): evaluate each
           mode with the stationary phase approximation in the inspiral and with an FFT of
           the late inspiral and merger
           (:py:mod:`~pyseobnr.eob.waveform.stationary_phase_plus_fft`).

        The modes are stored in ``waveform_modes`` (keys ``"l,m"``, only :math:`m>0`)
        and their times in ``t`` (geometric units, :math:`t=0` at the attachment; 0 in
        the frequency domain), the dynamics in ``dynamics``.

        :raises ValueError: if the waveform generation fails.
        """
        r_ISCO, _ = Kerr_ISCO(  # noqa: N806
            self.chi_1,
            self.chi_2,
            self.m_1,
            self.m_2,
        )

        if self.NR_deltaT > 0:
            r_stop = 0.98 * r_ISCO
        else:
            r_stop = -1

        # We also use stopping conditions based on the peak 22 orbital frequency
        omega_stop_NR, omega_stop_resonance = NSStoppingConditions(  # noqa: N806
            self.eob_pars
        )

        # Step 1: compute the dynamics
        # This includes both the initial conditions
        # and the integration of the ODEs
        try:

            if not self.settings["postadiabatic"]:
                # print('Compute dynamics')
                dynamics_low, dynamics_fine = compute_dynamics_opt_tidal(
                    self.omega0,
                    self.H,
                    self.RR,
                    self.chi_1,
                    self.chi_2,
                    self.m_1,
                    self.m_2,
                    rtol=self.rtol_ode,
                    atol=self.atol_ode,
                    params=self.eob_pars,
                    backend="ode",
                    step_back=self.step_back,
                    r_stop=r_stop,
                    omega_stop_NR=omega_stop_NR,
                    omega_stop_resonance=omega_stop_resonance,
                )
            else:
                assert self.settings["postadiabatic_type"] == "analytic"

                dynamics_low, dynamics_fine = compute_combined_dynamics_fast(
                    self.omega0,
                    self.H,
                    self.RR,
                    self.chi_1,
                    self.chi_2,
                    self.m_1,
                    self.m_2,
                    tol=self.tol_PA,
                    rtol_ode=self.rtol_ode,
                    atol_ode=self.atol_ode,
                    params=self.eob_pars,
                    backend="ode",
                    step_back=self.step_back,
                    PA_order=self.PA_order,
                    r_stop=r_stop,
                    Tidal=True,
                    omega_stop_NR=omega_stop_NR,
                    omega_stop_resonance=omega_stop_resonance,
                    omega_stop_resonance_pa=self.omega_res_min,
                )
                # print(np.shape(dynamics_low))

            len_fine = dynamics_fine[-1, 0] - dynamics_fine[0, 0]
            if len_fine < self.step_back:
                self.step_back = len_fine

            # Combine the low and high dynamics
            dynamics = np.vstack((dynamics_low, dynamics_fine))

            self.dynamics = dynamics
            if np.abs(self.f_ref - self.f0) > 1e-10:
                # Reference frequency is not the same as starting frequency
                # To account for the LAL conventions, shift things so that
                # the orbital phase is 0 at f_ref
                omega_orb = dynamics[:, -2]
                t_d = dynamics[:, 0]
                # Approximate
                f_22 = omega_orb / (self.M * lal.MTSUN_SI * np.pi)
                if self.f_ref > f_22[-1]:
                    logger.error(
                        "Internal function call failed: Input domain error. f_ref is larger than the highest "
                        "frequency in the inspiral!"
                    )
                    raise ValueError(
                        "Internal function call failed: Input domain error. f_ref is larger than the highest "
                        "frequency in the inspiral!"
                    )
                # f_ref is first reached between the two dynamics samples around the
                # first sign change of f_22 - f_ref; the spline is solved there with
                # Brent's method (f_22 - f_ref, not its absolute value, is smooth)
                intrp = CubicSpline(t_d, f_22)
                delta_f = f_22 - self.f_ref
                crossings = np.flatnonzero(
                    np.sign(delta_f[:-1]) != np.sign(delta_f[1:])
                )
                if len(crossings) == 0:
                    logger.error(
                        "Failed to find the time corresponding to requested f_ref."
                    )
                    raise ValueError(
                        "Failed to find the time corresponding to requested f_ref."
                    )
                i_ref = crossings[0]
                t_correct = brentq(
                    lambda x: intrp(x) - self.f_ref,
                    t_d[i_ref],
                    t_d[i_ref + 1],
                    xtol=1e-12,
                )
                phase = dynamics[:, 2]
                intrp_phase = CubicSpline(t_d, phase)
                phase_shift = intrp_phase(t_correct)
                # Shift the phase for all dynamics arrays
                self.dynamics[:, 2] -= phase_shift
                dynamics_low[:, 2] -= phase_shift
                dynamics_fine[:, 2] -= phase_shift

            t_fine = dynamics_fine[:, 0]

            # Step 2: compute the reference point based on 2 * Kerr r_ISCO of remnant
            # with final spin. Note that this is in contrast to how it is done in
            # the BBH case!

            # Also compute the BBH t_attach and transition to BBH

            self.r_ISCO = 2 * r_ISCO
            r_ISCO = 2 * r_ISCO  # noqa: N806

            self.NR_deltaT = self.settings.get(
                "DeltaT",
                (
                    NR_deltaT_Tidal(self.nu, self.kappaT)
                    + NR_deltaT(self.nu, self.ap, self.am)
                ),
            )

            r_fine = dynamics_fine[:, 1]
            # Spline of the separation, shared by the searches for 2 r_ISCO and,
            # for small kappaT, r_ISCO
            intrp_r = spline.cspline(len(t_fine))
            intrp_r.init(t_fine, r_fine)

            if r_ISCO < r_fine[-1]:
                # In some corners of parameter space r_ISCO can be *after*
                # the end of the dynamics. In those cases just use the last
                # point of the dynamics as the reference point
                t_ISCO = t_fine[-1]  # noqa: N806
                logger.debug("2 * Kerr ISCO after the last r in the dynamics")
            else:
                # Find a time corresponding to r_ISCO
                t_ISCO = _time_of_separation(  # noqa: N806
                    intrp_r, t_fine, r_fine, r_ISCO
                )

            # We define the attachment with respect to t_ISCO
            self.t_ISCO = t_ISCO
            t_attach = t_ISCO - self.NR_deltaT
            self.t_attach_predicted = t_attach
            self.t_attach = t_attach

            # If the fit for NR_deltaT is too negative and overshoots the end of the
            # dynamics we attach the MR at the last point
            self.attachment_check = 0.0
            if t_attach > t_fine[-1]:
                self.attachment_check = 1.0
                t_attach = t_fine[-1]
                logger.debug(
                    "NR_deltaT too negative, attaching the MR at the last point of the dynamics, careful!"
                )

            if self.kappaT < 20:
                # BBH case

                r_ISCO_BBH = r_ISCO / 2  # noqa: N806

                if r_ISCO_BBH < r_fine[-1]:
                    # In some corners of parameter space r_ISCO can be *after*
                    # the end of the dynamics. In those cases just use the last
                    # point of the dynamics as the reference point
                    t_ISCO_BBH = t_fine[-1]  # noqa: N806
                    logger.debug("Kerr ISCO after the last r in the dynamics")
                else:
                    # Find a time corresponding to r_ISCO
                    t_ISCO_BBH = _time_of_separation(  # noqa: N806
                        intrp_r, t_fine, r_fine, r_ISCO_BBH
                    )

                # We define the attachment with respect to t_ISCO
                self.t_ISCO_BBH = t_ISCO_BBH
                t_attach_BBH = t_ISCO_BBH - self.NR_deltaT_BBH  # noqa: N806
                self.t_attach_predicted_BBH = t_attach_BBH

                # If the fit for NR_deltaT is too negative and overshoots the end of the
                # dynamics we attach the MR at the last point
                self.attachment_check_BBH = 0.0
                if t_attach_BBH > t_fine[-1]:
                    self.attachment_check_BBH = 1.0
                    t_attach_BBH = t_fine[-1]  # noqa: N806
                    logger.debug(
                        "NR_deltaT too negative, attaching the MR at the last point of the dynamics, careful!"
                    )

                self.t_attach_BBH = t_attach_BBH

                # Transition between BNS and BBH case
                scale = smooth_step(self.kappaT, a=0.0, b=20.0, flip=True)
                # Transition between BNS and BBH case
                t_attach = self.t_attach_BBH * scale + t_attach * (1 - scale)
                self.t_attach = t_attach

            # We have seen this once, so just to guard against that.
            if t_attach < dynamics_fine[0, 0]:
                t_attach = dynamics_fine[min(10, len(dynamics_fine) - 1), 0]

            # The amplitude NQC multiplies the mode by 1 + a1 * q1, with
            # q1 = (p_r / (r * Omega))**2 and a1 fitted at the attachment, so q1
            # should be largest there. After an octupolar f-mode resonance |p_r|
            # can peak and fall back towards zero before the NR-fit attachment,
            # which is then often clipped to the end of the dynamics, where
            # p_r ~ 0 and a1 diverges. Attach instead at the first deep minimum of
            # p_r (maximum of |p_r|), deep meaning that q1 there is more than twice
            # its value at the attachment; shallower wiggles are ignored, and the
            # merger model replaces everything after it. A monotonic plunge has no
            # such minimum and keeps its attachment.
            q1_fine = (  # q1 along the fine dynamics
                dynamics_fine[:, 3] / (dynamics_fine[:, 1] * dynamics_fine[:, -2])
            ) ** 2
            idx_before = np.flatnonzero(t_fine <= t_attach)  # points up to t_attach
            if len(idx_before) > 2:  # a minimum needs three points
                dpr = np.diff(dynamics_fine[idx_before, 3])  # change of p_r per step
                pr_minima = idx_before[  # finding peaks of |p_r|
                    np.flatnonzero((dpr[:-1] < 0) & (dpr[1:] >= 0)) + 1
                ]
                q1_attach = np.interp(t_attach, t_fine, q1_fine)  # q1 at t_attach
                turning = pr_minima[q1_fine[pr_minima] > 2.0 * q1_attach]  # deep ones
                if len(turning):  # at least one deep minimum
                    t_attach = t_fine[turning[0]]  # attach at the first one

            # # Step 3: compute the special calibration coefficients to tame zeros in some odd-m modes
            # input_value_fits = InputValueFits(
            #     self.m_1, self.m_2, [0.0, 0.0, self.chi_1], [0.0, 0.0, self.chi_2]
            # )
            # amp_fits = input_value_fits.hsign()
            # # The following values were determined *empirically*
            # self.amp_thresholds = {
            #     (2, 1): 300,
            #     (4, 3): 200 * self.nu * (1 - 0.8 * self.chi_A),
            #     (5, 5): 2000,
            # }
            # if np.abs(self.q - 1) < 1e-14 and np.abs(self.chi_A) < 1e-14:
            #     pass
            # else:
            #     compute_special_coeffs(
            #         dynamics, t_attach, self.eob_pars, amp_fits, self.amp_thresholds
            #     )

            # Step 4: compute the waveform on finely sampled dynamics
            hlms_fine = compute_hlms_new(dynamics_fine[:, 1:], self.eob_pars)
            omega_orb_fine = dynamics_fine[:, -2]
            # Polar dynamics, r,pr,omega_orb
            polar_dynamics_fine = [
                dynamics_fine[:, 1],
                dynamics_fine[:, 3],
                omega_orb_fine,
            ]

            # Step 5: compute NQCs coeffs
            # Else we use the NQCs similarly to v4T as computed from the BBH limit
            self.nqc_coeffs, self.fits_dict = BNS_NQC_correction(
                hlms_fine,
                t_fine,
                polar_dynamics_fine,
                t_attach,
                0.0,  # explicitly set to 0 because part of t_attach
                self.m_1,
                self.m_2,
                self.chi_1,
                self.chi_2,
                self.kappaT,
            )

            # The fit uses a few points around the attachment, but the NQC
            # multiplies the whole inspiral. Switch the amplitude NQC off (a1 = 0)
            # if it would amplify the mode by more than NQC_MAX_AMPLITUDE_FACTOR
            # anywhere up to and including the attachment: either q1 was larger
            # earlier (a radial excursion after an octupolar f-mode resonance,
            # which a1 > 0 would turn into a spurious bump), or the bare amplitude
            # at the attachment is below 1 / NQC_MAX_AMPLITUDE_FACTOR of the NR
            # value (strongly anti-aligned systems, outside the NR calibration
            # domain). The merger model then starts from the uncorrected
            # amplitude. a1 <= 0 only reduces the amplitude and is bounded in
            # EOBCalculateNQCCoefficients_freeattach_BNS.
            a1 = self.nqc_coeffs[(2, 2)]["a1"]  # the only nonzero NQC coefficient

            # Step 6: compute the modes in the inspiral (before the NQC is applied:
            # the check below needs their bare amplitude)
            hlms_low = compute_hlms_new(dynamics_low[:, 1:], self.eob_pars)

            if a1 > 0.0:  # a1 <= 0 cannot amplify
                dynamics_all = np.vstack((dynamics_low, dynamics_fine))
                q1_all = (  # q1 along the whole inspiral
                    dynamics_all[:, 3] / (dynamics_all[:, 1] * dynamics_all[:, -2])
                ) ** 2
                q1_max = np.max(q1_all[dynamics_all[:, 0] <= t_attach])  # up to t_a
                if 1.0 + a1 * q1_max > NQC_MAX_AMPLITUDE_FACTOR:  # largest NQC factor
                    self.nqc_coeffs[(2, 2)]["a1"] = 0.0  # NQC off everywhere
                else:
                    # Below that factor a1 can still turn an earlier excursion of q1
                    # into a hump before the merger: a double peak of the (2,2)
                    # amplitude. Lower a1 until the corrected amplitude A (1 + a1 q1)
                    # nowhere falls below an earlier value by more than NQC_MAX_DIP
                    # of its value at the attachment, up to NQC_DIP_MARGIN before the
                    # attachment (the merger model reshapes the last stretch).
                    amp_all = np.concatenate(
                        (np.abs(hlms_low[(2, 2)]), np.abs(hlms_fine[(2, 2)]))
                    )
                    n_low = len(dynamics_low)
                    amp_a = np.interp(t_attach, t_fine, amp_all[n_low:])
                    q1_a = np.interp(t_attach, t_fine, q1_all[n_low:])
                    early = dynamics_all[:, 0] <= t_attach - NQC_DIP_MARGIN
                    amp_early = amp_all[early]
                    nqc_early = amp_early * q1_all[early]

                    def excess_dip(a: float) -> float:
                        """Largest fall below an earlier value, relative to the
                        amplitude at the attachment, minus the tolerance."""
                        corrected = amp_early + a * nqc_early
                        fall = np.maximum.accumulate(corrected) - corrected
                        dip = np.max(fall, initial=0.0)
                        return dip / (amp_a * (1.0 + a * q1_a)) - NQC_MAX_DIP

                    if excess_dip(a1) > 0.0 and excess_dip(0.0) < 0.0:
                        self.nqc_coeffs[(2, 2)]["a1"] = brentq(excess_dip, 0.0, a1)

            # Apply NQC corrections to high sampling modes
            apply_nqc_corrections(hlms_fine, self.nqc_coeffs, polar_dynamics_fine)

            # Apply the NQC corrections to inspiral modes
            omega_orb_low = dynamics_low[:, -2]
            # Polar dynamics, r,pr,omega_orb
            polar_dynamics_low = [dynamics_low[:, 1], dynamics_low[:, 3], omega_orb_low]

            apply_nqc_corrections(hlms_low, self.nqc_coeffs, polar_dynamics_low)

            # Step 7: Concatenate low and high sampling modes
            hlms_joined = concatenate_modes(hlms_low, hlms_fine)

            if not self.settings.get("stationary_phase_approximation", False):
                self._warn_if_merger_undersampled(
                    self.f_nyquist, "the Nyquist frequency of the time step"
                )

                # Step 8: interpolate the modes onto the desired spacing
                t_new = np.arange(dynamics[0, 0], dynamics[-1, 0], self.delta_T)

                t_original = dynamics[:, 0]
                phi_orb = dynamics[:, 2]
                # one interpolant of the carrier, for the modes and the tapering
                intrp_orb = orbital_phase_interpolant(t_original, phi_orb)
                hlms_interp = interpolate_modes_fast(
                    t_original,
                    t_new,
                    hlms_joined,
                    phi_orb,
                    intrp_orb=intrp_orb,
                )
                del hlms_joined

                # Step 9: construct the full IMR waveform
                self.tau_phase_factor = self.settings.get("tau_phase", 3.5)

                t_full, hlms_full = compute_tidal_tapering_v5T(
                    t_new,
                    hlms_interp,
                    t_fine,
                    hlms_fine,
                    t_attach,
                    self.fits_dict,
                    self.tau_phase_factor,
                    phi_orb_interp=intrp_orb.eval_e_vector,
                )

                self.t = t_full
                self.waveform_modes = {}

                # Step 10: fill the final dictionary of modes
                for key in self.return_modes:
                    self.waveform_modes[f"{key[0]},{key[1]}"] = hlms_full[key]
                self.success = True

            else:
                # Step 8: Perform the SPA as far as we can
                frequencies = self.settings["frequency_array"]
                frequencies_size = np.size(frequencies)

                self.result_SPA, self.start_idx_fft, support = get_SPA_spline_fast(
                    t_old=dynamics[:, 0],
                    f_new=frequencies,
                    modes_dict=hlms_joined,
                    phi_orb=dynamics[:, 2],
                    adiabacity_epsilon=0.01,
                    t_min=t_attach - 500,
                    t_attachment=t_attach,
                    conditioning_tapers=self.settings.get("conditioning_tapers"),
                )

                # It can happen for low-mass systems, that the region where
                # an FFT becomes necessary is outside the detector band.
                # In that case we just end the waveform generation here
                minimum_frequency = np.min(
                    ([np.size(self.result_SPA[ellm]) for ellm in self.result_SPA])
                )
                if minimum_frequency == frequencies_size:
                    self.waveform_modes = {}
                    for ell, m in self.return_modes:
                        self.waveform_modes[f"{ell},{m}"] = self.result_SPA[(ell, m)]
                    self.t = 0.0
                    self.success = True

                else:
                    # The Fourier transforms of the modes are complex: only content
                    # above their sampling rate (2 f_nyquist) is aliased into the band
                    self._warn_if_merger_undersampled(
                        2 * self.f_nyquist, "the sampling rate of its Fourier transform"
                    )

                    # Taper the start of the FFT of each mode over 500 M, or over
                    # its SPA support at the stop if longer (slowly chirping modes:
                    # a short taper leaks into the frequencies the FFT is used for)
                    taper_length = {
                        key: max(
                            500.0, min(support[key], dynamics[-1, 0] - dynamics[0, 0])
                        )
                        for key in self.start_idx_fft
                    }
                    t_FFT_start = min(
                        dynamics[self.start_idx_fft[key], 0] - taper_length[key]
                        for key in self.start_idx_fft
                    )
                    # Step 9: interpolate the late-inspiral-modes onto the desired spacing
                    FFT_start_idx = np.searchsorted(  # noqa: N806
                        dynamics[:, 0], t_FFT_start
                    )
                    if dynamics[FFT_start_idx, 0] > t_FFT_start:
                        FFT_start_idx -= 1
                    # For short signals, or a mode that still chirps slowly at its
                    # SPA stop (wide SPA support), there is less than taper_length
                    # in front of the earliest FFT start: start the FFT with the
                    # dynamics instead of wrapping around to index -1
                    FFT_start_idx = max(FFT_start_idx, 0)  # noqa: N806

                    # Compute the fine grid: the samples of the time-domain model
                    # (dynamics[0, 0] + k delta_T) from FFT_start_idx on, so that the
                    # FFT of a mode does not depend on which other modes are computed
                    t_new = np.arange(dynamics[0, 0], dynamics[-1, 0], self.delta_T)
                    t_new = t_new[t_new >= dynamics[FFT_start_idx, 0]]

                    hlms_old = {
                        key: hlms_joined[key][FFT_start_idx:] for key in hlms_joined
                    }

                    t_original = dynamics[FFT_start_idx:, 0]
                    phi_orb = dynamics[FFT_start_idx:, 2]
                    # one interpolant of the carrier, for the modes and the tapering
                    intrp_orb = orbital_phase_interpolant(t_original, phi_orb)
                    hlms_interp = interpolate_modes_fast(
                        t_original,
                        t_new,
                        hlms_old,
                        phi_orb,
                        intrp_orb=intrp_orb,
                    )

                    # Step 10: construct the IMR waveform for the late inspiral
                    self.tau_phase_factor = self.settings.get("tau_phase", 3.5)

                    t_full, hlms_full = compute_tidal_tapering_v5T(
                        t_new,
                        hlms_interp,
                        t_fine,
                        hlms_fine,
                        t_attach,
                        self.fits_dict,
                        self.tau_phase_factor,
                        phi_orb_interp=intrp_orb.eval_e_vector,
                    )

                    # Last, we need to compute all the FFT'd modes and stitch
                    # everything together
                    self.waveform_modes = compute_fd_polarizations_via_spa_plus_fft(
                        t_full,
                        hlms_full,
                        t_new,
                        self.delta_T,
                        taper_length,
                        t_attach,
                        frequencies,
                        self.result_SPA,
                        self.start_idx_fft,
                        dynamics,
                        conditioning_tapers=self.settings.get("conditioning_tapers"),
                    )

                    self.t = 0.0
                    self.success = True

        except Exception as e:
            logger.error(
                f"Waveform generation failed for q={self.q},chi_1={self.chi_1},"
                f"chi_2={self.chi_2},omega0={self.omega0},"
                f"lambda1={self.lambda2Tidal1 / pow(self.m_1, 5):.15g},"
                f"lambda2={self.lambda2Tidal2 / pow(self.m_2, 5):.15g}"
            )
            raise e
