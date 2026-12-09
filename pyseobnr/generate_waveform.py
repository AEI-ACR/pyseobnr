from __future__ import annotations

import copy
import numbers
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Final, Literal, Union, cast, get_args

import lal
import lalsimulation as lalsim
import numpy as np

from .eob.hamiltonian.Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C import (
    Ham_align_a6_apm_AP15_DP23_gaugeL_Tay_C as Ham_aligned_opt,
)
from .eob.hamiltonian.Ham_align_v5T import Ham_align_DT_C as HamTidalAlignedSpin
from .eob.hamiltonian.Ham_AvgS2precess_simple_cython_PA_AD import (
    Ham_AvgS2precess_simple_cython_PA_AD as Ham_prec_pa_cy,
)
from .eob.utils.utils_eccentric import rel_anomaly_from_mean_anomaly
from .eob.waveform.waveform import SEOBNRv5RRForce
from .eob.waveform.waveform_ecc import SEOBNRv5RRForceEcc
from .models import SEOBNRv5EHM, SEOBNRv5HM, SEOBNRv5THM
from .models.model import Model

#: Supported approximants
SupportedApproximants = Literal[
    "SEOBNRv5HM",
    "SEOBNRv5PHM",
    "SEOBNRv5EHM",
    "SEOBNRv5THM",
]

#: Indicates the context used for initializing the default parameters
#:
#: The default parameters are the ones not specified by the user.
SupportedParameterContext = Literal["LVK"]


def generate_prec_hpc_opt(
    q: float,
    chi1: np.ndarray,
    chi2: np.ndarray,
    omega_start: float,
    omega_ref: float | None = None,
    settings: Dict[Any, Any] | None = None,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, Model]:
    """
    Generate the GW wave polarizations for precessing model in an optimised way.
    In particular, do not compute the inertial frame modes, instead write the
    polarizations directly summing over the co-precessing frame modes.

    Args:
        q (float): Mass ratio >=1
        chi1 (np.ndarray): Dimensionless spin of the primary
        chi2 (np.ndarray): Dimensionless spin of the secondary
        omega_start (float): Starting orbital frequency, in geometric units
        omega_ref (float, optional): Reference orbital frequency, in geometric
            units. Defaults to None, in which case equals omega_start
        settings (Dict[Any,Any], optional): Any additional settings to pass to
            model. Defaults to None
        debug (bool, optional): Run in debug mode and return the model object.
            Defaults to False

    Returns:
        Tuple: Either (time, polarization) or (time, polarizations, model)
            if debug=True
    """

    if settings is None:
        settings = {"polarizations_from_coprec": True}
    else:
        settings.update(polarizations_from_coprec=True)

    if q < 1.0:
        raise ValueError("mass-ratio has to be positive and with convention q>=1")
    if omega_start < 0:
        raise ValueError("omega_start has to be positive")

    if np.linalg.norm(chi1) > 1 or np.linalg.norm(chi2) > 1:
        raise ValueError("chi1 and chi2 have to respect Kerr limit (|chi|<=1)")

    RR_f = SEOBNRv5RRForce()
    model = SEOBNRv5HM.SEOBNRv5PHM_opt(
        q,
        *chi1,
        *chi2,
        omega_start,
        Ham_prec_pa_cy,
        RR_f,
        omega_ref=omega_ref,
        settings=settings,
    )

    model()
    if debug:
        return model.t, model.hpc, model
    else:
        return model.t, model.hpc


def _check_spins(
    chi1: Union[
        float,
        np.ndarray,
        list,
        tuple[
            float,
            float,
            float,
        ],
    ],
    chi2: Union[
        float,
        np.ndarray,
        list,
        tuple[
            float,
            float,
            float,
        ],
    ],
    approximant: SupportedApproximants,
) -> tuple[float, float, float, float, float, float]:
    """
    Perform some checks on the dimensionless spin components of the black holes.

    Args:
        chi1 (Union[float,np.ndarray]): Dimensionless spin of primary.
            If ``float``, interpreted as z component
        chi2 (Union[float,np.ndarray]): Dimensionless spin of secondary.
            If ``float``, interpreted as z component

    Returns:
        Tuple: Values of the dimensionless spin components of the primary and
            secondary black holes
    """

    chi1_ = np.asarray(chi1, dtype=np.float64)
    chi2_ = np.asarray(chi2, dtype=np.float64)

    if len(chi1_.shape) == 0:
        if isinstance(chi1, bool) or not isinstance(
            chi1, numbers.Real
        ):  # chi1 is correct here
            raise ValueError("Boolean spin values unsupported")
        chi1_ = np.array([0, 0, chi1_], dtype=np.float64)
    elif chi1_.shape[0] > 3:
        raise ValueError("Incorrect number of spin elements.")
    elif any(
        isinstance(_, bool) or not isinstance(_, numbers.Real) for _ in chi1
    ):  # chi1 is correct here
        raise ValueError("Boolean spin values unsupported")

    if len(chi2_.shape) == 0:
        if isinstance(chi2, bool) or not isinstance(
            chi2, numbers.Real
        ):  # chi2 is correct here
            raise ValueError("Boolean spin values unsupported")
        chi2_ = np.array([0, 0, chi2_], dtype=np.float64)
    elif chi2_.shape[0] > 3:
        raise ValueError("Incorrect number of spin elements.")
    elif any(
        isinstance(_, bool) or not isinstance(_, numbers.Real) for _ in chi2
    ):  # chi2 is correct here
        raise ValueError("Boolean spin values unsupported")

    if approximant in ["SEOBNRv5HM", "SEOBNRv5EHM", "SEOBNRv5THM"] and (
        (np.abs(chi1_[:2]).max() > 1e-10) or (np.abs(chi2_[:2]).max() > 1e-10)
    ):
        raise ValueError(
            "In-plane spin components must be zero for calling the "
            "non-precessing approximant."
        )

    if np.linalg.norm(chi1_) > 1 or np.linalg.norm(chi2_) > 1:
        raise ValueError("Dimensionless spin magnitudes cannot be greater than 1!")

    return cast(tuple[float, float, float], tuple(float(_) for _ in chi1_)) + cast(
        tuple[float, float, float], tuple(float(_) for _ in chi2_)
    )


# Tidal parameters (beyond the quadrupolar deformabilities ``lambda2Tidal*``)
# that are fixed by quasi-universal relations by default but may be overridden
# through the ``settings`` dictionary for the ``SEOBNRv5THM`` model.
_EXTRA_TIDAL_SETTINGS: tuple[str, ...] = (
    "omega02Tidal1",
    "omega02Tidal2",
    "spinshiftomega02Tidal1",
    "spinshiftomega02Tidal2",
    "lambda3Tidal1",
    "lambda3Tidal2",
    "omega03Tidal1",
    "omega03Tidal2",
    "spinshiftomega03Tidal1",
    "spinshiftomega03Tidal2",
    "CES21",
    "CES22",
    "CBS31",
    "CBS32",
    "CES41",
    "CES42",
)


def generate_modes_opt(
    q: float,
    chi1: Union[float, np.ndarray],
    chi2: Union[float, np.ndarray],
    omega_start: float,
    omega_ref: float | None = None,
    eccentricity: float | None = None,
    rel_anomaly: float | None = None,
    lambda2Tidal1: float = 0.0,
    lambda2Tidal2: float = 0.0,
    approximant: SupportedApproximants = "SEOBNRv5HM",
    settings: Dict[Any, Any] = None,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, Model]:
    """Compute the GW waveform modes for the given configuration and approximant.

    Args:
        q (float): Mass ratio >=1
        chi1 (Union[float,np.ndarray]): Dimensionless spin of primary.
            If ``float``, interpreted as z component
        chi2 (Union[float,np.ndarray]): Dimensionless spin of secondary.
            If ``float``, interpreted as z component
        omega_start (float): Starting orbital frequency, in geometric units
        omega_ref (float, optional): Reference orbital frequency, in
            geometric units. Defaults to None, in which case equals omega_start.
        eccentricity (float, optional): Eccentricity of the orbit,
            corresponding to the Keplerian (relativistic) parametrization.
            Defaults to 0 (no eccentricity)
        rel_anomaly (float, optional): Relativistic anomaly. Radial phase
            which parametrizes the orbit within the Keplerian (relativistic)
            parametrization. Defaults to 0 (periastron)
        lambda2Tidal1 (float, optional):
            Dimensionless quadrupolar adiabatic tidal deformability of the primary,
            :math:`\\Lambda_2 = \\frac{2}{3} k_2 C^{-5}`, used by ``SEOBNRv5THM``.
            Defaults to 0 (black hole)
        lambda2Tidal2 (float, optional):
            Dimensionless quadrupolar adiabatic tidal deformability of the secondary,
            used by ``SEOBNRv5THM``. Defaults to 0 (black hole)
        approximant (SupportedApproximants, optional): The approximant to use.
            Defaults to "SEOBNRv5HM"
        settings (Dict[Any,Any], optional): Additional settings to pass to the
            model. Defaults to ``None``.

            For the tidal approximant ``SEOBNRv5THM`` this dictionary is also
            where all tidal parameters *other than the quadrupolar deformabilities* live.
            By default (if set to ``None``) they are determined from ``lambda2Tidal1`` /
            ``lambda2Tidal2`` via quasi-universal relations, but each may be
            overridden by adding it to ``settings``. All are dimensionless and in units
            of the mass of the respective body. For a body with vanishing
            ``lambda2Tidal`` (black hole) those not given take their black-hole values.
            Negative tidal deformabilities need the setting
            ``allow_negative_tides=True``. Values that are given must be finite real
            numbers, the f-mode frequencies at least 0 and the ``C`` coefficients
            positive; a spin shift needs a non-zero f-mode frequency, and the shifted
            frequency ``omega0lTidal + spinshiftomega0lTidal`` must be positive. See
            :py:class:`~pyseobnr.models.SEOBNRv5THM.SEOBNRv5THM_opt` for details.

            * ``omega02Tidal{1,2}`` -- angular frequency of the quadrupolar f-mode of
              the non-rotating star; ``0.`` for adiabatic tides.
            * ``spinshiftomega02Tidal{1,2}`` -- spin-induced shift of the
              quadrupolar f-mode frequency (the resonance is at
              ``omega02Tidal + spinshiftomega02Tidal``); ``0.`` to ignore this effect.
            * ``lambda3Tidal{1,2}`` -- octupolar adiabatic tidal deformability;
              ``0.`` to switch off octupolar adiabatic tides.
            * ``omega03Tidal{1,2}`` -- octupolar f-mode resonance frequency;
              ``0.`` for adiabatic tides.
            * ``spinshiftomega03Tidal{1,2}`` -- spin-induced shift of the
              octupolar f-mode resonance; ``0.`` to ignore this effect.
            * ``CES2{1,2}`` -- spin-induced quadrupole-monopole coefficient
              (kappa_i); ``1.`` for the black-hole value.
            * ``CBS3{1,2}`` -- spin-induced octupole coefficient; ``1.`` for
              the black-hole value.
            * ``CES4{1,2}`` -- spin-induced hexadecapole coefficient; ``1.``
              for the black-hole value.

            ``SEOBNRv5THM`` returns the (2,2), (2,1), (3,3) and (4,4) modes unless
            ``return_modes`` is set.
        debug (bool, optional): Run in debug mode. Defaults to False

    Raises:
        ValueError: If input parameters are not physical
        NotImplementedError: If the approximant requested does not exist

    Returns:
        Tuple: Either (time, dictionary of modes) or (time, dictionary of modes, model)
        if ``debug=True``
    """

    if q < 1.0:
        raise ValueError("mass-ratio has to be positive and with convention q>=1")
    if omega_start < 0:
        raise ValueError("omega_start has to be positive")

    if approximant != "SEOBNRv5EHM" and (
        (eccentricity is not None and eccentricity != 0)
        or (rel_anomaly is not None and rel_anomaly != 0)
    ):
        raise ValueError(
            "The selected approximant does not support input values for the "
            "eccentricity and relativistic anomaly."
        )

    chi1_x, chi1_y, chi1_z, chi2_x, chi2_y, chi2_z = _check_spins(
        chi1, chi2, approximant=approximant
    )

    # checks the anti-symmetric parameters
    if settings and settings.get("enable_antisymmetric_modes", False):
        if approximant != "SEOBNRv5PHM":
            raise ValueError(
                f"Antisymmetric modes not available for approximant {approximant}."
            )

    if approximant == "SEOBNRv5HM":
        RR_f = SEOBNRv5RRForce()
        model = SEOBNRv5HM.SEOBNRv5HM_opt(
            q,
            chi_1=chi1_z,
            chi_2=chi2_z,
            omega0=omega_start,
            H=Ham_aligned_opt,
            RR=RR_f,
            settings=settings,
        )
        model()

    elif approximant == "SEOBNRv5PHM":
        RR_f = SEOBNRv5RRForce()
        model = SEOBNRv5HM.SEOBNRv5PHM_opt(
            q,
            chi1_x=chi1_x,
            chi1_y=chi1_y,
            chi1_z=chi1_z,
            chi2_x=chi2_x,
            chi2_y=chi2_y,
            chi2_z=chi2_z,
            omega_start=omega_start,
            H=Ham_prec_pa_cy,
            RR=RR_f,
            omega_ref=omega_ref,
            settings=settings,
        )
        model()

    elif approximant == "SEOBNRv5THM":
        # Non-spinning Hamiltonian
        # For testing now, we just call SEOBNRv5HM as well to get the NQCs
        # _, _, BBH_model = generate_modes_opt(q,chi1,chi2,
        #                                     0.0155, approximant='SEOBNRv5HM',
        #                                     settings={'return_modes':[(2,2)]},
        #                                     debug=True,)

        RR_f = SEOBNRv5RRForce()
        # Extra tidal parameters default to None (-> quasi-universal relations)
        # and are overridden by anything the user set in ``settings`` (cf. the
        # ``default_params | parameters`` merge used elsewhere). The remaining,
        # non-tidal settings are forwarded to the model unchanged.
        settings_in = settings or {}
        extra_tidal = dict.fromkeys(_EXTRA_TIDAL_SETTINGS)  # all None
        model_settings = {}

        for name, value in settings_in.items():
            if name in _EXTRA_TIDAL_SETTINGS:
                extra_tidal[name] = value
            else:
                model_settings[name] = value

        model_settings = model_settings or None  # pass None, not {}, when empty
        model = SEOBNRv5THM.SEOBNRv5THM_opt(
            q,
            chi1_z,
            chi2_z,
            omega_start,
            HamTidalAlignedSpin,
            RR_f,
            settings=model_settings,
            lambda2Tidal1=lambda2Tidal1,
            lambda2Tidal2=lambda2Tidal2,
            BBH_model=None,
            **extra_tidal,
        )
        model()

    elif approximant == "SEOBNRv5EHM":
        if eccentricity is None:
            eccentricity = 0.0
        if rel_anomaly is None:
            rel_anomaly = 0.0
        if not 0.0 <= eccentricity < 1.0:
            raise ValueError(
                "The value of eccentricity must be inside the interval [0, 1)."
            )
        RR_force = SEOBNRv5RRForceEcc("Ecc")
        model = SEOBNRv5EHM.SEOBNRv5EHM_opt(
            q=q,
            chi_1=chi1_z,
            chi_2=chi2_z,
            omega_start=omega_start,
            eccentricity=eccentricity,
            rel_anomaly=rel_anomaly,
            H=Ham_aligned_opt,
            RR=RR_force,
            settings=settings,
        )
        model()

    else:
        raise NotImplementedError(f"Approximant '{approximant}' is not available")

    if debug:
        return model.t, model.waveform_modes, model
    else:
        return model.t, model.waveform_modes


@dataclass(frozen=True)
class _Conditioning2:
    """Container for the conditioning quantities"""

    f22_start: float
    f_min: float
    extra_time_fraction: float
    tchirp: float
    textra: float


#: Default values of the parameters in the ``LVK`` context
_default_params_LVK: Final = {
    "spin1x": 0.0,
    "spin1y": 0.0,
    "spin1z": 0.0,
    "spin2x": 0.0,
    "spin2y": 0.0,
    "spin2z": 0.0,
    "eccentricity": 0.0,
    "anomaly_approximant": "Newtonian",
    "lambda2Tidal1": 0.0,
    "lambda2Tidal2": 0.0,
    "omega02Tidal1": None,
    "omega02Tidal2": None,
    "spinshiftomega02Tidal1": None,
    "spinshiftomega02Tidal2": None,
    "lambda3Tidal1": None,
    "lambda3Tidal2": None,
    "omega03Tidal1": None,
    "omega03Tidal2": None,
    "spinshiftomega03Tidal1": None,
    "spinshiftomega03Tidal2": None,
    "CES21": None,
    "CES22": None,
    "CBS31": None,
    "CBS32": None,
    "CES41": None,
    "CES42": None,
    "allow_negative_tides": False,
    "distance": 100.0,
    "inclination": 0.0,
    "phi_ref": 0.0,
    "f22_start": 20.0,
    "deltaT": 1.0 / 2048.0,
    "deltaF": 0.0,
    "ModeArray": None,
    "mode_array": None,
    "approximant": "SEOBNRv5HM",
    "conditioning": 2,
    "polarizations_from_coprec": True,
    "initial_conditions": "adiabatic",
    "initial_conditions_postadiabatic_type": "analytic",
    "postadiabatic": True,
    "postadiabatic_type": "analytic",
    "r_size_input": 12,
    "dA_dict": {
        "2,2": 0.0,
        "2,1": 0.0,
        "3,3": 0.0,
        "3,2": 0.0,
        "4,4": 0.0,
        "4,3": 0.0,
        "5,5": 0.0,
    },
    "dw_dict": {
        "2,2": 0.0,
        "2,1": 0.0,
        "3,3": 0.0,
        "3,2": 0.0,
        "4,4": 0.0,
        "4,3": 0.0,
        "5,5": 0.0,
    },
    "dTpeak": 0.0,
    "da6": 0.0,
    "ddSO": 0.0,
    "domega_dict": {
        "2,2": 0.0,
        "2,1": 0.0,
        "3,3": 0.0,
        "3,2": 0.0,
        "4,4": 0.0,
        "4,3": 0.0,
        "5,5": 0.0,
    },
    "dtau_dict": {
        "2,2": 0.0,
        "2,1": 0.0,
        "3,3": 0.0,
        "3,2": 0.0,
        "4,4": 0.0,
        "4,3": 0.0,
        "5,5": 0.0,
    },
    "tol_PA": 1e-11,
    "rtol_ode": 1e-11,
    "atol_ode": 1e-12,
    "deltaT_sampling": False,
    "omega_prec_deviation": True,
    # enabled by logic when the approximant is the correct one
    "enable_antisymmetric_modes": False,
    # filled by logic depending on the user provided information
    # "antisymmetric_modes": [(2, 2), (3, 3), (4, 4)],
    # "antisymmetric_modes_hm": True,
    "ivs_mrd": None,
    "antisymmetric_fits_version": 240417,
    "gwsignal_environment": False,
    "convention_coprecessing_phase22_set_to_0_at_reference_frequency": False,
    "convention_t0_set_to_0_at_coprecessing_amplitude22_peak": False,
    "stationary_phase_approximation": False,
}

# Parameters that are supported but do not appear in ``_default_params_LVK``:
# required inputs, frequency bounds that are derived/defaulted further
# below, optional mode-selection settings, the eccentric-only parameters
# defaulted in ``_validate_eccentricity_parameters`` and the inputs of the
# SEOBNRv5THM stationary phase approximation path.
# Check for future parameters
_supported_extra_params: Final = {
    "mass1",
    "mass2",
    "condition",
    "f_ref",
    "f_max",
    "f_min",
    "lmax",
    "lmax_nyquist",
    "return_coprec",
    "coprecessing_modes_only",
    "rel_anomaly",
    "mean_anomaly",
    "radial_anomaly_type",
    "EccIC",
    "t_backwards",
    "secular_bwd_int",
    "warning_bwd_int",
    "warning_secular_bwd_int",
    "antisymmetric_modes",
    "antisymmetric_modes_hm",
    "frequency_array",
    "conditioning_tapers",
}

# Parameters that can be set but are ignored: those would not yield a warning
_ignored_parameters: Final = {"longAscNodes"}


class GenerateWaveform:
    """
    Class for generating modes, time-domain polarizations and frequency-domain
    polarizations following LAL conventions.
    """

    def __init__(self, parameters):
        """
        Initialize the class with the given ``parameters``.

        ``parameters`` is a dictionary whose keys are defined as follows:

        Parameters
        ----------
        float mass1:
            Mass of companion 1, in solar masses - Required
        float mass2:
            Mass of companion 2, in solar masses - Required
        float spin1x:
            x-component of dimensionless spin of companion 1 - Default: 0
        float spin1y:
            y-component of dimensionless spin of companion 1 - Default: 0
        float spin1z:
            z-component of dimensionless spin of companion 1 - Default: 0
        float spin2x:
            x-component of dimensionless spin of companion 2 - Default: 0
        float spin2y:
            y-component of dimensionless spin of companion 2 - Default: 0
        float spin2z:
            z-component of dimensionless spin of companion 2 - Default: 0
        float eccentricity:
            Keplerian eccentricity of the orbit - Default: 0
        float rel_anomaly:
            Relativistic anomaly - Default: 0
        float mean_anomaly:
            Mean anomaly; it is transformed internally into the
            relativistic anomaly employed by the model - Default: None
        str radial_anomaly_type:
            Type of the input radial anomaly, either ``"rel_anomaly"``
            or ``"mean_anomaly"`` - Default: ``"rel_anomaly"``
        str anomaly_approximant:
            Approximant employed in the transformation from mean anomaly
            to relativistic anomaly - Default: ``"Newtonian"``
        float distance:
            Distance to the source, in Mpc - Default: 100 Mpc
        float inclination:
            Inclination of the source, in radians - Default: 0
        float phi_ref:
            Orbital phase at the reference frequency, in radians - Default: 0
        float f22_start:
            Starting waveform generation frequency, in Hz - Default: 20 Hz
        float f_ref:
            The reference frequency, in Hz - Default: ``f22_start``
        float deltaT:
            Time spacing, in seconds - Default: 1/2048 seconds
        float f_max:
            Maximum frequency, in Hz - Default: the Nyquist frequency ``0.5 / deltaT``
            (1024 Hz for the default ``deltaT``)
        float deltaF:
            Frequency spacing, in Hz - Default: 0 (estimated from the parameters)
        np.ndarray frequency_array:
            Frequencies, in Hz, at which
            :py:meth:`generate_fd_polarizations_stationary_phase_approximation`
            evaluates the waveform, strictly increasing - Default: equidistant grid on
            ``[0, f_max]``
        list ModeArray:
        list mode_array:
            Mode content (only positive must be specified, e.g ``[(2,2),(2,1)]``).
            Defaults to ``None`` (default modes of the approximant, see notes below).

        dict domega_dict:
            The non-GR fractional deviation to the frequencies for each mode.
        dict dA_dict:
            The non-GR fractional deviation to the merger amplitudes for each mode.
        dict dw_dict:
            The non-GR fractional deviation to the merger frequencies.
        dict dtau_dict:
            The non-GR fractional deviation to the damping times for each mode.
            Values should be :math:`> -1`.
        float dTpeak:
            The non-GR additive deviation to the amplitude's peak time.
        float da6:
            The non-GR additive deviation to the ``a6`` calibration parameter.
        float ddSO:
            The non-GR additive deviation to the dSO calibration parameter.
        bool deltaT_sampling:
            If set to ``True``, throws an error if the the attachment time
            induced by negative values of the deviation ``dTpeak`` is beyond the last
            point calculated from the dynamics. In those cases, the attachment time is
            set to be the last point of the dynamics.
            Setting the parameter to ``True`` prevents having incorrect posteriors when
            sampling over ``dTpeak``, as those parameters would be rejected.
            Needs to be set to ``True`` if ``dTpeak`` is non-zero. Defaults to ``False``.
        bool omega_prec_deviation:
            If ``True`` (default), the fractional deviations to the J-frame QNM frequencies
            are included into the precession rate computation (Eq. 13 in
            `arXiv:2301.06558 <https://arxiv.org/abs/2301.06558>`_ ).

        str initial_conditions:
            Possible values are ``adiabatic`` (default) and ``postadiabatic``. Used
            only for ``approximant="SEOBNRv5PHM"`` and ``postadiabatic`` is ``False``.
        str initial_conditions_postadiabatic_type:
            Possible values are ``analytic`` (default) and ``numeric``. Used together
            with ``initial_conditions``.
        bool postadiabatic:
            Defaults to ``True``.
        str postadiabatic_type:
            Either ``analytic`` (default) or ``numeric``. Used only when ``postadiabatic``
            is ``True``. ``SEOBNRv5THM`` supports only ``analytic``.
        float tol_PA:
            Tolerance for the root finding routine in case ``postadiabatic_type="numeric"``
            is used. Defaults to 1e-11.

        int lmax:
            If specified, will add all the modes compatible with the approximant up
            to :math:`\\ell =` ``lmax``. If provided together with ``mode_array``, the
            two parameters should be set consistently. See the notes for details.
        bool enable_antisymmetric_modes:
            when ``False`` will disable the handling of the anti-symmetric modes. Available
            only for the precessing approximant ``SEOBNRv5PHM``. Defaults to ``True``.
        list[tuple[int, int]] antisymmetric_modes:
            Select the modes for which the anti-symmetric processing is active.
        bool antisymmetric_modes_hm:
            if set to ``True``, will enable the higher modes ``(3,3)`` and ``(4,4)`` for the
            anti-symmetric modes corrections. Overrides ``antisymmetric_modes``.

        str approximant:
            * ``SEOBNRv5HM`` (default): aligned-spin binary black holes [SEOBNRv5HM]_
            * ``SEOBNRv5PHM``: precessing binary black holes
            * ``SEOBNRv5EHM``: eccentric, aligned-spin binary black holes [Gamboa2024b]_
            * ``SEOBNRv5THM``: aligned-spin binary neutron stars, with the tidal
              parameters below [Haberland2025]_

        float rtol_ode:
            Relative tolerance of the ODE integrators. Defaults to 1e-11.
        float atol_ode:
            Absolute tolerance of the ODE integrators. Defaults to 1e-12.

        bool gwsignal_environment:
            if set and evaluates to ``True``, indicates that the code is being run
            through ``GWSignal`` or environment requiring compliance with
            LVK reviews. Defaults to ``False``.

        bool convention_coprecessing_phase22_set_to_0_at_reference_frequency:
            if set and evaluates to ``True``, indicates that we are using the convention
            where the phase of the 2,2 mode at reference frequency is set to 0.

        bool convention_t0_set_to_0_at_coprecessing_amplitude22_peak:
            if set and evaluates to ``True``, indicates that we are using the convention
            where the 0 of the time array is set to when the amplitude of the 2,2 mode
            is at its peak.

        lambda2Tidal1=0. :
            Dimensionless quadrupolar adiabatic tidal deformability of the primary,
            :math:`\\Lambda_2 = \\frac{2}{3} k_2 C^{-5}` (0 for a black hole, in which
            case the other tidal parameters of the primary that are not given take
            their black-hole values; negative values need ``allow_negative_tides``)
        lambda2Tidal2=0. :
            Dimensionless quadrupolar adiabatic tidal deformability of the secondary
            (0 for a black hole, in which case the other tidal parameters of the
            secondary that are not given take their black-hole values; negative values
            need ``allow_negative_tides``)
        omega02Tidal1=None :
            Angular frequency of the quadrupolar f-mode of the non-rotating primary in
            units of 1/m1, None for determination via quasi-universal relation, 0. for
            adiabatic tides. The resonance is at ``omega02Tidal1 + spinshiftomega02Tidal1``.
        omega02Tidal2=None :
            Angular frequency of the quadrupolar f-mode of the non-rotating secondary in
            units of 1/m2, None for determination via quasi-universal relation, 0. for
            adiabatic tides
        spinshiftomega02Tidal1=None :
            Spin-induced shift of the quadrupolar f-mode resonance of primary in units of m1,
            None for determination via quasi-universal relation, 0. for ignorance of this effect
        spinshiftomega02Tidal2=None :
            Spin-induced shift of the quadrupolar f-mode resonance of secondary in units of m2,
            None for determination via quasi-universal relation, 0. for ignorance of this effect
        lambda3Tidal1=None :
            Octupolar adiabatic tidal deformability of primary in units of m1, None for
            determination from lambda2Tidal1 via quasi-universal relation, 0. to switch off
            octupolar adiabatic tides
        lambda3Tidal2=None :
            Octupolar adiabatic tidal deformability of secondary in units of m2, None for
            determination from lambda2Tidal2 via quasi-universal relation, 0. to switch off
            octupolar adiabatic tides
        omega03Tidal1=None :
            Angular frequency of the octupolar f-mode of the non-rotating primary in
            units of 1/m1, None for determination via quasi-universal relation, 0. for
            adiabatic tides
        omega03Tidal2=None :
            Angular frequency of the octupolar f-mode of the non-rotating secondary in
            units of 1/m2, None for determination via quasi-universal relation, 0. for
            adiabatic tides
        spinshiftomega03Tidal1=None :
            Spin-induced shift of the octupolar f-mode resonance of primary in units of m1,
            None for determination via quasi-universal relation, 0. for ignorance of this effect
        spinshiftomega03Tidal2=None :
            Spin-induced shift of the octupolar f-mode resonance of secondary in units of m2,
            None for determination via quasi-universal relation, 0. for ignorance of this effect
        CES21=None :
            Spin-induced quadrupole-monopole coefficient (C_ES2, kappa_1) of the primary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        CES22=None :
            Spin-induced quadrupole-monopole coefficient (C_ES2, kappa_2) of the secondary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        CBS31=None :
            Spin-induced octupole coefficient (C_BS3) of the primary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        CBS32=None :
            Spin-induced octupole coefficient (C_BS3) of the secondary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        CES41=None :
            Spin-induced hexadecapole coefficient (C_ES4) of the primary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        CES42=None :
            Spin-induced hexadecapole coefficient (C_ES4) of the secondary,
            None for determination via quasi-universal relation, 1. for the black-hole value
        allow_negative_tides=False :
            Accept negative tidal deformabilities ``lambda2Tidal{1,2}`` and
            ``lambda3Tidal{1,2}``, which otherwise raise a ``ValueError``. A body with
            negative ``lambda2Tidal`` gets no quasi-universal relation: its other tidal
            parameters take their black-hole values unless they are given. The model is
            calibrated to numerical relativity only for non-negative deformabilities.
        str context:
            if set, modifies the default settings to the ones of that specific context.
            Currently the only supported context is ``LVK``, which is also the default.

        Note
        ----
        A parameter that is not recognised is ignored and yields a warning.

        The default modes are ``(2, 2)``, ``(2, 1)``, ``(3, 3)``, ``(3, 2)``,
        ``(4, 4)`` and ``(4, 3)``. In particular ``(5, 5)`` is not included
        and should be explicitly set through ``ModeArray``. For ``SEOBNRv5THM`` the
        default modes are ``(2, 2)``, ``(2, 1)``, ``(3, 3)`` and ``(4, 4)``; the model
        can return all the modes above and ``(5, 5)``, and the ``(2, 2)`` mode must be
        part of the mode array.

        The tidal parameters are used only by ``SEOBNRv5THM``; they are dimensionless and
        normalized by the mass of the respective body. ``lambda1`` and ``lambda2`` (the
        LAL names) are not recognized and yield a warning: use ``lambda2Tidal1`` and ``lambda2Tidal2``.

        All GR deviations default to 0.
        For the dictionaries ``domega_dict``, ``dA_dict``, ``dw_dict``, ``dtau_dict``,
        keys are the modes ``l,m`` as a string, for :math:`\\ell > 0`.
        For a description of the non-GR deviation parameters, see Section II of [Pompili2025]_.

        If ``lmax`` is set, it will activate all the supported modes for the selected
        approximant up until :math:`\\ell =` ``lmax``. If specified together with ``mode_array``,
        then the selected modes from ``lmax`` should be the same as the ones provides in
        ``mode_array``, otherwise a ``ValueError`` exception is raised. For instance,
        ``lmax=3`` and ``mode_array=[(2, 2), (3, 2)]`` will create inconsistencies for the
        selection of the modes ``(2, 1)`` and ``(3, 3)``.

        Setting conventions different from the default ones is not necessarily supported
        by all approximants.
        """

        self.swap_masses: bool = False
        # the dictionary of the caller is left untouched
        parameters = dict(parameters)
        self.context: SupportedParameterContext = parameters.pop("context", "LVK")
        if self.context not in get_args(SupportedParameterContext):
            raise ValueError(
                f"Unrecognised context '{self.context}': must be {get_args(SupportedParameterContext)}."
            )
        parameters = self._validate_parameters(parameters)
        parameters = self._validate_eccentricity_parameters(parameters=parameters)
        self.parameters: dict[str, Any] | None = parameters

    @property
    def model(self):
        if not hasattr(self, "_model"):
            raise ValueError("A model object has not been created!")
        return self._model

    def _validate_parameters(self, parameters):
        if "mass1" not in parameters:
            raise ValueError("mass1 has to be specified!")

        if "mass2" not in parameters:
            raise ValueError("mass2 has to be specified!")

        if (
            not isinstance(parameters["mass1"], numbers.Real)
            or isinstance(parameters["mass1"], bool)
            or not isinstance(parameters["mass2"], numbers.Real)
            or isinstance(parameters["mass2"], bool)
        ):
            raise ValueError("Only 'float' and 'int' values of masses are supported.")

        if parameters["mass1"] > 0 and parameters["mass2"] > 0:
            mass1 = parameters["mass1"]
            mass2 = parameters["mass2"]
        else:
            raise ValueError("Masses have to be positive!")

        Mtot = mass1 + mass2
        if Mtot < 0.001 or Mtot > 1e12:
            raise ValueError("Unreasonable value for total mass, aborting.")

        if mass1 * mass2 / Mtot**2 < 100.0 / (1 + 100) ** 2:
            raise ValueError(
                "Internal function call failed: Input domain error. Model is "
                "only valid for systems with mass-ratio up to 100."
            )

        # the nested dictionaries are not shared between instances
        default_params: Final = copy.deepcopy(_default_params_LVK)

        # add some logics to the default parameters that are specific to the
        # approximant.
        additional_default_params = {}

        if "approximant" in parameters:
            if parameters["approximant"] == "SEOBNRv5EHM":
                additional_default_params["postadiabatic"] = False
                additional_default_params["conditioning"] = 1

            if parameters["approximant"] == "SEOBNRv5PHM":
                additional_default_params["enable_antisymmetric_modes"] = True

        unsupported_params = (parameters | additional_default_params).keys() - (
            default_params.keys() | _supported_extra_params | _ignored_parameters
        )
        if unsupported_params:
            warnings.warn(
                "The following parameters are unsupported and will be ignored: "
                f"{', '.join(sorted(unsupported_params))}."
            )

        # Fills the provided parameters over the default ones
        parameters = default_params | additional_default_params | parameters

        if "f_ref" not in parameters.keys():
            parameters["f_ref"] = parameters["f22_start"]

        if parameters["approximant"] not in get_args(SupportedApproximants):
            raise ValueError("Approximant not implemented!")

        # Disable direct polarizations for aligned-spin model
        if parameters["approximant"] in ["SEOBNRv5HM", "SEOBNRv5EHM", "SEOBNRv5THM"]:
            parameters["polarizations_from_coprec"] = False

        (
            parameters["spin1x"],
            parameters["spin1y"],
            parameters["spin1z"],
            parameters["spin2x"],
            parameters["spin2y"],
            parameters["spin2z"],
        ) = _check_spins(
            chi1=(
                parameters["spin1x"],
                parameters["spin1y"],
                parameters["spin1z"],
            ),
            chi2=(
                parameters["spin2x"],
                parameters["spin2y"],
                parameters["spin2z"],
            ),
            approximant=parameters["approximant"],
        )

        for param in [
            "distance",
            "inclination",
            "phi_ref",
            "f22_start",
            "f_ref",
            "deltaT",
            "f_max",
            "f_min",
            "deltaF",
            "rel_anomaly",
            "mean_anomaly",
            "eccentricity",
        ]:
            if param in parameters and (
                not isinstance(parameters[param], numbers.Real)
                or isinstance(parameters[param], bool)
            ):
                raise ValueError(f"{param} has to be a real number!")

        # Only integer parameters (excluding booleans)
        for param in ["conditioning"]:
            if param in parameters and (
                not isinstance(parameters[param], numbers.Integral)
                or isinstance(parameters[param], bool)
            ):
                raise ValueError(f"{param} has to be an integer number!")

        # Only boolean parameters
        for param in ["postadiabatic", "allow_negative_tides"]:
            if param in parameters and (not isinstance(parameters[param], bool)):
                raise ValueError(f"{param} has to be a boolean!")

        if parameters["initial_conditions"] not in ["adiabatic", "postadiabatic"]:
            raise ValueError("Unrecognised setting for initial conditions.")

        if parameters["initial_conditions_postadiabatic_type"] not in [
            "numeric",
            "analytic",
        ]:
            raise ValueError(
                "Unrecognised setting for initial conditions postadiabatic type."
            )

        if parameters["postadiabatic_type"] not in ["numeric", "analytic"]:
            raise ValueError("Unrecognised setting for dynamics postadiabatic type.")

        if parameters["ModeArray"] is not None and parameters["mode_array"] is not None:
            raise ValueError(
                "Only one setting can be specified between ModeArray and mode_array."
            )

        # Frequencies of generate_fd_polarizations_stationary_phase_approximation (only
        # the ends are compared, to keep the check cheap for large arrays)
        if "frequency_array" in parameters:
            frequency_array = np.asarray(parameters["frequency_array"], dtype=float)
            if (
                frequency_array.ndim != 1
                or frequency_array.size == 0
                or frequency_array[-1] < frequency_array[0]
            ):
                raise ValueError(
                    "frequency_array has to be a non-empty one-dimensional array of "
                    "strictly increasing frequencies!"
                )
            parameters["frequency_array"] = frequency_array

        # Additional default value can be specified after the check
        # (would divide by 0 if deltaT is "False")
        if "f_max" not in parameters.keys():
            parameters["f_max"] = 0.5 / parameters["deltaT"]
            if "frequency_array" in parameters:
                parameters["f_max"] = max(
                    parameters["f_max"], float(parameters["frequency_array"][-1])
                )

        # Check frequencies
        for param in ["f22_start", "f_ref", "f_max", "deltaT", "distance"]:
            if parameters[param] <= 0:
                raise ValueError(f"{param} has to be positive!")

        # deltaF = 0 indicates that it has to be estimated from the
        # intrinsic parameters following lalsimulation
        if parameters["deltaF"] < 0:
            raise ValueError("deltaF has to be positive!")

        if (
            parameters["f_max"] < parameters["f22_start"]
            or parameters["f_max"] < parameters["f_ref"]
        ):
            raise ValueError("'f_max' cannot be smaller than 'f22_start' or 'f_ref'!")

        if mass2 > mass1:
            self.swap_masses = True
            aux_spin1 = [
                parameters["spin1x"],
                parameters["spin1y"],
                parameters["spin1z"],
            ]
            parameters["spin1x"], parameters["spin1y"], parameters["spin1z"] = [
                -parameters["spin2x"],
                -parameters["spin2y"],
                parameters["spin2z"],
            ]
            parameters["spin2x"], parameters["spin2y"], parameters["spin2z"] = [
                -aux_spin1[0],
                -aux_spin1[1],
                aux_spin1[2],
            ]
            aux_mass1 = parameters["mass1"]
            parameters["mass1"] = parameters["mass2"]
            parameters["mass2"] = aux_mass1

            # Swap the tidal parameters
            aux_lambda = parameters["lambda2Tidal1"]
            parameters["lambda2Tidal1"] = parameters["lambda2Tidal2"]
            parameters["lambda2Tidal2"] = aux_lambda

            aux_lambda = parameters["omega02Tidal1"]
            parameters["omega02Tidal1"] = parameters["omega02Tidal2"]
            parameters["omega02Tidal2"] = aux_lambda

            aux_lambda = parameters["spinshiftomega02Tidal1"]
            parameters["spinshiftomega02Tidal1"] = parameters["spinshiftomega02Tidal2"]
            parameters["spinshiftomega02Tidal2"] = aux_lambda

            aux_lambda = parameters["lambda3Tidal1"]
            parameters["lambda3Tidal1"] = parameters["lambda3Tidal2"]
            parameters["lambda3Tidal2"] = aux_lambda

            aux_lambda = parameters["omega03Tidal1"]
            parameters["omega03Tidal1"] = parameters["omega03Tidal2"]
            parameters["omega03Tidal2"] = aux_lambda

            aux_lambda = parameters["spinshiftomega03Tidal1"]
            parameters["spinshiftomega03Tidal1"] = parameters["spinshiftomega03Tidal2"]
            parameters["spinshiftomega03Tidal2"] = aux_lambda

            aux_lambda = parameters["CES21"]
            parameters["CES21"] = parameters["CES22"]
            parameters["CES22"] = aux_lambda

            aux_lambda = parameters["CBS31"]
            parameters["CBS31"] = parameters["CBS32"]
            parameters["CBS32"] = aux_lambda

            aux_lambda = parameters["CES41"]
            parameters["CES41"] = parameters["CES42"]
            parameters["CES42"] = aux_lambda
            # end swap the tidal parameters
        else:
            self.swap_masses = False

        if parameters["initial_conditions"] not in ["adiabatic", "postadiabatic"]:
            raise ValueError("Unrecognised setting for initial conditions.")

        if parameters["initial_conditions_postadiabatic_type"] not in [
            "numeric",
            "analytic",
        ]:
            raise ValueError(
                "Unrecognised setting for initial conditions postadiabatic type."
            )

        if parameters["postadiabatic_type"] not in ["numeric", "analytic"]:
            raise ValueError("Unrecognised setting for dynamics postadiabatic type.")

        if parameters["ModeArray"] is not None and parameters["mode_array"] is not None:
            raise ValueError(
                "Only one setting can be specified between ModeArray and mode_array."
            )

        if parameters.get("enable_antisymmetric_modes", False):
            if parameters["approximant"] != "SEOBNRv5PHM":
                raise ValueError(
                    "Antisymmetric modes not available for approximant "
                    f"{parameters['approximant']}."
                )

        # conventions not supported by all models
        if parameters.get(
            "convention_coprecessing_phase22_set_to_0_at_reference_frequency", False
        ) or parameters.get(
            "convention_t0_set_to_0_at_coprecessing_amplitude22_peak", False
        ):
            if parameters["approximant"] not in ["SEOBNRv5HM", "SEOBNRv5PHM"]:
                raise ValueError(
                    f"The approximant '{parameters['approximant']}' does not support the choice "
                    "for a convention setting the phase of the 2,2 mode or "
                    "the merger time at the peak of the 2,2 mode."
                )

        if parameters.get("gwsignal_environment", False):
            if parameters.get("enable_antisymmetric_modes", False):
                assert parameters["approximant"] == "SEOBNRv5PHM"
                if any(
                    v != 0
                    for _ in (
                        "dA_dict",
                        "dtau_dict",
                        "dw_dict",
                        "domega_dict",
                        "dtau_dict",
                    )
                    for v in parameters[_].values()
                ) or any(parameters[_] != 0 for _ in ("dTpeak", "da6", "ddSO")):
                    warnings.warn(
                        "The use of antisymmetric modes together with GR deviation is "
                        "currently UNREVIEWED, use with caution!!",
                        UserWarning,
                    )

        return parameters

    @staticmethod
    def _validate_eccentricity_parameters(parameters):

        is_anomaly_type_provided = "radial_anomaly_type" in parameters

        parameters = {
            "rel_anomaly": None,
            "mean_anomaly": None,
            "radial_anomaly_type": "rel_anomaly",
        } | parameters

        if parameters["approximant"] == "SEOBNRv5EHM":

            if parameters["radial_anomaly_type"] not in (
                "rel_anomaly",
                "mean_anomaly",
            ):
                raise NotImplementedError(
                    "Unsupported option for 'radial_anomaly_type'. "
                    "Supported options: 'rel_anomaly' and 'mean_anomaly'."
                )

            if (
                parameters["rel_anomaly"] is not None
                and parameters["mean_anomaly"] is not None
            ):
                raise ValueError(
                    "Only one parameter can be specified between "
                    "'rel_anomaly' and 'mean_anomaly'."
                )

            if is_anomaly_type_provided:
                if (
                    parameters["radial_anomaly_type"] == "rel_anomaly"
                    and parameters["mean_anomaly"] is not None
                ):
                    raise ValueError(
                        "'radial_anomaly_type' is set to 'rel_anomaly', "
                        "but the parameter 'mean_anomaly' was provided. "
                        "Provide 'rel_anomaly' instead, or set "
                        "'radial_anomaly_type': 'mean_anomaly'."
                    )
                if (
                    parameters["radial_anomaly_type"] == "mean_anomaly"
                    and parameters["rel_anomaly"] is not None
                ):
                    raise ValueError(
                        "'radial_anomaly_type' is set to 'mean_anomaly', "
                        "but the parameter 'rel_anomaly' was provided. "
                        "Provide 'mean_anomaly' instead, or set "
                        "'radial_anomaly_type': 'rel_anomaly'."
                    )

            if parameters["mean_anomaly"] is not None:
                # Transform input mean anomaly to relativistic anomaly,
                # as this is the input of the model
                parameters["radial_anomaly_type"] = "mean_anomaly"
                parameters["rel_anomaly"] = rel_anomaly_from_mean_anomaly(
                    parameters["mean_anomaly"],
                    parameters["eccentricity"],
                    anomaly_approximant=parameters["anomaly_approximant"],
                )

            elif parameters["rel_anomaly"] is None:
                # If no anomaly is given, set 'rel_anomaly' to zero
                parameters["rel_anomaly"] = 0.0

            # - EccIC: Parameter determining the type of initial frequency.
            # EccIC = 0 for instantaneous initial orbital frequency,
            # and EccIC = 1 for orbit-averaged initial orbital frequency.
            # - t_backwards: The amount of time (in geometric units) to
            # step back in time a given binary system
            # - secular_bwd_int: If True, performs a backwards evolution
            # of a set of secular evolution equations in case the starting
            # separation is smaller than r = 10 M. If False, then raise
            # an error if the starting separation is smaller than r = 10 M.
            # - warning_bwd_int: If True, sends a warning to the user if
            # the backwards integration of the full EOMs is activated
            # (this happens if t_backwards != 0)
            # - warning_secular_bwd_int: If True, sends a warning to the
            # user if the secular backwards integration was activated
            default_eccentricity_parameters = {
                "EccIC": 1,
                "t_backwards": 0.0,
                "secular_bwd_int": True,
                "warning_bwd_int": True,
                "warning_secular_bwd_int": True,
            }
            parameters = default_eccentricity_parameters | parameters

            # Checks already done in the _validate_parameters. We keep
            # here only the consistency checks on the values to make
            # the error messages coherent
            assert not (
                isinstance(parameters["rel_anomaly"], bool)
                or isinstance(parameters["eccentricity"], bool)
            )

            if not 0.0 <= parameters["eccentricity"] < 1.0:
                raise ValueError("Eccentricity must be within the interval [0, 1).")

            if parameters["postadiabatic"]:
                raise ValueError(
                    "The approximant 'SEOBNRv5EHM' does not support a postadiabatic "
                    "evolution. Please, set 'postadiabatic':False in the input "
                    "parameters."
                )

            if parameters["conditioning"] != 1:
                raise ValueError(
                    "The approximant 'SEOBNRv5EHM' cannot be used with the "
                    f"setting 'conditioning':{parameters['conditioning']}. "
                    "Please, set 'conditioning':1 in the input parameters."
                )

            if parameters["f_ref"] != parameters["f22_start"]:
                raise ValueError(
                    "The approximant 'SEOBNRv5EHM' does not support the choice "
                    "for a reference frequency. Please, set 'f_ref' = 'f22_start'."
                )

        else:
            rel_anomaly = (
                parameters["rel_anomaly"]
                if parameters["rel_anomaly"] is not None
                else 0.0
            )
            mean_anomaly = (
                parameters["mean_anomaly"]
                if parameters["mean_anomaly"] is not None
                else 0.0
            )
            if (
                parameters["eccentricity"] != 0.0
                or rel_anomaly != 0.0
                or mean_anomaly != 0.0
            ):
                raise ValueError(
                    "Use the approximant 'SEOBNRv5EHM' for a system with "
                    "non-zero eccentricity or relativistic anomaly."
                )
            parameters["rel_anomaly"] = rel_anomaly

        return parameters

    def _update_settings_for_antisymmetric_modes(self, settings: dict[str, Any | None]):
        enable_antisymmetric_modes = self.parameters.get(
            "enable_antisymmetric_modes", False
        )
        # overrides always
        settings.update(enable_antisymmetric_modes=enable_antisymmetric_modes)
        if not enable_antisymmetric_modes:
            return

        _all_antisymmetric_modes = [(2, 2), (3, 3), (4, 4)]
        _antisymmetric_modes_user_provided = False
        if "antisymmetric_modes" in self.parameters:
            # if user provided, we pass through
            if self.parameters["antisymmetric_modes"]:
                _antisymmetric_modes_user_provided = True
                _all_antisymmetric_modes = self.parameters["antisymmetric_modes"]
        elif self.parameters.get("antisymmetric_modes_hm", True) is False:
            # if set explicitly to False, we do not override
            _antisymmetric_modes_user_provided = True
            _all_antisymmetric_modes = [(2, 2)]

        if not _antisymmetric_modes_user_provided:
            if "lmax" in self.parameters:
                _all_antisymmetric_modes = [
                    _
                    for _ in _all_antisymmetric_modes
                    if _[0] <= self.parameters["lmax"]
                ]
            elif "return_modes" in settings:
                _all_antisymmetric_modes = [
                    _ for _ in _all_antisymmetric_modes if _ in settings["return_modes"]
                ]

        settings.update(antisymmetric_modes=_all_antisymmetric_modes)

        if "ivs_mrd" in self.parameters:
            settings.update(ivs_mrd=self.parameters["ivs_mrd"])

        if "antisymmetric_fits_version" in self.parameters:
            settings.update(
                antisymmetric_fits_version=self.parameters["antisymmetric_fits_version"]
            )

    def generate_td_modes(self):
        """
        Generate dictionary of positive and negative m modes in physical units.
        """
        fmin, dt = self.parameters["f22_start"], self.parameters["deltaT"]
        f_ref = self.parameters.get("f_ref")
        m1, m2 = self.parameters["mass1"], self.parameters["mass2"]
        Mtot = m1 + m2
        eccentricity = self.parameters["eccentricity"]
        rel_anomaly = self.parameters["rel_anomaly"]
        dist = self.parameters["distance"]
        approx: SupportedApproximants = cast(
            SupportedApproximants, self.parameters["approximant"]
        )

        if approx in ["SEOBNRv5HM", "SEOBNRv5EHM", "SEOBNRv5THM"]:
            chi1 = self.parameters["spin1z"]
            chi2 = self.parameters["spin2z"]
        elif approx in ["SEOBNRv5PHM"]:
            chi1 = np.array(
                [
                    self.parameters["spin1x"],
                    self.parameters["spin1y"],
                    self.parameters["spin1z"],
                ]
            )
            chi2 = np.array(
                [
                    self.parameters["spin2x"],
                    self.parameters["spin2y"],
                    self.parameters["spin2z"],
                ]
            )
        else:
            assert False, "Incorrect approximant"

        omega_start = np.pi * fmin * Mtot * lal.MTSUN_SI
        omega_ref = np.pi * f_ref * Mtot * lal.MTSUN_SI

        q = m1 / m2  # Model convention q=m1/m2>=1
        if q < 1.0:
            q = 1 / q

        # Generate internal models, in geometrized units
        settings = {
            "dt": dt,
            "M": Mtot,
            "beta_approx": None,
            "polarizations_from_coprec": False,
        }
        if approx == "SEOBNRv5EHM":
            settings = settings | {
                "EccIC": self.parameters["EccIC"],
                "t_backwards": self.parameters["t_backwards"],
                "secular_bwd_int": self.parameters["secular_bwd_int"],
                "warning_bwd_int": self.parameters["warning_bwd_int"],
                "warning_secular_bwd_int": self.parameters["warning_secular_bwd_int"],
            }

        if "postadiabatic" in self.parameters:
            settings.update(postadiabatic=self.parameters["postadiabatic"])

            if "postadiabatic_type" in self.parameters:
                settings.update(
                    postadiabatic_type=self.parameters["postadiabatic_type"]
                )

        if "r_size_input" in self.parameters:
            settings.update(r_size_input=self.parameters["r_size_input"])

        if "initial_conditions" in self.parameters:
            settings.update(initial_conditions=self.parameters["initial_conditions"])

            if "initial_conditions_postadiabatic_type" in self.parameters:
                settings.update(
                    initial_conditions_postadiabatic_type=self.parameters[
                        "initial_conditions_postadiabatic_type"
                    ]
                )

        # Select mode array
        if self.parameters["mode_array"] is not None:
            settings["return_modes"] = self.parameters["mode_array"]
        if self.parameters["ModeArray"] is not None:
            settings["return_modes"] = self.parameters["ModeArray"]

        if "lmax_nyquist" in self.parameters:
            settings.update(lmax_nyquist=self.parameters["lmax_nyquist"])

        if "dA_dict" in self.parameters:
            settings.update(dA_dict=self.parameters["dA_dict"])
        if "dw_dict" in self.parameters:
            settings.update(dw_dict=self.parameters["dw_dict"])
        if "dTpeak" in self.parameters:
            settings.update(dTpeak=self.parameters["dTpeak"])
        if "da6" in self.parameters:
            settings.update(da6=self.parameters["da6"])
        if "ddSO" in self.parameters:
            settings.update(ddSO=self.parameters["ddSO"])
        if "domega_dict" in self.parameters:
            settings.update(domega_dict=self.parameters["domega_dict"])
        if "dtau_dict" in self.parameters:
            settings.update(dtau_dict=self.parameters["dtau_dict"])
        if "tol_PA" in self.parameters:
            settings.update(tol_PA=self.parameters["tol_PA"])
        if "rtol_ode" in self.parameters:
            settings.update(rtol_ode=self.parameters["rtol_ode"])
        if "atol_ode" in self.parameters:
            settings.update(atol_ode=self.parameters["atol_ode"])
        if "deltaT_sampling" in self.parameters:
            settings.update(deltaT_sampling=self.parameters["deltaT_sampling"])
        if "omega_prec_deviation" in self.parameters:
            settings.update(
                omega_prec_deviation=self.parameters["omega_prec_deviation"]
            )
        if "return_coprec" in self.parameters:
            settings["return_coprec"] = self.parameters["return_coprec"]

        if "lmax" in self.parameters:
            settings.update(lmax=self.parameters["lmax"])

        if (
            "convention_coprecessing_phase22_set_to_0_at_reference_frequency"
            in self.parameters
        ):
            settings.update(
                convention_coprecessing_phase22_set_to_0_at_reference_frequency=self.parameters[
                    "convention_coprecessing_phase22_set_to_0_at_reference_frequency"
                ]
            )

        if "convention_t0_set_to_0_at_coprecessing_amplitude22_peak" in self.parameters:
            settings.update(
                convention_t0_set_to_0_at_coprecessing_amplitude22_peak=self.parameters[
                    "convention_t0_set_to_0_at_coprecessing_amplitude22_peak"
                ]
            )

        self._update_settings_for_antisymmetric_modes(settings)

        if "stationary_phase_approximation" in self.parameters:
            settings.update(
                stationary_phase_approximation=self.parameters[
                    "stationary_phase_approximation"
                ]
            )

            if settings["stationary_phase_approximation"]:
                # Updating the frequency content to be in geometric units
                settings.update(
                    frequency_array=self.parameters["frequency_array"]
                    * (Mtot * lal.MTSUN_SI)
                )
                if "conditioning_tapers" in self.parameters:
                    settings.update(
                        conditioning_tapers=np.asarray(
                            self.parameters["conditioning_tapers"]
                        )
                        / (Mtot * lal.MTSUN_SI)
                    )

        settings.update(f_ref=self.parameters["f_ref"])

        # The additional tidal parameters are forwarded to the THM model
        # through ``settings``; only the deformabilities are passed explicitly.
        if approx == "SEOBNRv5THM":
            for _key in _EXTRA_TIDAL_SETTINGS:
                settings[_key] = self.parameters[_key]
            settings["allow_negative_tides"] = self.parameters["allow_negative_tides"]

        times, h, self._model = generate_modes_opt(
            q,
            chi1,
            chi2,
            omega_start,
            approximant=approx,
            omega_ref=omega_ref,
            eccentricity=eccentricity,
            rel_anomaly=rel_anomaly,
            lambda2Tidal1=self.parameters["lambda2Tidal1"],
            lambda2Tidal2=self.parameters["lambda2Tidal2"],
            settings=settings,
            debug=True,
        )

        # Convert to physical units and LAL convention
        Mpc_to_meters = lal.PC_SI * 1e6
        # Physical times, copying the array for preventing the mutation of the
        # model's array
        times = times * Mtot * lal.MTSUN_SI
        fac = (
            -1 * Mtot * lal.MRSUN_SI / (dist * Mpc_to_meters)
        )  # Minus sign to satisfy LAL convention
        if settings.get("stationary_phase_approximation", False):
            # The SPA+FFT path returns h(f) semi-analytically (it does *not* FFT a
            # time-domain waveform), so we additionally apply the
            # geometric -> SI time unit of the Fourier transform:
            # a frequency-domain strain h(f) has units of strain * second.
            fac *= Mtot * lal.MTSUN_SI

        hlm_dict = {}
        for ellm, mode in h.items():
            ell = int(ellm[0])
            if ellm[2] == "-":
                emm = -int(ellm[3])
            else:
                emm = int(ellm[2])
            hlm_dict[(ell, emm)] = fac * mode

        # If aligned-spin model, compute negative modes using equatorial symmetry
        if approx in ["SEOBNRv5HM", "SEOBNRv5EHM", "SEOBNRv5THM"]:
            if not settings.get("stationary_phase_approximation", False):
                for ellm, mode in h.items():
                    ell = int(ellm[0])
                    emm = int(ellm[2])
                    hlm_dict[(ell, -emm)] = pow(-1, ell) * fac * np.conj(mode)

        # If masses are swapped to satisfy the m1/m2>=1 convention, this implies a
        # pi rotation on the orbital plane, which translates into a minus sign for the odd modes.
        if self.swap_masses:
            # For the SPA+FFT model, generate_fd_polarizations_stationary_phase_approximation
            # adds pi to phi_ref instead
            if not settings.get("stationary_phase_approximation", False):
                for ell, emm in hlm_dict.keys():
                    if np.abs(emm) % 2 != 0:
                        hlm_dict[(ell, emm)] *= -1.0

        return times, hlm_dict

    def generate_td_polarizations(self):
        """
        Generate time-domain polarizations, returned as LAL REAL8TimeSeries.
        """

        incl = self.parameters["inclination"]
        phi = self.parameters["phi_ref"]

        if self.parameters["polarizations_from_coprec"] is False:
            hpc = 0.0
            times, hlm_dict = self.generate_td_modes()
            for ell, emm in hlm_dict:
                hlm = hlm_dict[(ell, emm)]
                ylm = lal.SpinWeightedSphericalHarmonic(
                    incl, np.pi / 2 - phi, -2, ell, emm
                )
                hpc += ylm * hlm

        else:
            fmin, dt = self.parameters["f22_start"], self.parameters["deltaT"]
            f_ref = self.parameters.get("f_ref")
            m1, m2 = self.parameters["mass1"], self.parameters["mass2"]
            Mtot = m1 + m2
            chi1 = np.array(
                [
                    self.parameters["spin1x"],
                    self.parameters["spin1y"],
                    self.parameters["spin1z"],
                ]
            )
            chi2 = np.array(
                [
                    self.parameters["spin2x"],
                    self.parameters["spin2y"],
                    self.parameters["spin2z"],
                ]
            )
            dist = self.parameters["distance"]
            omega_start = np.pi * fmin * Mtot * lal.MTSUN_SI
            omega_ref = np.pi * f_ref * Mtot * lal.MTSUN_SI
            q = m1 / m2
            # Generate internal polarizations, in geometrized units
            settings = {"dt": dt, "M": Mtot, "beta_approx": None}
            if "postadiabatic" in self.parameters:
                settings.update(postadiabatic=self.parameters["postadiabatic"])

                if "postadiabatic_type" in self.parameters:
                    settings.update(
                        postadiabatic_type=self.parameters["postadiabatic_type"]
                    )
            if "initial_conditions" in self.parameters:
                settings.update(
                    initial_conditions=self.parameters["initial_conditions"]
                )

                if "initial_conditions_postadiabatic_type" in self.parameters:
                    settings.update(
                        initial_conditions_postadiabatic_type=self.parameters[
                            "initial_conditions_postadiabatic_type"
                        ]
                    )

            if "r_size_input" in self.parameters:
                settings.update(r_size_input=self.parameters["r_size_input"])

            # Select mode array
            if self.parameters["mode_array"] is not None:
                settings["return_modes"] = self.parameters["mode_array"]
            if self.parameters["ModeArray"] is not None:
                settings["return_modes"] = self.parameters["ModeArray"]

            if "lmax_nyquist" in self.parameters:
                settings.update(lmax_nyquist=self.parameters["lmax_nyquist"])

            if "dA_dict" in self.parameters:
                settings.update(dA_dict=self.parameters["dA_dict"])
            if "dw_dict" in self.parameters:
                settings.update(dw_dict=self.parameters["dw_dict"])
            if "dTpeak" in self.parameters:
                settings.update(dTpeak=self.parameters["dTpeak"])
            if "da6" in self.parameters:
                settings.update(da6=self.parameters["da6"])
            if "ddSO" in self.parameters:
                settings.update(ddSO=self.parameters["ddSO"])
            if "domega_dict" in self.parameters:
                settings.update(domega_dict=self.parameters["domega_dict"])
            if "dtau_dict" in self.parameters:
                settings.update(dtau_dict=self.parameters["dtau_dict"])
            if "tol_PA" in self.parameters:
                settings.update(tol_PA=self.parameters["tol_PA"])
            if "rtol_ode" in self.parameters:
                settings.update(rtol_ode=self.parameters["rtol_ode"])
            if "atol_ode" in self.parameters:
                settings.update(atol_ode=self.parameters["atol_ode"])
            if "deltaT_sampling" in self.parameters:
                settings.update(deltaT_sampling=self.parameters["deltaT_sampling"])
            if "omega_prec_deviation" in self.parameters:
                settings.update(
                    omega_prec_deviation=self.parameters["omega_prec_deviation"]
                )

            if "lmax" in self.parameters:
                settings.update(lmax=self.parameters["lmax"])

            if (
                "convention_coprecessing_phase22_set_to_0_at_reference_frequency"
                in self.parameters
            ):
                settings.update(
                    convention_coprecessing_phase22_set_to_0_at_reference_frequency=self.parameters[
                        "convention_coprecessing_phase22_set_to_0_at_reference_frequency"
                    ]
                )

            if (
                "convention_t0_set_to_0_at_coprecessing_amplitude22_peak"
                in self.parameters
            ):
                settings.update(
                    convention_t0_set_to_0_at_coprecessing_amplitude22_peak=self.parameters[
                        "convention_t0_set_to_0_at_coprecessing_amplitude22_peak"
                    ]
                )

            self._update_settings_for_antisymmetric_modes(settings)

            settings.update(f_ref=self.parameters["f_ref"])
            Mpc_to_meters = lal.PC_SI * 1e6
            fac = (
                -1 * Mtot * lal.MRSUN_SI / (dist * Mpc_to_meters)
            )  # Minus sign to satisfy LAL convention

            # inclination and phiref for polarizations
            settings.update(inclination=incl)
            # If masses are swapped to satisfy the m1/m2>=1 convention,
            # this implies a pi rotation on the orbital plane.
            if self.swap_masses:
                phi += np.pi
            settings.update(phiref=np.pi / 2 - phi)

            # Forward coprecessing_modes_only if requested
            if self.parameters.get("coprecessing_modes_only", False):
                settings["coprecessing_modes_only"] = True

            times, hpc, self._model = generate_prec_hpc_opt(
                q,
                chi1,
                chi2,
                omega_start,
                omega_ref=omega_ref,
                settings=settings,
                debug=True,
            )
            times *= Mtot * lal.MTSUN_SI

            # In coprecessing_modes_only mode, hpc is None: return early.
            # We then accesses model internals (imr_full, qt_array, etc.) directly.
            if hpc is None:
                return None, None

            hpc *= fac

        hp = np.real(hpc)
        hc = -np.imag(hpc)
        epoch = lal.LIGOTimeGPS(times[0])

        hp_lal = lal.CreateREAL8TimeSeries(
            "hplus", epoch, 0, self.parameters["deltaT"], lal.DimensionlessUnit, len(hp)
        )
        hc_lal = lal.CreateREAL8TimeSeries(
            "hcross",
            epoch,
            0,
            self.parameters["deltaT"],
            lal.DimensionlessUnit,
            len(hp),
        )

        hp_lal.data.data = hp
        hc_lal.data.data = hc

        return hp_lal, hc_lal

    # Procedure as in v4PHM in SimInspiralFD
    def generate_td_polarizations_conditioned_1(self):
        """
        Generate time-domain polarizations, with tappering at the beginning
        of the waveform, returned as LAL REAL8TimeSeries.
        """

        hp_lal, hc_lal = self.generate_td_polarizations()
        lalsim.SimInspiralREAL8WaveTaper(hp_lal.data, 1)
        lalsim.SimInspiralREAL8WaveTaper(hc_lal.data, 1)

        return hp_lal, hc_lal

    # General SimInspiralFD procedure, with extra time at the beginning
    def generate_td_polarizations_conditioned_2(self):
        """
        Generate conditioned time-domain polarizations as in
        SimInspiralTDfromTD routine.
        """

        if self.parameters["approximant"] == "SEOBNRv5EHM":
            raise ValueError(
                "The approximant 'SEOBNRv5EHM' cannot be used with the "
                "conditioning routine "
                "'generate_td_polarizations_conditioned_2'. Please use "
                "instead the routine "
                "'generate_td_polarizations_conditioned_1'."
            )

        extra_time_fraction = (
            0.1  # fraction of waveform duration to add as extra time for tapering
        )
        extra_cycles = (
            3.0  # more extra time measured in cycles at the starting frequency
        )

        f_min = self.parameters["f22_start"]
        m1 = self.parameters["mass1"]
        m2 = self.parameters["mass2"]
        S1z = self.parameters["spin1z"]
        S2z = self.parameters["spin2z"]
        original_f_min = f_min

        fisco = 1.0 / (pow(9.0, 1.5) * np.pi * (m1 + m2) * lal.MTSUN_SI)
        if f_min > fisco:
            f_min = fisco

        # upper bound on the chirp time starting at f_min
        tchirp = lalsim.SimInspiralChirpTimeBound(
            f_min, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, S1z, S2z
        )
        # upper bound on the final black hole spin */
        spinkerr = lalsim.SimInspiralFinalBlackHoleSpinBound(S1z, S2z)
        # upper bound on the final plunge, merger, and ringdown time */
        tmerge = lalsim.SimInspiralMergeTimeBound(
            m1 * lal.MSUN_SI, m2 * lal.MSUN_SI
        ) + lalsim.SimInspiralRingdownTimeBound((m1 + m2) * lal.MSUN_SI, spinkerr)

        # extra time to include for all waveforms to take care of situations where the
        # frequency is close to merger (and is sweeping rapidly): this is a few cycles
        # at the low frequency
        textra = extra_cycles / f_min
        # compute a new lower frequency
        fstart = lalsim.SimInspiralChirpStartFrequencyBound(
            (1.0 + extra_time_fraction) * tchirp + tmerge + textra,
            m1 * lal.MSUN_SI,
            m2 * lal.MSUN_SI,
        )

        self.parameters["f22_start"] = fstart

        hp_lal, hc_lal = self.generate_td_polarizations()
        self.parameters["f22_start"] = original_f_min

        # condition the time domain waveform by tapering in the extra time at the
        # beginning and high-pass filtering above original f_min
        lalsim.SimInspiralTDConditionStage1(
            hp_lal, hc_lal, extra_time_fraction * tchirp + textra, original_f_min
        )

        # final tapering at the beginning and at the end to remove filter transients
        # waveform should terminate at a frequency >= Schwarzschild ISCO
        # so taper one cycle at this frequency at the end; should not make
        # any difference to IMR waveforms */
        fisco = 1.0 / (pow(6.0, 1.5) * np.pi * (m1 + m2) * lal.MTSUN_SI)
        lalsim.SimInspiralTDConditionStage2(hp_lal, hc_lal, f_min, fisco)

        return hp_lal, hc_lal

    @contextmanager
    def _mutate_settings(self, settings_name, settings_value, settings=None):
        """Applies changes to the model settings (or parameter) within a context manager

        The changes are rolled back at the end of the opened context.
        """
        _settings = settings
        if _settings is None:
            raise ValueError("The settings to mutate have to be specified")
        _save_setting = _settings.get(settings_name, None)
        _settings[settings_name] = settings_value

        yield

        if _save_setting is not None:
            _settings[settings_name] = _save_setting
        else:
            _settings.pop(settings_name)

    def _deltaT_from_fd_convention(self) -> float:
        """Sampling interval implied by the ``SimInspiralFD`` convention.

        ``f_max`` is taken as the Nyquist frequency of the time-domain waveform; if
        ``deltaF`` is set and ``f_max / deltaF`` is not a power of 2, ``f_max`` is raised
        to the next power-of-2 multiple of ``deltaF``. See
        :py:meth:`.generate_fd_polarizations`.

        Single definition shared by :py:meth:`.evaluate_model` and
        :py:meth:`.generate_fd_polarizations` so that the two cannot disagree.
        """
        f_nyquist = self.parameters["f_max"]
        deltaF = self.parameters.get("deltaF", 0)
        if deltaF != 0:
            n = int(np.round(f_nyquist / deltaF))
            if n & (n - 1):
                f_nyquist = np.ldexp(1, int(np.frexp(n)[1])) * deltaF
        return 0.5 / f_nyquist

    def _compute_conditioning_2_parameters(
        self,
    ) -> _Conditioning2:
        """Computes the quantities for conditioning the waveform.

        This conditioning involves a lower starting frequency as well as additional parameters
        """
        # General SimInspiralFD procedure, with extra time at the beginning
        # if self._model and self._use_model_with_non_uniform_time_arrays:
        #     raise RuntimeError(
        #         "Conditioning not available for the delayed evaluation of waveforms"
        #     )

        if self.parameters["approximant"] == "SEOBNRv5EHM":
            raise ValueError(
                "The approximant 'SEOBNRv5EHM' cannot be used with the "
                "conditioning routine '2' (starting and reference frequency different)."
                "Please use instead the routine "
                "'generate_td_polarizations_conditioned_1'."
            )

        extra_time_fraction = (
            0.1  # fraction of waveform duration to add as extra time for tapering
        )
        extra_cycles = (
            3.0  # more extra time measured in cycles at the starting frequency
        )

        f_min = self.parameters["f22_start"]
        m1 = self.parameters["mass1"]
        m2 = self.parameters["mass2"]
        S1z = self.parameters["spin1z"]
        S2z = self.parameters["spin2z"]

        fisco = 1.0 / (pow(9.0, 1.5) * np.pi * (m1 + m2) * lal.MTSUN_SI)
        if f_min > fisco:
            f_min = fisco

        # upper bound on the chirp time starting at f_min
        tchirp = lalsim.SimInspiralChirpTimeBound(
            f_min, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, S1z, S2z
        )
        # upper bound on the final black hole spin */
        spinkerr = lalsim.SimInspiralFinalBlackHoleSpinBound(S1z, S2z)
        # upper bound on the final plunge, merger, and ringdown time */
        tmerge = lalsim.SimInspiralMergeTimeBound(
            m1 * lal.MSUN_SI, m2 * lal.MSUN_SI
        ) + lalsim.SimInspiralRingdownTimeBound((m1 + m2) * lal.MSUN_SI, spinkerr)

        # extra time to include for all waveforms to take care of situations where the
        # frequency is close to merger (and is sweeping rapidly): this is a few cycles
        # at the low frequency
        textra = extra_cycles / f_min
        # compute a new lower frequency
        fstart = lalsim.SimInspiralChirpStartFrequencyBound(
            (1.0 + extra_time_fraction) * tchirp + tmerge + textra,
            m1 * lal.MSUN_SI,
            m2 * lal.MSUN_SI,
        )

        return _Conditioning2(
            f22_start=fstart,
            extra_time_fraction=extra_time_fraction,
            f_min=f_min,
            tchirp=tchirp,
            textra=textra,
        )

    def generate_fd_polarizations(self):
        """
        Generate Fourier-domain polarizations, returned as LAL COMPLEX16FrequencySeries

        Routine similar to LAL ``SimInspiralFD``.

        This routine assumes that ``f_max`` is the Nyquist frequency of the time-domain waveform,
        so that ``deltaT = 0.5 / f_max``. If ``deltaF`` is set to ``0`` then this routine computes
        a ``deltaF`` that is small enough to represent the Fourier transform of the time-domain
        waveform while ensuring the length of the time-domain signal if a power of 2.

        If ``deltaF`` is specified but ``f_max / deltaF`` is not a power of 2, then ``f_max`` is
        increased so that ``f_max / deltaF`` is the next power of 2. (If the user wishes to discard
        the extra high frequency content, this must be done separately.)

        .. warning::

            The user should take care to ensure that ``deltaF`` is sufficiently small to contain the full
            signal (time series duration ``= 1 / deltaF``). If the provided ``deltaF`` is too large the
            signal will be abruptly truncated.

            Similarly, if the provided ``f_max`` is less than the ringdown frequency the underlying
            waveform generator may raise an error. If not, the frequency domain signal will be aliased
            in the frequency domain.

        """

        # Adjust deltaT depending on sampling rate
        fmax = self.parameters["f_max"]
        f_nyquist = fmax
        deltaF = 0
        if "deltaF" in self.parameters.keys():
            deltaF = self.parameters["deltaF"]

        if deltaF != 0:
            n = int(np.round(fmax / deltaF))
            if n & (n - 1):
                chirplen_exp = np.frexp(n)
                f_nyquist = np.ldexp(1, int(chirplen_exp[1])) * deltaF

        deltaT = 0.5 / f_nyquist
        self.parameters["deltaT"] = deltaT

        # Generate conditioned TD polarizations
        if (
            self.parameters["conditioning"] == 2
            and self.parameters["approximant"] != "SEOBNRv5EHM"
        ):
            hp, hc = self.generate_td_polarizations_conditioned_2()
        else:
            hp, hc = self.generate_td_polarizations_conditioned_1()

        # Adjust signal duration
        if deltaF == 0:
            chirplen = hp.data.length
            chirplen_exp = np.frexp(chirplen)
            chirplen = int(np.ldexp(1, int(chirplen_exp[1])))
            deltaF = 1.0 / (chirplen * deltaT)
            self.parameters["deltaF"] = deltaF

        else:
            chirplen = int(1.0 / (deltaF * deltaT))

        # resize waveforms to the required length
        lal.ResizeREAL8TimeSeries(hp, hp.data.length - chirplen, chirplen)
        lal.ResizeREAL8TimeSeries(hc, hc.data.length - chirplen, chirplen)

        # FFT - Using LAL routines
        hptilde = lal.CreateCOMPLEX16FrequencySeries(
            "FD H_PLUS",
            hp.epoch,
            0.0,
            deltaF,
            lal.DimensionlessUnit,
            int(chirplen / 2.0 + 1),
        )
        hctilde = lal.CreateCOMPLEX16FrequencySeries(
            "FD H_CROSS",
            hc.epoch,
            0.0,
            deltaF,
            lal.DimensionlessUnit,
            int(chirplen / 2.0 + 1),
        )

        plan = lal.CreateForwardREAL8FFTPlan(chirplen, 0)
        lal.REAL8TimeFreqFFT(hctilde, hc, plan)
        lal.REAL8TimeFreqFFT(hptilde, hp, plan)

        return hptilde, hctilde

    def generate_multi_phase_fd_polarizations(self, phi_c_values):
        """
        Generate FD polarizations at a caller-supplied list of phi_c offsets
        relative to ``self.parameters['phi_ref']``. Co-precessing modes are
        computed once and re-projected at each entry of ``phi_c_values``,
        conditioned, and FFT'd in a batched operation.
        This is used for an optimized phase reconstruction procedure with DINGO.

        Unlike :meth:`generate_fd_polarizations` — which returns a LAL
        ``COMPLEX16FrequencySeries`` whose data is the raw rfft of the
        conditioned TD signal and whose start time is stored separately in
        the LAL ``epoch`` metadata — this method returns plain ``np.ndarray``s
        with no metadata slot. The conditioned-signal start time is therefore
        absorbed into a per-frequency phase factor
        ``exp(-2 pi i f * conditioned_epoch)`` applied to the FFT output, so
        the returned arrays are ready to use without an external epoch.
        Comparing against :meth:`generate_fd_polarizations` requires applying
        the same shift to its data buffer.

        Parameters
        ----------
        phi_c_values : array-like of float
            Phase offsets (radians) at which to evaluate the polarizations.
            Each entry is interpreted as an additive shift of ``phi_ref``.

        Returns
        -------
        hpc_fd_list : list of dict
            ``[{"h_plus": np.ndarray, "h_cross": np.ndarray}, ...]`` on
            frequencies ``[0, delta_f, ..., f_max]`` with the epoch included
            as a phase shift. One entry per element of ``phi_c_values``.

        .. note::

            This method is only available for models with precession which support
            second type of conditioning.
        """
        if self.parameters["approximant"] not in ["SEOBNRv5PHM"]:
            raise RuntimeError(
                "This method can be called only for precessing approximants: "
                f"{self.parameters['approximant']}"
            )

        phi_c_values = np.asarray(phi_c_values, dtype=float)
        n_phases = len(phi_c_values)

        # Conditioning parameters
        conditioning = self._compute_conditioning_2_parameters()
        extra_time = (
            conditioning.extra_time_fraction * conditioning.tchirp + conditioning.textra
        )
        f_min = conditioning.f_min
        original_f_min = self.parameters["f22_start"]

        # FFT parameters
        deltaF = self.parameters["deltaF"]
        delta_t = self._deltaT_from_fd_convention()
        self.parameters["deltaT"] = delta_t
        chirplen = int(1.0 / (deltaF * delta_t))

        # Generate model (co-precessing modes only)
        with self._mutate_settings(
            "polarizations_from_coprec", True, self.parameters
        ), self._mutate_settings(
            "coprecessing_modes_only", True, self.parameters
        ), self._mutate_settings(
            "f22_start", conditioning.f22_start, self.parameters
        ):
            self.generate_td_polarizations()

        model = self._model
        iota = self.parameters["inclination"]

        # Physical unit conversion
        m1 = self.parameters["mass1"]
        m2 = self.parameters["mass2"]
        Mtot = m1 + m2
        dist = self.parameters["distance"]
        Mpc_to_meters = lal.PC_SI * 1e6
        fac = -1 * Mtot * lal.MRSUN_SI / (dist * Mpc_to_meters)

        # Schwarzschild ISCO frequency, for Stage2 conditioning
        f_isco = 1.0 / (pow(6.0, 1.5) * np.pi * Mtot * lal.MTSUN_SI)

        phi_offset = np.pi if self.swap_masses else 0.0
        times_phys = model.t  # already in physical units (seconds)
        epoch = lal.LIGOTimeGPS(times_phys[0])
        n_samples = len(times_phys)

        phi_ref = self.parameters["phi_ref"]

        # Multi-phase projection + conditioning loop
        hp_conditioned = []
        hc_conditioned = []

        for phi_c_offset in phi_c_values:
            phiref_k = np.pi / 2 - (phi_ref + phi_c_offset + phi_offset)

            # Project co-precessing modes via model's rotation + SWSH
            hpc_geom = model.compute_hpc_from_coprec_modes(
                phiref=phiref_k, inclination=iota
            )

            # Convert to physical units
            hpc_phys = hpc_geom * fac

            # Create LAL timeseries for conditioning
            hp_lal = lal.CreateREAL8TimeSeries(
                "hplus",
                epoch,
                0,
                delta_t,
                lal.DimensionlessUnit,
                n_samples,
            )
            hc_lal = lal.CreateREAL8TimeSeries(
                "hcross",
                epoch,
                0,
                delta_t,
                lal.DimensionlessUnit,
                n_samples,
            )
            hp_lal.data.data = np.real(hpc_phys)
            hc_lal.data.data = -np.imag(hpc_phys)

            # Apply conditioning
            lalsim.SimInspiralTDConditionStage1(
                hp_lal, hc_lal, extra_time, original_f_min
            )
            lalsim.SimInspiralTDConditionStage2(hp_lal, hc_lal, f_min, f_isco)

            hp_conditioned.append(hp_lal.data.data.copy())
            hc_conditioned.append(hc_lal.data.data.copy())

        # Batched resize + FFT (all phi_c at once)
        # Resize replicates lal.ResizeREAL8TimeSeries(ts, ts.length - chirplen, chirplen)
        hp_stack = np.array(hp_conditioned)
        hc_stack = np.array(hc_conditioned)
        n_cond = hp_stack.shape[1]

        if chirplen <= n_cond:
            hp_batch = hp_stack[:, n_cond - chirplen :]
            hc_batch = hc_stack[:, n_cond - chirplen :]
        else:
            hp_batch = np.zeros((n_phases, chirplen), dtype=np.float64)
            hc_batch = np.zeros((n_phases, chirplen), dtype=np.float64)
            hp_batch[:, chirplen - n_cond :] = hp_stack
            hc_batch[:, chirplen - n_cond :] = hc_stack

        # Batched rfft (matches LAL REAL8TimeFreqFFT normalization: deltaT factor)
        hp_tilde = np.fft.rfft(hp_batch, axis=1) * delta_t
        hc_tilde = np.fft.rfft(hc_batch, axis=1) * delta_t

        # Time shift to account for non-zero epoch
        # (in generate_fd_polarizations this is stored as LAL epoch metadata instead)
        conditioned_epoch = float(hp_lal.epoch) + (n_cond - chirplen) * delta_t
        dt = 1.0 / deltaF + conditioned_epoch
        freqs = np.arange(hp_tilde.shape[1]) * deltaF
        time_shift = np.exp(-1j * 2 * np.pi * dt * freqs)
        hp_tilde *= time_shift[np.newaxis, :]
        hc_tilde *= time_shift[np.newaxis, :]

        return [
            {"h_plus": hp_tilde[k], "h_cross": hc_tilde[k]} for k in range(n_phases)
        ]

    def generate_fd_polarizations_stationary_phase_approximation(self):
        """
        Generate Fourier-domain polarizations by combining the stationary phase
        approximation (SPA) and an interpolated FFT of the end of the
        waveform, where the SPA is no longer fully accurate.

        This is the frequency-domain version of ``SEOBNRv5THM`` [Haberland2026]_, and is
        available only for this approximant.

        Unlike :meth:`generate_fd_polarizations`, this does **not** FFT the
        time-domain waveform on an equidistant frequency-array.
        The model evaluates each mode ``h_lm(f)`` semi-analytically on a frequency grid,
        and those are combined into ``h_+(f)`` and ``h_x(f)`` here.

        Frequency grid:

        * If ``frequency_array`` is present in the parameters (strictly increasing),
          the waveform is evaluated directly on it. ``f_max`` defaults to its highest
          frequency if that is above ``0.5 / deltaT``.
        * Otherwise an equidistant grid on ``[0, f_max]`` with spacing ``deltaF`` is
          built. ``deltaF`` may be adjusted so ``f_max / deltaF`` is an integer. For
          ``deltaF = 0``, ``1 / deltaF`` is the duration of the waveform from the
          lowered start frequency (see below), estimated with the LAL time bounds and
          rounded up to a power of 2 seconds.

        On both grids the waveform occupies the band ``[f22_start, f_max]`` and is
        zero at the other frequencies.

        Following the ``SimInspiralFD`` procedure, ``f22_start`` is internally
        lowered (extra inspiral) so the SPA is clean near the requested start
        frequency.

        The late inspiral and merger are Fourier transformed mode by mode from a time
        series sampled at ``1 / deltaT``, but at least at ``2 f_max`` (4096 Hz for
        ``f_max = 2048``); the output frequencies do not depend on it. Content above
        this sampling rate is aliased into the band. A warning is logged when the
        (2,2) merger frequency of the NR fit is above it; a smaller ``deltaT``
        (``1/8192`` or ``1/16384`` s) then reduces the aliasing, at a cost of a few per
        cent in run time.

        Returns
        -------
        (h_plus, h_cross, frequencies)
            A 3-tuple. The type of ``h_plus`` and ``h_cross`` depends on the
            frequency grid: for an auto-generated equidistant grid they are LAL
            ``COMPLEX16FrequencySeries``; for a user-supplied ``frequency_array``
            they are ``numpy`` arrays on the frequencies returned as third element.

        .. warning::

            ``deltaF`` does not truncate the signal: the model returns the spectrum of
            the complete signal at the requested frequencies. If ``1 / deltaF`` is
            shorter than the signal, its inverse Fourier transform on this grid wraps
            the early inspiral around onto the merger. If ``f_max`` is below the
            ringdown frequency the frequency-domain signal may be aliased.
        """
        # The working values of the SPA path (SPA flag, deltaT/deltaF, frequency
        # grids, f22_start lowered by the SimInspiralFD buffer) reach the model
        # through self.parameters: restore the user's parameters afterwards so that
        # the instance can be reused (the buffer would otherwise compound on every
        # call, and TD/FD calls would take the SPA branch).
        parameters_at_entry = self.parameters.copy()
        try:
            return self._generate_fd_polarizations_stationary_phase_approximation()
        finally:
            self.parameters.clear()
            self.parameters.update(parameters_at_entry)

    def generate_fd_modes(self):
        """
        Generate the frequency-domain modes of ``SEOBNRv5THM`` in physical units,
        following the conventions of LAL ``SimInspiralChooseFDModes``.

        These are the modes that
        :py:meth:`generate_fd_polarizations_stationary_phase_approximation` combines
        into :math:`\\tilde h_+(f)` and :math:`\\tilde h_\\times(f)` (stationary phase
        approximation in the inspiral, FFT of the late inspiral and merger
        [Haberland2026]_), on the same frequency grid extended to negative frequencies:

        * ``frequencies`` runs from ``-f_max`` to ``f_max`` and contains ``f = 0`` once,
          in the middle, as in LAL. For the equidistant grid it is in steps of
          ``deltaF`` (``2 f_max / deltaF + 1`` points). A user-supplied
          ``frequency_array`` is mirrored to negative frequencies, and ``f = 0`` is
          added if the array does not start with it (the modes vanish there).
        * ``h_lm(f)`` is the Fourier transform
          :math:`\\int h_{\\ell m}(t)\\, e^{-2 \\pi i f t}\\, dt` of the mode of
          :py:meth:`generate_td_modes`, with :math:`t = 0` at the merger, in units of
          strain times seconds.
        * The modes with ``m > 0`` are non-zero only at negative frequencies, those with
          ``m < 0`` only at positive frequencies, and
          :math:`h_{\\ell m}(f) = (-1)^\\ell h^*_{\\ell, -m}(-f)`. The other half of the
          spectrum of each mode (counter-rotating content) is not modeled and is zero.
        * The modes do not depend on ``inclination`` and ``phi_ref``. With
          :math:`Y_{\\ell m} = {}_{-2}Y_{\\ell m}(\\iota, \\pi/2 - \\phi_{\\rm ref})`,

          .. math::

              \\tilde h_+(f) = \\frac{1}{2} \\sum_{\\ell, m} \\left[
              h_{\\ell m}(f) Y_{\\ell m} + h^*_{\\ell m}(-f) Y^*_{\\ell m} \\right],
              \\qquad
              \\tilde h_\\times(f) = \\frac{i}{2} \\sum_{\\ell, m} \\left[
              h_{\\ell m}(f) Y_{\\ell m} - h^*_{\\ell m}(-f) Y^*_{\\ell m} \\right]

          gives the polarizations of
          :py:meth:`generate_fd_polarizations_stationary_phase_approximation`. This is
          the sum of LAL ``SimInspiralPolarizationsFromSphHarmFrequencySeries``.
        * As for the polarizations, the inspiral starts below ``f22_start``
          (``SimInspiralFD`` procedure) and each mode carries the start tapers of the
          time-domain conditioning (``SimInspiralTDConditionStage1`` and ``2``) at the
          time at which it radiates at the frequency ``f``. The modes are zero below
          ``f22_start`` and above ``f_max``; the modes with ``m > 2`` start above
          ``f22_start``.

        Returns
        -------
        (frequencies, hlm_dict)
            ``numpy`` arrays: the frequencies in Hz and a dictionary of the modes on
            these frequencies, with keys ``(l, m)`` for both signs of ``m``.
        """
        if self.parameters["approximant"] != "SEOBNRv5THM":
            raise ValueError(
                "Frequency-domain modes are available only for the approximant "
                "SEOBNRv5THM."
            )

        # The parameters are restored as in
        # generate_fd_polarizations_stationary_phase_approximation
        parameters_at_entry = self.parameters.copy()
        try:
            result = self._generate_fd_polarizations_stationary_phase_approximation(
                modes_only=True
            )
        finally:
            self.parameters.clear()
            self.parameters.update(parameters_at_entry)

        hlm_one_sided, grid, offset = result
        grid = np.asarray(grid)
        # As in LAL, f = 0 appears once, in the middle of the frequencies. It is added
        # to a frequency_array that does not start with it: the modes vanish there
        if grid[0] != 0:
            grid = np.concatenate(([0.0], grid))
            offset += 1
        n_negative = len(grid) - 1
        frequencies = np.concatenate((-grid[:0:-1], grid))

        hlm_dict = {}
        for (ell, emm), hlm in hlm_one_sided.items():
            # Swapped masses are a pi rotation in the orbital plane, i.e. a minus sign
            # for the odd modes, which generate_td_modes does not apply to the SPA modes
            if self.swap_masses and emm % 2 != 0:
                hlm = -hlm
            # The SPA+FFT model evaluates, for m > 0, the dominant (positive-frequency)
            # half of the spectrum of conj(h_lm): h_lm(-f)^* = (-1)^l h_{l,-m}(f), f > 0
            hlm_on_grid = np.zeros(len(grid), dtype=np.complex128)
            hlm_on_grid[offset : offset + len(hlm)] = hlm

            mode_positive_m = np.zeros(len(frequencies), dtype=np.complex128)
            mode_positive_m[:n_negative] = np.conj(hlm_on_grid[::-1][:n_negative])
            mode_negative_m = np.zeros(len(frequencies), dtype=np.complex128)
            mode_negative_m[n_negative:] = pow(-1, ell) * hlm_on_grid

            hlm_dict[(ell, emm)] = mode_positive_m
            hlm_dict[(ell, -emm)] = mode_negative_m

        return frequencies, hlm_dict

    def _generate_fd_polarizations_stationary_phase_approximation(
        self, modes_only: bool = False
    ):
        """See :py:meth:`.generate_fd_polarizations_stationary_phase_approximation`.

        With ``modes_only`` (used by :py:meth:`.generate_fd_modes`), the modes are
        returned before they are combined: the dictionary of
        :py:meth:`.generate_td_modes`, the frequency grid on which the polarizations
        would be returned, and the index in that grid of the first frequency at which
        the modes are evaluated.
        """
        if self.parameters["approximant"] not in ["SEOBNRv5THM"]:
            raise ValueError(
                "Currently only SEOBNRv5THM supports the SPA + FFT method. Please choose this approximant."
            )
        self.parameters["stationary_phase_approximation"] = True

        # Adjust deltaT depending on sampling rate
        fmax = self.parameters["f_max"]
        f_nyquist = fmax
        deltaF = 0
        if "deltaF" in self.parameters.keys():
            deltaF = self.parameters["deltaF"]

        if deltaF != 0:
            n = int(np.round(fmax / deltaF))
            if n & (n - 1):
                chirplen_exp = np.frexp(n)
                f_nyquist = np.ldexp(1, int(chirplen_exp[1])) * deltaF

        # Should be checked
        deltaT = min((self.parameters.get("deltaT", 0.5 / f_nyquist), 0.5 / f_nyquist))

        self.parameters["deltaT"] = deltaT
        self.parameters["deltaF"] = deltaF

        # General SimInspiralFD procedure, with extra time at the beginning
        extra_time_fraction = (
            0.1  # fraction of waveform duration to add as extra time for tapering
        )
        extra_cycles = (
            3.0  # more extra time measured in cycles at the starting frequency
        )

        f_min = self.parameters["f22_start"]
        m1 = self.parameters["mass1"]
        m2 = self.parameters["mass2"]
        S1z = self.parameters["spin1z"]
        S2z = self.parameters["spin2z"]
        # original_f_min = f_min

        fisco = 1.0 / (pow(9.0, 1.5) * np.pi * (m1 + m2) * lal.MTSUN_SI)
        if f_min > fisco:
            f_min = fisco

        # upper bound on the chirp time starting at f_min
        tchirp = lalsim.SimInspiralChirpTimeBound(
            f_min, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, S1z, S2z
        )
        # upper bound on the final black hole spin */
        spinkerr = lalsim.SimInspiralFinalBlackHoleSpinBound(S1z, S2z)
        # upper bound on the final plunge, merger, and ringdown time */
        tmerge = lalsim.SimInspiralMergeTimeBound(
            m1 * lal.MSUN_SI, m2 * lal.MSUN_SI
        ) + lalsim.SimInspiralRingdownTimeBound((m1 + m2) * lal.MSUN_SI, spinkerr)

        # extra time to include for all waveforms to take care of situations where the
        # frequency is close to merger (and is sweeping rapidly): this is a few cycles
        # at the low frequency
        textra = extra_cycles / f_min
        # duration of the waveform from the new lower frequency
        duration = (1.0 + extra_time_fraction) * tchirp + tmerge + textra
        # compute a new lower frequency
        fstart = lalsim.SimInspiralChirpStartFrequencyBound(
            duration,
            m1 * lal.MSUN_SI,
            m2 * lal.MSUN_SI,
        )

        equidistant_grid = False

        if "frequency_array" not in self.parameters:
            equidistant_grid = True

            if deltaF == 0:
                # the duration rounded up to a power of 2 seconds
                deltaF = 2.0 ** -np.ceil(np.log2(duration))

            f_start = self.parameters["f22_start"]

            # f_start tells us where the waveform starts to be complete, i.e.
            # where all modes start to be fully contained in frequency

            # We need to be careful about the start of the higher-order modes
            f_max = fmax

            # We potentially change the deltaF here, such that
            # f_max is contained in the full frequency grid [0, f_max]
            # we need this to have consistency between the frequency grid and
            # the full frequency grid later on

            full_size = int(np.round(f_max / deltaF))
            deltaF = f_max / full_size
            f_end = f_max  # np.min((f_max, 2048.))

            # This is the index just below f_start in the full frequency grid
            # (excluding f_start, i.e. start_zeros * deltaF < f_start)
            start_zeros = int(np.ceil(f_start / deltaF - 1))
            # This is the index just below f_end in the full frequency grid
            # (including f_end, i.e. end_zeros * deltaF <= f_min)
            end_zeros = int(np.floor(f_end / deltaF))

            # The number of frequency points we want to evaluate the
            # FD waveform on
            self.parameters["frequency_array"] = np.linspace(
                (start_zeros + 1) * deltaF,
                end_zeros * deltaF,
                end_zeros - start_zeros,
            )

            # This is to write the FD waveform into a full frequency
            # grid from [0, fmax]
            self.parameters["full_frequency_grid"] = np.linspace(
                0.0, f_max, full_size + 1
            )

            # This way we have
            # self.parameters["full_frequency_grid"][start_zeros+1:end_zeros+1]
            #         ==
            # self.parameters["frequency_array"]
        else:
            # The waveform is zero outside [f22_start, f_max]; it is evaluated at the
            # frequencies of the band only. The Fourier transform of the merger covers
            # them, as it is sampled at least at 2 f_max
            self.parameters["full_frequency_grid"] = self.parameters["frequency_array"]
            start_idx = np.searchsorted(
                self.parameters["full_frequency_grid"], self.parameters["f22_start"]
            )
            end_idx = np.searchsorted(
                self.parameters["full_frequency_grid"], fmax, side="right"
            )
            if start_idx == end_idx:
                raise ValueError(
                    "No frequency of frequency_array lies between f22_start and f_max!"
                )
            self.parameters["frequency_array"] = self.parameters["full_frequency_grid"][
                start_idx:end_idx
            ]

        # Generate the modes from the lower frequency
        self.parameters["f22_start"] = fstart
        # The model tapers the start of its modes as SimInspiralTDConditionStage1
        # and 2 taper the time-domain waveform in generate_fd_polarizations
        self.parameters["conditioning_tapers"] = (
            extra_time_fraction * tchirp + textra,
            1.0 / f_min,
        )

        _, hlm_dict = self.generate_td_modes()

        if modes_only:
            if equidistant_grid:
                return hlm_dict, self.parameters["full_frequency_grid"], start_zeros + 1
            return hlm_dict, self.parameters["full_frequency_grid"], start_idx

        incl = self.parameters["inclination"]
        # Swapped masses are a pi rotation in the orbital plane; the SPA modes are
        # not sign-flipped in generate_td_modes, so rotate phi_ref instead
        phi = self.parameters["phi_ref"] + (np.pi if self.swap_masses else 0.0)

        n_freqs = len(self.parameters["frequency_array"])
        hp = np.zeros(n_freqs, dtype=np.complex128)
        hc = np.zeros(n_freqs, dtype=np.complex128)

        for ell, emm in hlm_dict:
            hlm = hlm_dict[(ell, emm)]
            ylm = lal.SpinWeightedSphericalHarmonic(incl, np.pi / 2 - phi, -2, ell, emm)
            if emm > 0:
                # This already takes care of the m > 0 and m < 0 modes in the
                # SPA part
                ylminusm = lal.SpinWeightedSphericalHarmonic(
                    incl, np.pi / 2 - phi, -2, ell, -emm
                )
                hp += 0.5 * (np.conjugate(ylm) + pow(-1, ell) * ylminusm) * hlm
                hc += (-0.5j) * (np.conjugate(ylm) + pow(-1, ell + 1) * ylminusm) * hlm

        if equidistant_grid:
            hptilde = lal.CreateCOMPLEX16FrequencySeries(
                "FD H_PLUS",
                0.0,  # epoch
                0,
                deltaF,
                lal.DimensionlessUnit,
                full_size + 1,
            )

            hptilde.data.data[:] = 0.0

            hctilde = lal.CreateCOMPLEX16FrequencySeries(
                "FD H_CROSS",
                0.0,  # epoch
                0,
                deltaF,
                lal.DimensionlessUnit,
                full_size + 1,
            )

            hctilde.data.data[:] = 0.0

            hptilde.data.data[start_zeros + 1 : end_zeros + 1] = hp
            hctilde.data.data[start_zeros + 1 : end_zeros + 1] = hc

            return hptilde, hctilde, self.parameters["full_frequency_grid"]
        else:
            zeros = (start_idx, len(self.parameters["full_frequency_grid"]) - end_idx)
            return (
                np.pad(hp, zeros),
                np.pad(hc, zeros),
                self.parameters["full_frequency_grid"],
            )
