import numpy as np
from bilby.core import utils
from bilby.core.utils import logger
from bilby.gw.conversion import bilby_to_lalsimulation_spins
from bilby.gw.utils import safe_cast_mode_to_int

from pyseobnr.generate_waveform import GenerateWaveform


def normalize_mode_array(mode_array):
    if mode_array is None:  # the default modes of the approximant
        return None
    out = []
    for x in mode_array:
        if isinstance(x, str):
            a, b = x.strip("[]()").split(",")
            out.append((int(a), int(b)))
        else:
            out.append((int(x[0]), int(x[1])))
    return out


def SEOBNRv5_binary_neutron_star(
    frequency_array,
    mass_1,
    mass_2,
    luminosity_distance,
    a_1,
    tilt_1,
    phi_12,
    a_2,
    tilt_2,
    phi_jl,
    theta_jn,
    phase,
    lambda_1,
    lambda_2,
    **kwargs,
):
    """
    A binary neutron star waveform model wrapping pyseobnr's SEOBNRv5THM
    (aligned-spin, tidal) approximant.

    Parameters
    ==========
    frequency_array: array_like
        The frequencies at which we want to calculate the strain
    mass_1: float
        The mass of the heavier object in solar masses
    mass_2: float
        The mass of the lighter object in solar masses
    luminosity_distance: float
        The luminosity distance in megaparsec
    a_1: float
        Dimensionless primary spin magnitude
    tilt_1: float
        Primary tilt angle
    phi_12: float
        Azimuthal angle between the two component spins
    a_2: float
        Dimensionless secondary spin magnitude
    tilt_2: float
        Secondary tilt angle
    phi_jl: float
        Azimuthal angle between the total binary angular momentum and the
        orbital angular momentum
    theta_jn: float
        Angle between the total binary angular momentum and the line of sight
    phase: float
        The phase at coalescence
    lambda_1: float
        Dimensionless quadrupolar tidal deformability of the primary (heavier)
        object, Lambda_1 = (2/3) k2_1 / C_1^5
    lambda_2: float
        Dimensionless quadrupolar tidal deformability of the secondary (lighter)
        object, Lambda_2 = (2/3) k2_2 / C_2^5
    kwargs: dict
        Optional keyword arguments
        Supported arguments:

        - waveform_approximant
        - reference_frequency
        - minimum_frequency
        - maximum_frequency
        - catch_waveform_errors
        - pn_amplitude_order
        - allow_negative_tides: accept negative lambda_1 and lambda_2 (default
          False: they raise a ValueError, also with catch_waveform_errors)
        - mode_array:
          Activate a specific mode array and evaluate the model using those
          modes only.  e.g. waveform_arguments =
          dict(waveform_approximant='IMRPhenomHM', mode_array=[[2,2],[2,-2]])
          returns the 22 and 2-2 modes only of IMRPhenomHM.  You can only
          specify modes that are included in that particular model.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[2,-2],[5,5],[5,-5]]) is not allowed because the
          55 modes are not included in this model.  Be aware that some models
          only take positive modes and return the positive and the negative
          mode together, while others need to call both.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[4,-4]]) returns the 22 and 2-2 of IMRPhenomHM.
          However, waveform_arguments =
          dict(waveform_approximant='IMRPhenomXHM', mode_array=[[2,2],[4,-4]])
          returns the 22 and 4-4 of IMRPhenomXHM.

    Returns
    =======
    dict: A dictionary with the plus and cross polarisation strain modes

    Notes
    =====
    This function is a temporary wrapper to the interface that will
    likely be significantly changed or removed in a future release.
    It calls pyseobnr's ``GenerateWaveform`` directly (not GWsignal) and targets
    the aligned-spin tidal approximant ``SEOBNRv5THM``; in-plane spin components
    (from nonzero tilt_1/tilt_2) are not supported by that model. Without a
    ``mode_array`` (or with ``None``) the model's default modes are used: (2,2),
    (2,1), (3,3) and (4,4).
    """

    # print(f"{frequency_array=}, {mass_1=}, {mass_2=}, {luminosity_distance=}, {a_1=}, {tilt_1=}, {phi_12=}, {a_2=}, {tilt_2=}, {phi_jl=}, {theta_jn=}, {phase=}, {lambda_1=}, {lambda_2=}, {kwargs=}")

    iota, spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z = (
        bilby_to_lalsimulation_spins(
            theta_jn=theta_jn,
            phi_jl=phi_jl,
            tilt_1=tilt_1,
            tilt_2=tilt_2,
            phi_12=phi_12,
            a_1=a_1,
            a_2=a_2,
            mass_1=mass_1 * utils.solar_mass,
            mass_2=mass_2 * utils.solar_mass,
            reference_frequency=kwargs.get("reference_frequency", 50.0),
            phase=phase,
        )
    )

    # The MB likelihood just writes 'frequencies' into the waveform_parameters
    if "frequencies" in kwargs:
        frequency_array = kwargs["frequencies"]

    # The Relative binning likelihood just writes 'frequency_bin_edges' into the
    # waveform_parameters
    if "frequency_bin_edges" in kwargs:
        if "fiducial" in kwargs and kwargs["fiducial"] == 1:
            frequency_array = frequency_array
        else:
            frequency_array = kwargs["frequency_bin_edges"]

    waveform_kwargs = dict(
        approximant="SEOBNRv5THM",
        mass1=mass_1,
        mass2=mass_2,
        lambda2Tidal1=lambda_1,
        lambda2Tidal2=lambda_2,
        allow_negative_tides=kwargs.get("allow_negative_tides", False),
        spin1x=spin_1x,
        spin1y=spin_1y,
        spin1z=spin_1z,
        spin2x=spin_2x,
        spin2y=spin_2y,
        spin2z=spin_2z,
        f22_start=kwargs.get("minimum_frequency", 20.0),
        f_ref=kwargs.get("reference_frequency", 50.0),
        deltaF=1.0
        / kwargs.get("duration", 1.0 / (frequency_array[1] - frequency_array[0])),
        deltaT=1.0 / kwargs.get("sampling_frequency", 2 * frequency_array[-1]),
        mode_array=normalize_mode_array(kwargs.get("mode_array")),
        f_max=frequency_array[-1],
        pn_amplitude_order=0,
        phi_ref=phase,
        distance=luminosity_distance,
        inclination=iota,
        eccentricity=0.0,
        longAscNodes=0.0,
        meanPerAno=0.0,
        frequency_array=frequency_array,
    )

    catch_waveform_errors = kwargs.get("catch_waveform_errors", False)

    try:
        if kwargs.get("FFT", False):  # One can also add fiducial support
            v5T = GenerateWaveform(waveform_kwargs)
            hplus_data, hcross_data = v5T.generate_fd_polarizations()
            hplus = hplus_data.data.data
            hcross = hcross_data.data.data

            # This is to have t=0 the merger time
            freqs = np.arange(hplus_data.data.length) * hplus_data.deltaF
            time_shift = np.exp(-1j * 2 * np.pi * freqs * np.float64(hplus_data.epoch))
            hplus *= time_shift
            hcross *= time_shift
            assert len(freqs) == len(
                frequency_array
            ), f"pyseobnr returned {len(freqs)} frequencies but expected to return {len(frequency_array)}"
        else:
            v5T = GenerateWaveform(waveform_kwargs)
            hplus, hcross, freqs = (
                v5T.generate_fd_polarizations_stationary_phase_approximation()
            )
            assert len(freqs) == len(
                frequency_array
            ), f"pyseobnr returned {len(freqs)} frequencies but expected to return {len(frequency_array)}"
    except Exception as e:
        if not catch_waveform_errors:
            raise
        else:
            EDOM = (
                "Internal function call failed: Input domain error" in e.args[0]
            ) or "Input domain error" in e.args[0]
            if EDOM:
                failed_parameters = dict(
                    mass_1=mass_1,
                    mass_2=mass_2,
                    spin_1=(spin_1x, spin_1y, spin_1z),
                    spin_2=(spin_2x, spin_2y, spin_2z),
                    Lambda2_1=lambda_1,
                    lambda2_2=lambda_2,
                    luminosity_distance=luminosity_distance,
                    iota=iota,
                    phase=phase,
                    eccentricity=0.0,
                    start_frequency=waveform_kwargs["f22_start"],
                )
                logger.warning(
                    "Evaluating the waveform failed with error: {}\n".format(e)
                    + "The parameters were {}\n".format(failed_parameters)
                    + "Likelihood will be set to -inf."
                )
                return None
            else:
                raise

    return dict(plus=hplus, cross=hcross)


def gwsignal_eccentric_binary_black_hole(
    frequency_array,
    mass_1,
    mass_2,
    luminosity_distance,
    a_1,
    tilt_1,
    phi_12,
    a_2,
    tilt_2,
    phi_jl,
    theta_jn,
    phase,
    eccentricity,
    mean_per_ano,
    **kwargs,
):
    """
    A binary black hole waveform model using GWsignal

    Parameters
    ==========
    frequency_array: array_like
        The frequencies at which we want to calculate the strain
    mass_1: float
        The mass of the heavier object in solar masses
    mass_2: float
        The mass of the lighter object in solar masses
    luminosity_distance: float
        The luminosity distance in megaparsec
    a_1: float
        Dimensionless primary spin magnitude
    tilt_1: float
        Primary tilt angle
    phi_12: float
        Azimuthal angle between the two component spins
    a_2: float
        Dimensionless secondary spin magnitude
    tilt_2: float
        Secondary tilt angle
    phi_jl: float
        Azimuthal angle between the total binary angular momentum and the
        orbital angular momentum
    theta_jn: float
        Angle between the total binary angular momentum and the line of sight
    phase: float
        The phase at coalescence
    eccentricity: float
        Orbital eccentricity
    mean_per_ano: float
        Relativistic anomaly
    kwargs: dict
        Optional keyword arguments
        Supported arguments:

        - waveform_approximant
        - reference_frequency
        - minimum_frequency
        - maximum_frequency
        - catch_waveform_errors
        - pn_amplitude_order
        - mode_array:
          Activate a specific mode array and evaluate the model using those
          modes only.  e.g. waveform_arguments =
          dict(waveform_approximant='IMRPhenomHM', mode_array=[[2,2],[2,-2]])
          returns the 22 and 2-2 modes only of IMRPhenomHM.  You can only
          specify modes that are included in that particular model.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[2,-2],[5,5],[5,-5]]) is not allowed because the
          55 modes are not included in this model.  Be aware that some models
          only take positive modes and return the positive and the negative
          mode together, while others need to call both.  e.g.
          waveform_arguments = dict(waveform_approximant='IMRPhenomHM',
          mode_array=[[2,2],[4,-4]]) returns the 22 and 2-2 of IMRPhenomHM.
          However, waveform_arguments =
          dict(waveform_approximant='IMRPhenomXHM', mode_array=[[2,2],[4,-4]])
          returns the 22 and 4-4 of IMRPhenomXHM.

    Returns
    =======
    dict: A dictionary with the plus and cross polarisation strain modes

    Notes
    =====
    This function is a temporary wrapper to the interface that will
    likely be significantly changed or removed in a future release.
    This version is only intended to be used with `SEOBNRv5EHM` and
    `TEOBResumS-DALI`, and does not have full functionality for other waveform models.
    """

    import astropy.units as u
    from lalsimulation.gwsignal import GenerateFDWaveform
    from lalsimulation.gwsignal.models import gwsignal_get_waveform_generator

    waveform_kwargs = dict(
        waveform_approximant="SEOBNRv5PHM",
        reference_frequency=50.0,
        minimum_frequency=20.0,
        maximum_frequency=frequency_array[-1],
        catch_waveform_errors=False,
        mode_array=None,
        pn_amplitude_order=0,
    )
    waveform_kwargs.update(kwargs)

    waveform_approximant = waveform_kwargs["waveform_approximant"]
    if waveform_approximant not in ["SEOBNRv5EHM", "TEOBResumSDALI"]:
        if waveform_approximant == "IMRPhenomXPHM":
            logger.warning(
                "The new waveform interface is unreviewed for this model"
                + "and it is only intended for testing."
            )
        else:
            raise ValueError("The new waveform interface is unreviewed for this model.")
    reference_frequency = waveform_kwargs["reference_frequency"]
    minimum_frequency = waveform_kwargs["minimum_frequency"]
    maximum_frequency = waveform_kwargs["maximum_frequency"]
    catch_waveform_errors = waveform_kwargs["catch_waveform_errors"]
    mode_array = waveform_kwargs["mode_array"]
    pn_amplitude_order = waveform_kwargs["pn_amplitude_order"]

    if pn_amplitude_order != 0:
        # This is to mimic the behaviour in
        # https://git.ligo.org/lscsoft/lalsuite/-/blob/master/lalsimulation/lib/LALSimInspiral.c#L5542
        if pn_amplitude_order == -1:
            if waveform_approximant in ["SpinTaylorT4", "SpinTaylorT5"]:
                pn_amplitude_order = (
                    3  # Equivalent to MAX_PRECESSING_AMP_PN_ORDER in LALSimulation
                )
            else:
                pn_amplitude_order = (
                    6  # Equivalent to MAX_NONPRECESSING_AMP_PN_ORDER in LALSimulation
                )
        start_frequency = minimum_frequency * 2.0 / (pn_amplitude_order + 2)
    else:
        start_frequency = minimum_frequency

    # Call GWsignal generator
    wf_gen = gwsignal_get_waveform_generator(waveform_approximant)

    delta_frequency = frequency_array[1] - frequency_array[0]

    frequency_bounds = (frequency_array >= minimum_frequency) * (
        frequency_array <= maximum_frequency
    )

    iota, spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z = (
        bilby_to_lalsimulation_spins(
            theta_jn=theta_jn,
            phi_jl=phi_jl,
            tilt_1=tilt_1,
            tilt_2=tilt_2,
            phi_12=phi_12,
            a_1=a_1,
            a_2=a_2,
            mass_1=mass_1 * utils.solar_mass,
            mass_2=mass_2 * utils.solar_mass,
            reference_frequency=reference_frequency,
            phase=phase,
        )
    )

    longitude_ascending_nodes = 0.0

    # Check if conditioning is needed
    condition = 0
    if wf_gen.metadata["implemented_domain"] == "time":
        condition = 1

    # Create dict for gwsignal generator
    gwsignal_dict = {
        "mass1": mass_1 * u.solMass,
        "mass2": mass_2 * u.solMass,
        "spin1x": spin_1x * u.dimensionless_unscaled,
        "spin1y": spin_1y * u.dimensionless_unscaled,
        "spin1z": spin_1z * u.dimensionless_unscaled,
        "spin2x": spin_2x * u.dimensionless_unscaled,
        "spin2y": spin_2y * u.dimensionless_unscaled,
        "spin2z": spin_2z * u.dimensionless_unscaled,
        "deltaF": delta_frequency * u.Hz,
        "f22_start": start_frequency * u.Hz,
        "f_max": maximum_frequency * u.Hz,
        "f22_ref": reference_frequency * u.Hz,
        "phi_ref": phase * u.rad,
        "distance": luminosity_distance * u.Mpc,
        "inclination": iota * u.rad,
        "eccentricity": eccentricity * u.dimensionless_unscaled,
        "longAscNodes": longitude_ascending_nodes * u.rad,
        "meanPerAno": mean_per_ano * u.rad,
        # 'ModeArray': mode_array,
        "condition": condition,
    }

    if mode_array is not None:
        try:
            mode_array = [
                tuple(map(safe_cast_mode_to_int, mode)) for mode in mode_array
            ]
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Unable to convert mode_array elements to tuples of ints. "
                f"mode_array: {mode_array}, Error: {e}"
            ) from e
        gwsignal_dict.update(ModeArray=mode_array)

    # Pass extra waveform arguments to gwsignal
    extra_args = waveform_kwargs.copy()

    for key in [
        "waveform_approximant",
        "reference_frequency",
        "minimum_frequency",
        "maximum_frequency",
        "catch_waveform_errors",
        "mode_array",
        "pn_spin_order",
        "pn_amplitude_order",
        "pn_tidal_order",
        "pn_phase_order",
        "numerical_relativity_file",
    ]:
        if key in extra_args.keys():
            del extra_args[key]

    gwsignal_dict.update(extra_args)

    try:
        hpc = GenerateFDWaveform(gwsignal_dict, wf_gen)
    except Exception as e:
        if not catch_waveform_errors:
            raise
        else:
            EDOM = (
                ("Internal function call failed: Input domain error" in e.args[0])
                or "Input domain error" in e.args[0]
                or "initial" in e.args[0]
            )
            # LP: error catching for TEOBResumS-DALI initial conditions
            # See https://git.ligo.org/rossella.gamba/bilby/-/compare/master...master?from_project_id=1846
            if EDOM:
                failed_parameters = dict(
                    mass_1=mass_1,
                    mass_2=mass_2,
                    spin_1=(spin_1x, spin_1y, spin_1z),
                    spin_2=(spin_2x, spin_2y, spin_2z),
                    luminosity_distance=luminosity_distance,
                    iota=iota,
                    phase=phase,
                    eccentricity=eccentricity,
                    start_frequency=minimum_frequency,
                )
                logger.warning(
                    "Evaluating the waveform failed with error: {}\n".format(e)
                    + "The parameters were {}\n".format(failed_parameters)
                    + "Likelihood will be set to -inf."
                )
                return None
            else:
                raise

    hplus = hpc.hp
    hcross = hpc.hc

    h_plus = np.zeros_like(frequency_array, dtype=complex)
    h_cross = np.zeros_like(frequency_array, dtype=complex)

    if len(hplus) > len(frequency_array):
        logger.debug(
            "GWsignal waveform longer than bilby's `frequency_array`"
            + "({} vs {}), ".format(len(hplus), len(frequency_array))
            + "probably because padded with zeros up to the next"
            + "power of two length. Truncating GWsignal array."
        )
        h_plus = hplus[: len(h_plus)]
        h_cross = hcross[: len(h_cross)]
    else:
        h_plus[: len(hplus)] = hplus
        h_cross[: len(hcross)] = hcross

    h_plus *= frequency_bounds
    h_cross *= frequency_bounds

    if condition:
        dt = 1 / hplus.df.value + hplus.epoch.value
        time_shift = np.exp(-1j * 2 * np.pi * dt * frequency_array[frequency_bounds])
        h_plus[frequency_bounds] *= time_shift
        h_cross[frequency_bounds] *= time_shift

    return dict(plus=h_plus, cross=h_cross)
