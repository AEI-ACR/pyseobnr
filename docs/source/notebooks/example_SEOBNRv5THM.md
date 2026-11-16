---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.6
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# SEOBNRv5THM: aligned spin binary neutron star model example

This notebook gives examples on how to run the SEOBNRv5THM waveform generator for binary neutron stars
([arXiv:2503.18934](https://arxiv.org/abs/2503.18934)).

SEOBNRv5THM builds on the binary-black-hole model SEOBNRv5HM. It adds adiabatic and dynamical (f-mode) tides
of quadrupolar and octupolar order, the spin-induced multipoles of the neutron stars, a merger time calibrated
to binary-neutron-star numerical-relativity simulations, and a phenomenological model of the pre-merger (2,2) mode.
The waveform ends at the merger: after it, all modes are tapered to zero.
A frequency-domain version, which combines the stationary phase approximation with an FFT of the late inspiral
and merger ([arXiv:2606.02690](https://arxiv.org/abs/2606.02690)), is shown at the end of this notebook.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
```

## Using the _pyseobnr_ interface

The following demonstrates how to use the internal SEOBNRv5THM waveform generator. It takes in parameters in geometric units and returns results in geometric units as well. It also gives access to things beyond the waveform modes, such as the dynamics.

In addition to the mass ratio, the spins and the starting frequency, the model takes the dimensionless quadrupolar tidal deformabilities $\Lambda_2^{(i)} = \frac{2}{3} k_2^{(i)} / C_i^5$ of the two stars, `lambda2Tidal1` and `lambda2Tidal2`, where $k_2^{(i)}$ is the Love number and $C_i$ the compactness of star $i$. A vanishing deformability describes a black hole. Negative deformabilities raise an error unless the setting `allow_negative_tides` is `True`, e.g. to probe the black-hole limit from both sides.

```{code-cell} ipython3
import warnings

warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")  # silence LAL warnings
from pyseobnr.generate_waveform import GenerateWaveform, generate_modes_opt
```

```{code-cell} ipython3
# Input parameters, for a 1.4 + 1.3 solar-mass binary
q = 1.4 / 1.3  # mass ratio m1/m2 >= 1
chi_1 = 0.05
chi_2 = -0.03
lambda2Tidal1 = 500.0  # tidal deformability of the primary (1.4 solar masses)
lambda2Tidal2 = 800.0  # tidal deformability of the secondary (1.3 solar masses)
omega_start = 0.006  # orbital frequency in geometric units with M=1, ~ 144 Hz for M = 2.7 solar masses
```

Note that, given their low total masses, BNS signals in ground-based detectors usually span multiple thousands of cycles starting from 20 Hz or lower.

## Default mode
We get a time array and a dictionary of complex modes. By default, SEOBNRv5THM returns the (2,2), (2,1), (3,3) and (4,4) modes. Note that for *non-precessing* spins, *only positive m modes are returned*

```{code-cell} ipython3
t, modes = generate_modes_opt(
    q,
    chi_1,
    chi_2,
    omega_start,
    lambda2Tidal1=lambda2Tidal1,
    lambda2Tidal2=lambda2Tidal2,
    approximant="SEOBNRv5THM",
)
```

```{code-cell} ipython3
modes.keys()
```

```{code-cell} ipython3
plt.figure()
plt.plot(t, modes["2,2"].real)
plt.xlabel("Time (M)")
plt.ylabel(r"$\Re[h_{22}]$")
plt.grid(True)
```

The model sets $t=0$ at the attachment time of the merger model, its estimate of the merger. There is no ringdown: after the attachment, the amplitude of all modes is tapered to zero and the frequency is continued to an asymptotic value.

```{code-cell} ipython3
plt.figure()
plt.plot(t, np.abs(modes["2,2"]))
plt.xlabel("Time (M)")
plt.ylabel(r"$|h_{22}|$")
plt.axvline(x=0, ls="--", color="k")
plt.xlim(-1000, 100)
plt.grid(True)
```

### Tidal effects

Setting both deformabilities to zero gives the black-hole limit of the model, which differs from SEOBNRv5HM. Tidal effects make the binary merge earlier, at a lower frequency:

```{code-cell} ipython3
t_bh, modes_bh = generate_modes_opt(
    q,
    chi_1,
    chi_2,
    omega_start,
    approximant="SEOBNRv5THM",
)
print(f"Duration with tides: {t[-1] - t[0]:.0f} M, without tides: {t_bh[-1] - t_bh[0]:.0f} M")
```

```{code-cell} ipython3
plt.figure()
for time, h, label in [(t, modes["2,2"], "BNS"), (t_bh, modes_bh["2,2"], "black-hole limit")]:
    omega22 = np.gradient(-np.unwrap(np.angle(h)), time)  # GW angular frequency
    plt.plot(time, omega22, label=label)
plt.xlabel("Time (M)")
plt.ylabel(r"$M \omega_{22}$")
plt.xlim(-2000, 100)
plt.ylim(0, 0.3)
plt.legend()
plt.grid(True)
```

## Customising the default mode

+++

### Mode array

+++

The model provides the modes (2,2), (2,1), (3,3), (3,2), (4,4), (4,3) and (5,5). They are selected with a special argument of the settings dictionary, as follows. The (2,2) mode must always be included.

```{code-cell} ipython3
settings = dict(
    # Specify which modes are to be returned
    return_modes=[(2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3), (5, 5)],
)
# See the pyseobnr/generate_waveform.py file for a description of more settings

t_new, modes_new = generate_modes_opt(
    q,
    chi_1,
    chi_2,
    omega_start,
    lambda2Tidal1=lambda2Tidal1,
    lambda2Tidal2=lambda2Tidal2,
    approximant="SEOBNRv5THM",
    settings=settings,
)
```

```{code-cell} ipython3
modes_new.keys()
```

```{code-cell} ipython3
plt.figure()
for mode in modes_new.keys():
    plt.semilogy(t_new, np.abs(modes_new[mode]), label=mode)
plt.xlabel("Time (M)")
plt.ylabel(r"$|h_{\ell m}|$")
plt.xlim(-500, 100)
plt.ylim(1e-5, 1)
plt.legend(loc=3)
plt.grid(True)
```

### Matter parameters

+++

Apart from the quadrupolar tidal deformabilities, the matter parameters of the stars are computed by default from quasi-universal relations, which hold approximately for all equations of state (see `pyseobnr.eob.utils.universal_relations`). All of them are dimensionless and normalized by the mass of the respective star:

* `lambda3Tidal{1,2}`: octupolar tidal deformability $\Lambda_3 = \frac{2}{15} k_3 / C^7$,
* `omega02Tidal{1,2}`, `omega03Tidal{1,2}`: angular frequencies $m_i \omega_{0\ell}$ of the quadrupolar and octupolar f-modes of the non-rotating star,
* `spinshiftomega02Tidal{1,2}`, `spinshiftomega03Tidal{1,2}`: spin-induced shifts of these frequencies (the resonances are at the sum of the frequency and its shift),
* `CES2{1,2}`, `CBS3{1,2}`, `CES4{1,2}`: spin-induced quadrupole, octupole and hexadecapole coefficients (1 for a black hole).

For the primary star of the binary above, the relations give

```{code-cell} ipython3
from pyseobnr.eob.utils import universal_relations as ur

lambda3 = ur.UniversalRelationlambda3TidalVSlambda2Tidal(lambda2Tidal1)
omega02 = ur.UniversalRelationomega02TidalVSlambda2Tidal(lambda2Tidal1)
omega03 = ur.UniversalRelationomega03TidalVSlambda3Tidal(lambda3)
CES2 = ur.UniversalRelationQuadMonVSlambda2Tidal(lambda2Tidal1)

print(f"lambda3Tidal1 = {lambda3:.1f}")
print(f"omega02Tidal1 = {omega02:.4f}")
print(f"spinshiftomega02Tidal1 = {ur.UniversalRelationSpinShiftomega02VSlambda2Tidal(lambda2Tidal1, chi_1, omega02):.5f}")
print(f"omega03Tidal1 = {omega03:.4f}")
print(f"spinshiftomega03Tidal1 = {ur.UniversalRelationSpinShiftomega03VSlambda2Tidal(lambda2Tidal1, chi_1, omega03):.5f}")
print(f"CES21 = {CES2:.3f}")
print(f"CBS31 = {ur.UniversalRelationSpinInducedOctupoleVSSpinInducedQuadrupole(CES2):.3f}")
print(f"CES41 = {ur.UniversalRelationSpinInducedHexadecapoleVSSpinInducedQuadrupole(CES2):.3f}")
```

Each of these parameters can be given explicitly in the settings dictionary, which overrides the quasi-universal relation. For instance, setting the f-mode frequencies and their spin-induced shifts to zero switches off the dynamical tides, leaving only adiabatic tides. The settings `spinshift=False` and `spinmultipoles=False` switch off the spin-induced shifts of the f-mode frequencies and the spin-induced multipoles of the stars.

A body with vanishing `lambda2Tidal` is treated as a black hole: no quasi-universal relation is used for it, and the parameters that are not given take their black-hole values.

```{code-cell} ipython3
settings = dict(
    omega02Tidal1=0.0,
    omega02Tidal2=0.0,
    spinshiftomega02Tidal1=0.0,
    spinshiftomega02Tidal2=0.0,
    omega03Tidal1=0.0,
    omega03Tidal2=0.0,
    spinshiftomega03Tidal1=0.0,
    spinshiftomega03Tidal2=0.0,
)

t_ad, modes_ad = generate_modes_opt(
    q,
    chi_1,
    chi_2,
    omega_start,
    lambda2Tidal1=lambda2Tidal1,
    lambda2Tidal2=lambda2Tidal2,
    approximant="SEOBNRv5THM",
    settings=settings,
)
print(f"Duration with dynamical tides: {t[-1] - t[0]:.0f} M, with adiabatic tides: {t_ad[-1] - t_ad[0]:.0f} M")
```

## Expert mode
In this mode we also get an `SEOBNRv5THM` object back which contains more information than just the waveform modes.

```{code-cell} ipython3
t, modes, model = generate_modes_opt(
    q,
    chi_1,
    chi_2,
    omega_start,
    lambda2Tidal1=lambda2Tidal1,
    lambda2Tidal2=lambda2Tidal2,
    approximant="SEOBNRv5THM",
    debug=True,
)
```

```{code-cell} ipython3
model
```

The model object does of course contain the waveform mode information:

```{code-cell} ipython3
plt.figure()
plt.plot(model.t, model.waveform_modes["2,2"].real)
plt.xlabel("Time (M)")
plt.ylabel(r"$\Re[h_{22}]$")
plt.grid(True)
```

One also has access to the dynamics, stored as $(t, r, \phi, p_{r_*}, p_{\phi}, H, \Omega, \Omega_{\rm circ})$, where

* $t$: time
* $r$: relative separation
* $\phi$: azimuthal orbital angle
* $p_{r_*}$: tortoise radial momentum
* $p_\phi$: angular momentum
* $H$: EOB Hamiltonian
* $\Omega$: orbital frequency
* $\Omega_{\rm circ}$: orbital frequency of a circular orbit at the same $r$ and $p_\phi$

```{code-cell} ipython3
t_dyn, r, phi, pr, pphi, H, Omega, Omega_circ = model.dynamics.T
```

```{code-cell} ipython3
plt.figure()
plt.plot(t_dyn, r)
plt.xlabel("Time (M)")
plt.ylabel(r"$r$ (M)")
plt.grid(True)
```

Other information is provided too, for example the tidal coupling constant $\kappa_2^T$, the NR-calibrated time from the reference point of the dynamics to the merger, and the coefficients of the non-quasi-circular correction, of which SEOBNRv5THM uses only the amplitude coefficient `a1` of the (2,2) mode:

```{code-cell} ipython3
print(f"kappa2T = {model.kappaT:.1f}")
print(f"NR_deltaT = {model.NR_deltaT:.1f} M")
model.nqc_coeffs
```

## A note on conventions
The internal `SEOBNRv5THM` generator uses the same conventions as in the `SEOBNRv5HM` model.

+++

## Generate modes and polarizations in physical units with LAL conventions

The GenerateWaveform() class accepts a dictionary of parameters (example below) and from it, one can recover the gravitational modes dictionary with the right convention and physical scaling, the time-domain polarizations and the Fourier-domain polarizations. The matter parameters other than `lambda2Tidal1` and `lambda2Tidal2` can be given in the same dictionary, with the names used above.

```{code-cell} ipython3
# start with the usual parameter definitions

m1 = 1.4
m2 = 1.3
s1z = 0.05
s2z = -0.03

deltaT = 1.0 / 4096.0
f_min = 20.0
f_max = 2048.0

distance = 100.0
inclination = np.pi / 3.0
approximant = "SEOBNRv5THM"

params_dict = {
    "mass1": m1,
    "mass2": m2,
    "spin1z": s1z,
    "spin2z": s2z,
    "lambda2Tidal1": 500.0,
    "lambda2Tidal2": 800.0,
    "deltaT": deltaT,
    "f22_start": f_min,
    "f_max": f_max,
    "distance": distance,
    "inclination": inclination,
    "mode_array": [(2, 2), (2, 1), (3, 3), (4, 4)],  # Specify which modes are to be returned
    "approximant": approximant,
}
```

```{code-cell} ipython3
wfm_gen = GenerateWaveform(params_dict)  # We call the generator with the parameters
```

```{code-cell} ipython3
# Generate mode dictionary
times, hlm = wfm_gen.generate_td_modes()

plt.figure()
plt.plot(times, hlm[(2, 2)].real)
plt.xlabel("Time (seconds)")
plt.ylabel(r"$\Re[h_{22}]$")
plt.xlim(-0.05, 0.005)
plt.grid(True)
plt.show()

plt.figure()
plt.plot(times, hlm[(3, 3)].imag)
plt.xlabel("Time (seconds)")
plt.ylabel(r"$\Im[h_{33}]$")
plt.xlim(-0.05, 0.005)
plt.grid(True)
plt.show()
```

```{code-cell} ipython3
# Generate time-domain polarizations - As LAL REAL8TimeSeries
hp, hc = wfm_gen.generate_td_polarizations()

times = hp.deltaT * np.arange(hp.data.length) + float(hp.epoch)

plt.figure()
plt.plot(times, hp.data.data, label=r"$h_+$")
plt.plot(times, hc.data.data, label=r"$h_{\times}$")
plt.xlabel("Time (seconds)")
plt.xlim(-0.05, 0.005)
plt.legend()
plt.grid(True)
plt.show()
```

The Fourier-domain polarizations can be computed in two ways: by a Fourier transform of the time-domain waveform (`generate_fd_polarizations`), or with the frequency-domain version of the model (`generate_fd_polarizations_stationary_phase_approximation`), which evaluates the inspiral of each mode with the stationary phase approximation and Fourier transforms only the late inspiral and the merger. The latter is much faster for long signals, such as those of binary neutron stars.

```{code-cell} ipython3
# Generate Fourier-domain polarizations - As LAL COMPLEX16FrequencySeries

hpf, hcf = wfm_gen.generate_fd_polarizations()

freqs = hpf.deltaF * np.arange(hpf.data.length)

# Frequency-domain version: stationary phase approximation + FFT.
# Returns the polarizations and the frequencies

hpf_spa, hcf_spa, freqs_spa = wfm_gen.generate_fd_polarizations_stationary_phase_approximation()

plt.figure()
plt.plot(freqs, np.abs(hpf.data.data), label=r"$\tilde{h}_+$, FFT")
plt.plot(freqs_spa, np.abs(hpf_spa.data.data), "--", label=r"$\tilde{h}_+$, SPA + FFT")
plt.xlabel("f (Hz)")
plt.legend()
plt.xscale("log")
plt.yscale("log")
plt.xlim(f_min, f_max)
plt.grid(True)
plt.show()
```

## Other interfaces

For parameter estimation with `bilby`, `pyseobnr.plugins.bilby_plugin.SEOBNRv5_binary_neutron_star` provides a frequency-domain source model based on SEOBNRv5THM. In this version, SEOBNRv5THM is not available through the `gwsignal` and `pyCBC` plugins.
