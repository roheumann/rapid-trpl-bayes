# data/

| file | content | used by |
|---|---|---|
| `85-15_film/trpl_transient.csv` | tr-PL transient of the 85:15 film: time [ns], normalised PL (no header; 90 points) | `configs/1trap_85-15_film_fit.json`, `configs/2trap_85-15_film_*.json` |
| `85-15_film/sspl_suns_qfls.dat` | ss-PL of the 85:15 film: intensity [suns] vs QFLS [eV] (tab separated, header + unit row) | same configs |
| `85-15_film/absorptance.dat` | absorptance spectrum of the 85:15 film, extended to low energies with the ss-PL spectrum: photon energy [eV], absorptance (as measured, incl. reflection; comma separated) | `model-error-analysis/sigma_model.py`, `alpha_spectrum.py`, `pl_alpha_table.py` |
| `85-15_film/alpha_vs_E.dat` | α(E) = −ln(1 − A/A_max)/d of the 85:15 film [cm⁻¹] over the full range of the absorptance (made by `model-error-analysis/pl_alpha_table.py`, d = 450 nm) | `sigma_model.py --pl-alpha-file` (PL emission weighting of the drift-diffusion model) |
| `77-23_film/trpl_transient.dat` | tr-PL transient of the PI-treated 77:23 film: time [ns], normalised PL (tab separated, no header; 65 points) | `configs/2trap_77-23_film_*.json` |
| `77-23_film/sspl_suns_plqy.dat` | measured ss-PL of the 77:23 film: intensity [suns] vs PLQY [%] (15 points) | source of `sspl_suns_qfls.dat` |
| `77-23_film/sspl_suns_qfls.dat` | ss-PL of the 77:23 film: intensity [suns] vs QFLS [eV] (tab separated, header + unit row), QFLS = Voc,rad + kT ln(suns) + kT ln(PLQY) with Voc,rad = 1.34358 V and kT = 25.852 meV | same configs |
| `77-23_film/absorptance.dat` | absorptance spectrum of the 77:23 film, extended with the ss-PL spectrum: photon energy [eV], absorptance (as measured; comma separated) | `pl_alpha_table.py` |
| `77-23_film/alpha_vs_E.dat` | α(E) of the 77:23 film [cm⁻¹] (`pl_alpha_table.py`, d = 1000 nm) | `sigma_model.py --pl-alpha-file` |
| `synthetic_1trap/` | synthetic 1-trap case, made by `scripts/make_synthetic_1trap_85-15.py` from the 1-trap fit of the 85:15 film (table below) | `configs/1trap_synthetic_inference.json` |
| `AM15G.dat` | AM1.5G photon flux: energy [eV], flux [photons cm⁻² s⁻¹ eV⁻¹] (generation rate at 1 sun) | `inference/data.py` |

Film parameters (set in the configs):

- 85:15 — E_g = 1.625 eV, d = 450 nm, excitation at 512 nm, absorbed n_pulse = 1.24e17 cm⁻³ (incident photons/d = 1.6e17 cm⁻³,
  A(512 nm) = 0.764), α(512 nm) = 7.838e4 cm⁻¹ (reflection-corrected), Voc,rad = 1.333 V, k_rad,ext = 4.793e-11 cm³/s.
  The 1-trap cases (`configs/1trap_85-15_film_fit.json` and the synthetic case built from it) use E_g = 1.63 eV and
  n_pulse = 1.130e17 cm⁻³ (1.6e17 × A(630 nm)); the synthetic case is self-consistent with these values.
- 77:23 — E_g = 1.67 eV, d = 1000 nm, absorbed n_pulse = 8.838e16 cm⁻³ (4.46 µJ/cm² at 514 nm, A = 0.766),
  α(514 nm) = 3.846e4 cm⁻¹ (reflection-corrected). The film sits on glass and emits through both faces (factor 2 in the
  external radiative coefficient; Kirchartz et al., Adv. Energy Mater. 10, 1904134 (2020), Eq. 17): k_rad,ext =
  2 × 3.3581e-11 = 6.7162e-11 cm³/s and Voc,rad = 1.3615 V − kT ln 2 = 1.34358 V. 1.3615 V is the radiative limit of the
  front face from the absorptance with an Urbach tail (E_U = 14 meV).

## `synthetic_1trap/`

Ground truth = the rate-equation-refined joint 1-trap fit of the 85:15 film (`configs/1trap_85-15_film_fit.json`):
E_t = 1.4650 eV, N_t = 5.736e16 cm⁻³, τ_n = 4.973e-9 s, τ_p = 7.765e-8 s, k_rad = 4.793e-11 cm³/s, E_g = 1.63 eV,
n_pulse = 1.130e17 cm⁻³. The data are noise-free.

| file | content |
|---|---|
| `synthetic_trpl_qfls_tau.csv` | τ_diff [s] vs QFLS [eV] at the 90 measured QFLS points (rate equations) |
| `synthetic_sspl_suns_qfls.csv` | QFLS [eV] and PLQY at the 10 measured ss-PL intensities (exact steady-state model) |
| `true_parameters.json`, `true_parameters.dat` | the ground truth |
| `ode_full_simulation.csv` | full rate-equation transient of the truth (time, PL, QFLS, τ_diff, densities, rates) |
| `synthetic_sspl_carriers_truth_*.csv` | steady-state carrier densities of the truth (at the data points and as a curve) |
| `figures/synthetic_data.png` | plot of the data |
