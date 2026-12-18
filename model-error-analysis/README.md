# model-error-analysis/

σ_model: the error of the 0D rate equations (`network-training/trpl_module.py`) relative to a drift-diffusion model
with the Beer–Lambert excitation profile. In the inference configs, σ_trPL = √(σ_model² + σ_nn²).

σ_model = RMSE of log10 τ_diff between the drift-diffusion model and the 0D rate equations, evaluated at a best fit,
on the measured QFLS points and with the QFLS calibration of the data (μ = 1 cm²/Vs).

| file | content |
|---|---|
| `dd_model.py` | drift-diffusion tr-PL model: Python port of the MATLAB model `pdex1_sproul_Chris_frequency.m` (slab, no Poisson equation) |
| `sigma_model.py` | σ_model at a best fit (`--best-fit <run>/6_best_fit.json`, `--alpha` [1/cm], `--wavelength-nm`, `--dd-only`, `--pl-alpha-file`); also writes the DD and 0D curves |
| `alpha_spectrum.py` | α(E) from the measured absorptance (`data/85-15_film/absorptance.dat`), with and without reflection correction |
| `pl_alpha_table.py` | α(E) table of a film over the full range of its absorptance file (reflection-corrected), for the PL emission weighting of `dd_model.py` (`sigma_model.py --pl-alpha-file`) and α at the excitation wavelength |
| `validate_dd_1trap.py` | validation of `dd_model.py`: 0D limit and the MATLAB results in `simulation_results-*/` |
| `pdex1_sproul_Chris_frequency.m` | MATLAB drift-diffusion model (reference) |
| `homoskedastic_sigma_derivative_alpha.m`, `derivative_analysis_output/`, `alpha_vs_E_SSPL.dat` | the σ_model estimate of the original submission (five scenarios, α = 1e4–1e6 /cm), for comparison |
| `simulation_results-*/` | MATLAB drift-diffusion curves of the five scenarios at five α |

Values used in the publication:

| film | best fit | α | σ_model |
|---|---|---|---|
| 85:15 | `configs/2trap_85-15_film_fit.json` | 7.838e4 /cm at 512 nm (reflection-corrected, from `data/85-15_film/absorptance.dat`) | 0.215 dec (α/2: 0.090, 2α: 0.408) |
| 77:23 | `configs/2trap_77-23_film_fit.json` | 3.846e4 /cm at 514 nm (reflection-corrected, from `data/77-23_film/absorptance.dat`) | 0.209 dec (α/2: 0.085, 2α: 0.389) |

Both with the PL emission weighting over the film's own α(E) (`--pl-alpha-file data/<film>/alpha_vs_E.dat`, made by
`pl_alpha_table.py`).

```bash
python model-error-analysis/pl_alpha_table.py --absorptance data/77-23_film/absorptance.dat --d-nm 1000 --wavelength-nm 514 \
    --name 77-23 --out results/2trap_77-23_film/alpha        # = data/77-23_film/alpha_vs_E.dat
python model-error-analysis/sigma_model.py --best-fit results/2trap_77-23_film/2trap_77-23_film_fit_joint/6_best_fit.json \
    --dd-only --alpha 38458.84 --wavelength-nm 514 --pl-alpha-file data/77-23_film/alpha_vs_E.dat \
    --out results/2trap_77-23_film/sigma_model
```
