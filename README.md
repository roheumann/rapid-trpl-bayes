# rapid-trpl-bayes — trap parameters from photoluminescence with a neural-network surrogate

Code, data and trained networks of the publication

> R. Heumann, T. Rudolph, G. Huang, T. Kirchartz, C. Dreessen,
> *Rapid Parameter Estimation from Photoluminescence Decays of Halide Perovskite Thin Films* (2026),
> [arXiv:2609.18438](https://doi.org/10.48550/arXiv.2609.18438).

The pipeline extracts Shockley–Read–Hall trap parameters (N_t, E_t, τ_n, τ_p for one or two traps) from a
time-resolved photoluminescence (tr-PL) decay and, optionally, steady-state PL (ss-PL) data. A neural network replaces
the rate-equation (ODE) solver for the tr-PL curve τ_diff(QFLS). With it, the best fit and the full Bayesian posterior
take seconds instead of hours.

| | Location |
|---|---|
| **Publication** | <https://doi.org/10.48550/arXiv.2609.18438> |
| **Source code (current version)** | <https://github.com/roheumann/rapid-trpl-bayes> |
| **Archived snapshot, full training data** | [`10.26165/JUELICH-DATA/2IEHBF`](https://doi.org/10.26165/JUELICH-DATA/2IEHBF) (Jülich DATA) |

---

## Repository structure

```
main.ipynb            1. data -> preprocessing -> physics-informed start point -> fit (CMA-ES on the network,
                         refined with curve_fit on the rate equations)
smc.ipynb             2. posterior: tempered sequential Monte Carlo (credible intervals, log Z, corner HDF5)
ppc.ipynb             3. posterior predictive checks (network and rate equations)
ode_inference.ipynb   4. the same inference with the rate equations instead of the network (speed-up, NN vs ODE)

configs/              one JSON file per analysis of the publication (table below)
data/                 measured tr-PL and ss-PL data of the two films, synthetic 1-trap data, AM1.5G spectrum
networks/             the two trained networks (1 trap, 2 traps)
inference/            the inference package (likelihood, prior, surrogate, samplers, ...) — see inference/README.md
preprocessing/        tr-PL preprocessing (trim, spline, τ_diff vs QFLS) and the physics-informed start-point estimator
scripts/              command-line helpers: notebook runner, SBC, sliced corner, corner figures, tables, timing
model-error-analysis/ drift-diffusion model and σ_model (model error of the 0D rate equations)
network-training/     simulation of the training data and training of the networks (incl. the rate-equation solver)
tests/                unit tests (python -m pytest tests -q)
results/              output of the notebooks and scripts (one folder per run)
```

All paths in the configs are relative to the repository root. Run the notebooks and scripts from there.

---

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, TensorFlow 2.21 (Keras 3.13), TensorFlow Probability 0.25 (+ tf_keras), emcee 3.1.6, ArviZ 1.3,
pycma 4.4, numba (rate equations), torch + splinetorch (spline preprocessing). A GPU is optional. Without one,
TensorFlow runs on the CPU.

---

## The analyses of the publication

| config | case |
|---|---|
| `configs/1trap_85-15_film_fit.json` | 85:15 film, 1-trap joint fit. Its best fit is the ground truth of the synthetic case |
| `configs/1trap_synthetic_inference.json` | synthetic 1-trap case (noise-free data in `data/synthetic_1trap/`): fit + posterior in the modes `trpl`, `sspl`, `joint` |
| `configs/2trap_85-15_film_fit.json` | 85:15 film, 2 traps, joint fit (reported best fit; σ_trPL = instrument noise of a GaAs reference) |
| `configs/2trap_85-15_film_inference_neff.json` | **85:15 film, 2 traps, joint posterior (main result)**: N_eff likelihood, σ_trPL = 0.249/√1.82 = 0.185 dec, σ_ssPL = 2.02/√4.11 = 0.997 meV |
| `configs/2trap_85-15_film_inference.json` | 85:15 film, the same posterior at the curve level (N_eff = 1, σ_trPL = √(σ_model² + σ_nn²) = 0.249 dec, σ_ssPL = 2.02 meV); conservative comparison, input of the N_eff estimate |
| `configs/2trap_77-23_film_fit.json` | 77:23 film (PI-treated), 2 traps, joint fit (reported best fit) |
| `configs/2trap_77-23_film_inference_neff.json` | **77:23 film, 2 traps, joint posterior (main result)**: σ_trPL = 0.244/√2.74 = 0.147 dec, σ_ssPL = 2.02/√4.08 = 1.000 meV |
| `configs/2trap_77-23_film_inference.json` | 77:23 film at the curve level (N_eff = 1, σ_trPL = 0.244 dec, σ_ssPL = 2.02 meV) |

Each config holds the film parameters (E_g, thickness, absorbed excitation density n_pulse, fixed k_rad, Voc,rad),
the network, the prior bounds, the data files, the σ of both data sets and the settings of every step. The
`_comment` field of each config says how its values were obtained.

Film parameters of the 2-trap analyses (details in `data/README.md`):

| | 85:15 film | 77:23 film |
|---|---|---|
| E_g, thickness | 1.625 eV, 450 nm | 1.67 eV, 1000 nm |
| excitation, absorbed n_pulse | 512 nm, 1.24e17 cm⁻³ | 514 nm (4.46 µJ/cm²), 8.838e16 cm⁻³ |
| α at the laser (reflection-corrected) | 7.838e4 cm⁻¹ | 3.846e4 cm⁻¹ |
| k_rad,ext (fixed), Voc,rad | 4.793e-11 cm³/s, 1.333 V | 6.716e-11 cm³/s, 1.3436 V (emission from both faces) |
| σ_model (drift-diffusion vs 0D), σ_nn | 0.215 dec, 0.125 dec | 0.209 dec, 0.125 dec |
| N_eff tr-PL / ss-PL | 1.82 / 4.11 | 2.74 / 4.08 |

### Likelihood

log L = Σ_d [−MSE_d / (2σ_d²) − log(σ_d √(2π))], where d is the tr-PL and/or the ss-PL curve. σ is the error of the
**whole curve** (each curve counts as one observation). For the inference runs, `sigma_rule: model_plus_nn` gives
σ_trPL = √(σ_model² + σ_nn²). σ_nn is the test error of the network, and σ_model is the RMSE between the drift-diffusion
model and the 0D rate equations at the best fit (`model-error-analysis/`). The prior is uniform on the training box of
the network, with E_t,1 < E_t,2 and the bounds of `prior.bounds_override`.

The main inference of the measured films (`*_inference_neff.json`) counts each curve as N_eff independent points instead of
one: σ_d → σ_d/√N_eff,d, i.e. log L = Σ_d [−N_eff,d MSE_d / (2σ_d²) − log(σ_d/√N_eff,d) − ½ log 2π]. N_eff follows from the
autocorrelation of the residuals along the QFLS axis (standard ACF, Geyer's initial positive sequence): for tr-PL from the
sum of the measured residual, the drift-diffusion − 0D difference and the network − rate-equation difference
(`scripts/residual_correlation_neff.py`), for ss-PL from the residual over the posterior of the curve-level run
(`scripts/sspl_neff_posterior.py`). The 1-trap synthetic case stays at the curve level.

---

## How to run

Interactively: open `main.ipynb`, set `CONFIG_PATH` and `MODE` in Section 0, and run all cells. Then open `smc.ipynb`
(and `ppc.ipynb`) with `RUN_IN` = the run folder that `main.ipynb` wrote.

Headless, `scripts/run_notebook.py NOTEBOOK OUT [KEY=VALUE ...]` executes a notebook with the given settings. These are
the commands of the publication's runs (`QUICK=True` gives a fast smoke test; drop `CUDA_DEVICE` without a GPU):

**1. Fit and posterior of a measured film** (example: 77:23 film; the 85:15 film works the same with
`2trap_85-15_film_*`, `results/2trap_85-15_film*/2trap_85-15_film_*` and the values of the table below)

```bash
F=results/2trap_77-23_film; FN=results/2trap_77-23_film_neff
FIT=$F/2trap_77-23_film_fit_joint; RB=$F/2trap_77-23_film_joint; RN=$FN/2trap_77-23_film_joint

# reported best fit (σ_trPL = GaAs instrument noise) and its raw tr-PL points
python scripts/run_notebook.py main.ipynb $F/main_fit.ipynb \
    'CONFIG_PATH="configs/2trap_77-23_film_fit.json"' 'MODE="joint"' 'NO_TIMING=True'
python scripts/raw_trpl_points.py $FIT

# σ_model at that best fit (drift-diffusion vs rate equations); the value is already in the inference configs
python model-error-analysis/sigma_model.py --best-fit $FIT/6_best_fit.json --dd-only --alpha 38458.84 --wavelength-nm 514 \
    --pl-alpha-file data/77-23_film/alpha_vs_E.dat --out $F/sigma_model

# curve-level posterior (N_eff = 1): fit at the inference σ, tempered SMC
python scripts/run_notebook.py main.ipynb $F/main.ipynb \
    'CONFIG_PATH="configs/2trap_77-23_film_inference.json"' 'MODE="joint"' 'NO_TIMING=True'
python scripts/run_notebook.py smc.ipynb $RB/smc.ipynb "RUN_IN=\"$RB\"" 'TIMING_CONFIG=None' 'SMC_REPEATS=1' \
    'NUTS_REFERENCE=None' 'RUN_AMIS=False' 'RUN_CYL_IS=False' 'OUT_TAG="smc"'

# N_eff of both terms (the values are already in configs/2trap_77-23_film_inference_neff.json; --out writes a copy)
python scripts/residual_correlation_neff.py --out $F/neff --n-surrogate 5000 \
    --film "77-23:$FIT:$RB:$F/sigma_model/dd_vs_0d_best_fit_data_points.csv:$FIT/trpl_raw_points.csv"
python scripts/sspl_neff_posterior.py --film "77-23:$FIT:$RB" --out $F/neff/sspl_posterior --n-draws 4000
python scripts/make_neff_inference_configs.py configs/2trap_77-23_film_inference.json --film 77-23 \
    --neff-trpl-csv $F/neff/neff_summary.csv --neff-sspl-csv $F/neff/sspl_posterior/neff_sspl_posterior.csv \
    --out $F/neff/2trap_77-23_film_inference_neff.json

# main posterior (N_eff likelihood): fit, tempered SMC with the larger population it needs, PPC, log Z, intervals
python scripts/run_notebook.py main.ipynb $FN/main.ipynb \
    'CONFIG_PATH="configs/2trap_77-23_film_inference_neff.json"' 'MODE="joint"' 'NO_TIMING=True'
python scripts/run_notebook.py smc.ipynb $RN/smc.ipynb "RUN_IN=\"$RN\"" 'TIMING_CONFIG=None' 'SMC_REPEATS=1' \
    'NUTS_REFERENCE=None' 'RUN_AMIS=False' 'RUN_CYL_IS=False' 'OUT_TAG="smc"' \
    'SMC=dict(n_particles=131072, n_islands=4, ess_target=0.7, target_accept=0.25, p_move=0.99, min_mh=20, max_mh=200)'
python scripts/run_notebook.py ppc.ipynb $RN/ppc.ipynb "RUN_IN=\"$RN\"" 'SMC_DIR="smc"' 'N_DRAWS=2000' 'N_ODE=300'
python scripts/collect_log_evidence.py $RN --out $FN/log_evidence_summary.csv

# corner figure: posterior (SMC, GetDist densities) + slices through the reported best fit at the N_eff σ + prior marginals
python scripts/paper_slices.py $FIT --mode joint --n 100 --repeats 1 --sigma-trpl 0.14730 --sigma-sspl 0.0010005 \
    --out-tag slices_joint_neff --no-t8
python scripts/modes_corner.py $FN/2trap_77-23_film --modes joint --smc smc --draws 2000 --best-fit-run $FIT \
    --slice-file $FIT/slices_joint_neff/slices_joint_neff.h5 \
    --slice-panel log10_taup_1__log10_taun_1,log10_n1_2__log10_taup_2 --tau0-full --getdist --out-name corner_modes_getdist
python scripts/getdist_intervals.py $RN
python scripts/prior_marginals.py $RN --name 77-23 --out $FN/prior_marginals
python scripts/add_prior_to_corner_h5.py $RN/corner_modes_getdist/corner_modes.h5 --prior-dir $FN/prior_marginals/77-23
python scripts/render_corner_modes.py $RN/corner_modes_getdist/corner_modes.h5
```

Values of the 85:15 film for these commands: `--alpha 78377.5 --wavelength-nm 512 --pl-alpha-file data/85-15_film/alpha_vs_E.dat`,
film label `85-15`, slices at `--sigma-trpl 0.18453 --sigma-sspl 0.00099685`, corner panel `log10_n1_1__log10_taup_1`.

**2. Synthetic 1-trap case**

```bash
# ground truth: 1-trap fit of the measured 85:15 film
python scripts/run_notebook.py main.ipynb results/1trap_synthetic/main_fit.ipynb \
    'CONFIG_PATH="configs/1trap_85-15_film_fit.json"' 'MODE="joint"'
python scripts/start_point_study.py results/1trap_synthetic/1trap_85-15_film_fit_joint --n-sobol 64 --physics-seeds 16

# noise-free synthetic data from that fit (already in data/synthetic_1trap/ and configs/1trap_synthetic_inference.json;
# this command regenerates both)
python scripts/make_synthetic_1trap_85-15.py --fit-run results/1trap_synthetic/1trap_85-15_film_fit_joint \
    --out data/synthetic_1trap --config-out configs/1trap_synthetic_inference.json \
    --run-output-dir results/1trap_synthetic --base-config configs/1trap_85-15_film_fit.json

# per mode (trpl, sspl, joint): fit, sliced corner around the truth, SMC posterior, PPC, SBC
for MODE in trpl sspl joint; do
    RUN=results/1trap_synthetic/1trap_synthetic_$MODE
    python scripts/run_notebook.py main.ipynb results/1trap_synthetic/main_$MODE.ipynb \
        'CONFIG_PATH="configs/1trap_synthetic_inference.json"' "MODE=\"$MODE\""
    python scripts/paper_slices.py $RUN --center truth --n 100
    python scripts/run_notebook.py smc.ipynb $RUN/smc.ipynb "RUN_IN=\"$RUN\"" 'TIMING_CONFIG=None' \
        'NUTS_REFERENCE=None' 'RUN_AMIS=False' 'RUN_CYL_IS=False' 'OUT_TAG="smc"'
    python scripts/run_notebook.py ppc.ipynb $RUN/ppc.ipynb "RUN_IN=\"$RUN\"" 'SMC_DIR="smc"' 'N_ODE=0'
    python scripts/sbc_smc.py $RUN --n 200 --n-keep 100 --particles 2048 --islands 4 --seed 1
done

# tr-PL inference with the rate equations instead of the network (hours on 8 CPU cores), tables
python scripts/run_notebook.py ode_inference.ipynb results/1trap_synthetic/ode_inference_trpl.ipynb \
    'RUN_IN="results/1trap_synthetic/1trap_synthetic_trpl"' 'MODE="trpl"' 'RUN_ODE_EMCEE=False' 'RUN_NN_EMCEE=False'
python scripts/credible_intervals_table.py results/1trap_synthetic/1trap_synthetic --smc smc \
    --out results/1trap_synthetic/credible_intervals_1trap_synthetic
python scripts/end_to_end_timing.py results/1trap_synthetic/1trap_synthetic --out results/1trap_synthetic/end_to_end_timing
```

`scripts/README.md` lists every helper script.

---

## Trained networks

`networks/1trap/` (1 trap) and `networks/2trap/` (2 traps, with an axis head that predicts the QFLS window of every
curve) hold the Keras models, the input/output scalers and a small HDF5 file with the metadata of their training set.
Training data, architecture and accuracy are described in `networks/README.md`. The full training data are in Jülich DATA as lossless compact files (`<n>trap_training_compact.h5`);
`network-training/restore_training_data.py` turns them back into the training HDF5 files (5–7 GB each).
`network-training/` also has the code that simulated and trained the networks.

---

## Citation

```bibtex
@misc{heumann2026rapidparameterestimationphotoluminescence,
  title         = {Rapid Parameter Estimation from Photoluminescence Decays of Halide Perovskite Thin Films},
  author        = {Robin Heumann and Toby Rudolph and Gaosheng Huang and Thomas Kirchartz and Chris Dreessen},
  year          = {2026},
  eprint        = {2609.18438},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2609.18438},
}
```

A machine-readable `CITATION.cff` is included, so GitHub's "Cite this repository" button gives BibTeX and other formats.

## License

See `LICENSE`.

## Authors

Robin Heumann, Toby Rudolph, Gaosheng Huang, Thomas Kirchartz and Chris Dreessen — Forschungszentrum Jülich GmbH, 2026
