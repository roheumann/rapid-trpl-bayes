"""
make_neff_inference_configs.py — inference config with every curve's sigma divided by the square root of its effective
number of independent points (Eq. 24 with sigma_c -> sigma_c / sqrt(N_eff,c)), Robin 2026-11-27
====================================================================================================================
The N_eff of the measured residual correlation (standard ACF, Geyer's initial positive sequence) replaces the
curve-level limit N_eff = 1 in both terms:
  tr-PL  N_eff = "combined" component (measured + 1D-0D + surrogate), uncentred ACF
                 <neff dir>/neff_summary.csv of scripts/residual_correlation_neff.py
  ss-PL  N_eff = posterior pooled ACF, uncentred (lowest of the data-based estimates)
                 <dir>/neff_sspl_posterior.csv of scripts/sspl_neff_posterior.py
or given directly (--neff-trpl / --neff-sspl).

The base config must use sigma_rule "model_plus_nn".  trpl.sigma (sigma_model) and sigma_nn are both divided by
sqrt(N_eff,tr), so main.ipynb's sqrt(sigma^2 + sigma_nn^2) is sigma_trPL / sqrt(N_eff,tr); sspl.sigma is divided by
sqrt(N_eff,ss).  sigma_nn is taken from trpl.sigma_nn, else sigma_model_info.sigma_nn, else the network's whole-curve
test error (inference.cylinder.nn_test_mse_log10, as main.ipynb).  Unscaled values and the N_eff sources are kept in
n_eff_info; output folder <base output_dir>_neff (same run name).

    python scripts/make_neff_inference_configs.py configs/2trap_85-15_film_inference.json --film 85-15 \
        --neff-trpl-csv <neff dir>/neff_summary.csv --neff-sspl-csv <neff dir>/sspl_posterior/neff_sspl_posterior.csv
    python scripts/make_neff_inference_configs.py configs/2trap_85-15_film_inference.json --neff-trpl 1.82 --neff-sspl 4.11

Writes <config>_neff.json next to the base config (or --out).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def neff_from_csv(trpl_csv, sspl_csv, film: str):
    t_tr = pd.read_csv(trpl_csv)
    t_ss = pd.read_csv(sspl_csv)
    n_tr = float(t_tr[(t_tr.film == film) & (t_tr.component == "combined") & (t_tr.acf == "uncentred")].N_eff.iloc[0])
    n_ss = float(t_ss[(t_ss.film == film) & (t_ss.source == "posterior (pooled ACF)")
                      & (t_ss.acf == "uncentred")].N_eff.iloc[0])
    return n_tr, n_ss


def sigma_nn_of(c: dict) -> float:
    if c["trpl"].get("sigma_nn") is not None:
        return float(c["trpl"]["sigma_nn"])
    smi = c.get("sigma_model_info") or {}
    if smi.get("sigma_nn") is not None:
        return float(smi["sigma_nn"])
    from inference.cylinder import nn_test_mse_log10
    nn_dir = Path(c["nn"]["dir"])
    return float(np.sqrt(nn_test_mse_log10(nn_dir if nn_dir.is_absolute() else ROOT / nn_dir)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("config", help="base inference config (sigma_rule model_plus_nn)")
    ap.add_argument("--film", default=None, help="film label in the N_eff tables (e.g. 85-15, 77-23)")
    ap.add_argument("--neff-trpl-csv", default=None, help="neff_summary.csv of scripts/residual_correlation_neff.py")
    ap.add_argument("--neff-sspl-csv", default=None, help="neff_sspl_posterior.csv of scripts/sspl_neff_posterior.py")
    ap.add_argument("--neff-trpl", type=float, default=None, help="N_eff of the tr-PL term (instead of the CSV)")
    ap.add_argument("--neff-sspl", type=float, default=None, help="N_eff of the ss-PL term (instead of the CSV)")
    ap.add_argument("--out", default=None, help="output config (default <config>_neff.json)")
    a = ap.parse_args()

    src = Path(a.config)
    c = json.loads(src.read_text())
    if c.get("sigma_rule") != "model_plus_nn":
        raise SystemExit(f"{src}: sigma_rule must be 'model_plus_nn'")
    if a.neff_trpl is not None and a.neff_sspl is not None:
        n_tr, n_ss = a.neff_trpl, a.neff_sspl
        src_tr = src_ss = "given on the command line"
    elif a.neff_trpl_csv and a.neff_sspl_csv and a.film:
        n_tr, n_ss = neff_from_csv(a.neff_trpl_csv, a.neff_sspl_csv, a.film)
        src_tr = f"{a.neff_trpl_csv}: combined, uncentred (standard ACF)"
        src_ss = f"{a.neff_sspl_csv}: posterior (pooled ACF), uncentred — lowest data-based estimate"
    else:
        raise SystemExit("give --neff-trpl and --neff-sspl, or --film with --neff-trpl-csv and --neff-sspl-csv")

    s_model, s_nn, s_ss = float(c["trpl"]["sigma"]), sigma_nn_of(c), float(c["sspl"]["sigma"])
    f_tr, f_ss = 1.0 / math.sqrt(n_tr), 1.0 / math.sqrt(n_ss)
    c["trpl"]["sigma"] = s_model * f_tr
    c["trpl"]["sigma_nn"] = s_nn * f_tr
    c["trpl"]["sigma_nn_source"] = f"network test error {s_nn:.6g} / sqrt(N_eff,tr {n_tr:.5g})"
    c["trpl"]["sigma_source"] = f"sigma_model {s_model:.6g} / sqrt(N_eff,tr {n_tr:.5g}) (make_neff_inference_configs.py)"
    c["sspl"]["sigma"] = s_ss * f_ss
    c["sspl"]["sigma_info"] = f"{s_ss:.6g} eV / sqrt(N_eff,ss {n_ss:.5g}); unscaled: " + c["sspl"].get("sigma_info", "")
    c["output_dir"] = c["output_dir"].rstrip("/") + "_neff"
    c["n_eff_info"] = {
        "rule": "Eq. 24 with sigma_c -> sigma_c / sqrt(N_eff,c): -N_eff,c MSE_c / (2 sigma_c^2) per curve",
        "n_eff_trpl": n_tr, "n_eff_sspl": n_ss, "n_eff_trpl_source": src_tr, "n_eff_sspl_source": src_ss,
        "sigma_model_unscaled": s_model, "sigma_nn_unscaled": s_nn,
        "sigma_trpl_unscaled": math.hypot(s_model, s_nn), "sigma_sspl_unscaled": s_ss,
        "sigma_trpl": math.hypot(s_model, s_nn) * f_tr, "sigma_sspl": s_ss * f_ss,
        "base_config": str(src)}
    if isinstance(c.get("sigma_model_info"), dict):
        c["sigma_model_info"]["sigma_trpl_neff"] = c["n_eff_info"]["sigma_trpl"]
    out = Path(a.out) if a.out else src.with_name(src.stem + "_neff.json")
    out.write_text(json.dumps(c, indent=2))
    print(f"N_eff tr {n_tr:.4f}, ss {n_ss:.4f} -> sigma_trPL {c['n_eff_info']['sigma_trpl']:.5f} dec, "
          f"sigma_ssPL {1e3 * c['n_eff_info']['sigma_sspl']:.4f} meV -> {out} (output {c['output_dir']})")


if __name__ == "__main__":
    main()
