"""
sspl_neff_posterior.py — N_eff of the ss-PL residual of the joint inference itself (Robin, 2026-11-27)
======================================================================================================
scripts/residual_correlation_neff.py takes the ss-PL residual from the FIT run (fit at the instrument noise, sigma_trPL of
GaAs, so the tr-PL term outweighs the ss-PL term far more than in the inference).  The ss-PL term of the inference sees
the residual at the inference's own parameters, so here N_eff,ss is computed from
  fit run      best fit of the fit run (as in neff_summary.csv)
  best fit     best fit of the inference run (6_best_fit.json, ss-PL model of the likelihood)
  posterior    equal-weight draws of the base SMC: ACF pooled over draws (as the surrogate component) and the median of
               the per-draw N_eff (16-84 %)
with the standard ACF of Eq. S10 (uncentred and centred) and Geyer's initial positive sequence
(scripts/residual_correlation_neff.py: acf, neff_geyer).

    python scripts/sspl_neff_posterior.py --film NAME:FIT_RUN:INFERENCE_RUN ... --out <dir> [--n-draws 4000] [--gpu 0]

Writes <out>/neff_sspl_posterior.{csv,md} and <out>/sspl_residuals_posterior_<name>.npz; since 2026-11-27 also the ACF
curves for Fig. S16, <out>/autocorrelation_<name>_ss-PL_posterior.csv (lag in points; pooled posterior uncentred/centred
and the best fit), and <out>/figures/sspl_residual_correlation.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--film", action="append", required=True, help="NAME:FIT_RUN:INFERENCE_RUN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-draws", type=int, default=4000)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.chdir(ROOT)
    import h5py
    import tensorflow as tf
    import residual_correlation_neff as rc
    from inference import runs, surrogate
    from inference.prior import Prior
    surrogate.configure_tensorflow()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for spec in a.film:
        name, fit_run, inf_run = spec.split(":")
        fit_run, inf_run = Path(fit_run), Path(inf_run)
        st = json.loads((inf_run / "settings.json").read_text())
        cfg = st["config"]
        art = surrogate.load_network(cfg["nn"]["dir"], cfg["nn"].get("stem"))
        prior = Prior.from_artifacts(art, Eg=cfg["physics"]["Eg_eV"], order_traps=cfg["prior"]["order_traps"],
                                     photodoping_traps=cfg["prior"]["photodoping_traps"],
                                     bounds_override=cfg["prior"]["bounds_override"], fixed=cfg["prior"].get("fixed", {}),
                                     T=cfg["physics"]["T_K"])
        sig0 = runs.run_sigmas(inf_run)
        lp, _ = runs.make_log_post(cfg, inf_run, art, prior, "joint", float(sig0["trpl"]), float(sig0["sspl"]))
        term = lp.sspl_term
        y = np.asarray(term.observation.y_obs, float)
        x = np.asarray(getattr(term.observation, "x", np.arange(len(y))), float)
        o = np.argsort(x) if len(x) == len(y) else np.arange(len(y))

        def resid(theta):
            th = tf.constant(np.atleast_2d(theta), tf.float64)
            m = term.observation.predict(th).numpy()
            if lp._sspl_offset_weight() is not None:              # marginalised offset: residual about delta_hat
                m = m - lp.sspl_offset(theta)[:, None]
            return (y[None, :] - m)[:, o]

        best = np.array(json.loads((inf_run / "6_best_fit.json").read_text())["theta_best"], float)
        with h5py.File(inf_run / "smc" / "smc.h5", "r") as f:
            eq = f["inference/theta_equal_weight"][()]
        rng = np.random.default_rng(20261127)
        draws = eq[rng.choice(len(eq), size=min(a.n_draws, len(eq)), replace=False)]
        R_post = np.concatenate([resid(draws[i:i + 1024]) for i in range(0, len(draws), 1024)])
        np.savez_compressed(out / f"sspl_residuals_posterior_{name}.npz", r_qfls_eV=R_post, theta=draws)
        _, r_fit = rc.sspl_residuals(fit_run)
        cases = {"fit run best fit": r_fit[None], "inference best fit": resid(best[None]),
                 "posterior (pooled ACF)": R_post}
        n = R_post.shape[1]
        acf_tab = pd.DataFrame({"lag_points": np.arange(n),
                                "rho_posterior_pooled_uncentred": rc.acf(R_post), "rho_posterior_pooled_centred": rc.acf(R_post, centred=True),
                                "rho_best_fit_uncentred": rc.acf(cases["inference best fit"])})
        acf_tab.to_csv(out / f"autocorrelation_{name}_ss-PL_posterior.csv", index=False, float_format="%.6g")
        curves[name] = acf_tab
        for src, R in cases.items():
            for cen in (False, True):
                ne, K, tau = rc.neff_geyer(rc.acf(R, centred=cen), R.shape[1])
                row = {"film": name, "source": src, "acf": "centred" if cen else "uncentred", "N": R.shape[1],
                       "n_curves": len(R), "rms_meV": 1e3 * float(np.sqrt(np.mean(R ** 2))),
                       "mean_meV": 1e3 * float(np.mean(R)), "K_geyer": K, "tau_int": tau, "N_eff": ne,
                       "N_eff_p16": np.nan, "N_eff_p84": np.nan}
                if len(R) > 1:
                    per = np.array([rc.neff_geyer(rc.acf(r[None], centred=cen), len(r))[0] for r in R])
                    rows.append(row | {"source": "posterior (per draw, median)", "N_eff": float(np.median(per)),
                                       "N_eff_p16": float(np.percentile(per, 16)), "N_eff_p84": float(np.percentile(per, 84)),
                                       "K_geyer": np.nan, "tau_int": np.nan})
                rows.append(row)
        print(name, f"sigma_ssPL,0 = {1e3 * float(sig0['sspl']):.3f} meV, {len(R_post)} posterior draws", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "neff_sspl_posterior.csv", index=False, float_format="%.6g")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (out / "figures").mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, len(curves), figsize=(5 * len(curves), 3.6), squeeze=False)
    for ax, (name, c) in zip(axs[0], curves.items()):
        ne = t[(t.film == name) & (t.source == "posterior (pooled ACF)") & (t.acf == "uncentred")].N_eff.iloc[0]
        ax.plot(c.lag_points, c.rho_posterior_pooled_uncentred, "o-", color="C2", label=f"posterior, pooled (N_eff = {ne:.2f})")
        ax.plot(c.lag_points, c.rho_posterior_pooled_centred, ":", color="C2", label="posterior, centred")
        ax.plot(c.lag_points, c.rho_best_fit_uncentred, "-", color="0.6", lw=0.8, label="best fit")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xlabel("lag (intensity points)"); ax.set_ylabel(r"autocorrelation $\rho_k$")
        ax.set_title(f"{name}: ss-PL residual", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figures" / "sspl_residual_correlation.png", dpi=150); plt.close(fig)
    md = ["# N_eff of the ss-PL residual", "",
          "Standard ACF (Eq. S10), Geyer's initial positive sequence. 'fit run' = residual used in neff_summary.csv; "
          "'inference' = the joint inference's own best fit and base-SMC posterior draws.", "",
          "| film | source | ACF | N | draws | RMS (meV) | mean (meV) | K | N_eff |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        ne = f"{r.N_eff:.2f}" + (f" ({r.N_eff_p16:.2f}–{r.N_eff_p84:.2f})" if np.isfinite(r.N_eff_p16) else "")
        md.append(f"| {r.film} | {r.source} | {r.acf} | {r.N} | {r.n_curves} | {r.rms_meV:.2f} | {r.mean_meV:.2f} | "
                  f"{'' if not np.isfinite(r.K_geyer) else int(r.K_geyer)} | {ne} |")
    (out / "neff_sspl_posterior.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
