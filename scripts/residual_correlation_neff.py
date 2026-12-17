"""
residual_correlation_neff.py — correlation of the tr-PL residuals along the QFLS axis and the effective number of
independent points N_eff (Robin, 2026-11-25)
====================================================================================================================
For each film (85:15, 77:23) and each error component of sigma_trPL:

  measured   r_i = log10 tau_diff,meas - log10 tau_diff,fit (rate equations, ODE best fit) at the RAW measured points
  1D - 0D    r_i = log10 tau_diff,DD - log10 tau_diff,0D at the best fit (the sigma_model comparison), raw points
  surrogate  r_i = log10 tau_diff,NN - log10 tau_diff,ODE for --n-surrogate prior draws at the film's conditions
             (E_g, n_pulse, k_rad of the inference run), at the inference points, interpolated to the raw positions
  ss-PL      r_j = QFLS_meas - QFLS_fit at the measured intensities (optional comparison)
  combined   measured + 1D-0D + surrogate summed point by point (one row per surrogate draw; components assumed
             independent), and "1D-0D + surrogate" (only the two terms of sigma_trPL^2), for the N_eff sensitivity SMC

autocorrelation rho_k of r versus index lag k (lag in meV = k x median point spacing; the raw points are close to evenly
spaced in QFLS), pooled over curves for the surrogate.  Standard (biased) estimator, Eq. S10: sums over the N - k pairs
divided by the sum of squares over all N points (since 2026-11-26; before, each lag was a mean over its pairs, see acf).
Two versions:
  uncentred  rho_k = sum_i r_i r_{i+k} / sum_i r_i^2 (relative to zero: a common offset of the residuals is part of the
             error, as in the likelihood -MSE/(2 sigma^2))       <- used for N_eff
  centred    the same after subtracting the mean of each curve (only the fluctuation about the offset)
N_eff = N / (1 + 2 sum_{k=1}^K rho_k), K by Geyer's initial positive sequence (sum of adjacent pairs
Gamma_m = rho_2m + rho_2m+1 until the first non-positive pair).

    python scripts/residual_correlation_neff.py --out <dir> \
        --film 85-15:<fit run>:<inference run>:<dd_vs_0d csv>[:<raw points csv>] --film 77-23:...

Writes <out>/neff_summary.{csv,md}, autocorrelation_<film>_<component>.csv, residuals_<film>_<component>.csv,
figures/residual_correlation.png (Figure S16).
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


def acf(R, centred=False):
    """rho_k = sum_i r_i r_{i+k} / sum_i r_i^2, pooled over the rows of R (curves x points), NaNs dropped (Eq. S10).
    The standard (biased) form that Geyer's initial positive sequence assumes: a fully correlated residual gives
    rho_k = (N - k) / N and N_eff = 1.  Until 2026-11-26 each lag was averaged over its N - k pairs instead
    (rho_k = [sum r_i r_{i+k} / (N - k)] / [sum r_i^2 / N]), which gave N_eff ~ 0.5 for a fully correlated residual
    (results in superseded_neff_acf_per_pair_2026-11-26/)."""
    R = np.atleast_2d(np.asarray(R, float))
    if centred:
        R = R - np.nanmean(R, axis=1, keepdims=True)
    n = R.shape[1]
    den = np.nansum(R ** 2)
    return np.array([np.nansum(R[:, :n - k] * R[:, k:]) / den for k in range(n)])


def neff_geyer(rho, N):
    """N_eff = N / (1 + 2 sum rho_k), truncated by Geyer's initial positive sequence; returns (N_eff, K, tau_int)."""
    s, K = 0.0, 0
    m = 0
    while 2 * m + 1 < len(rho):
        g = rho[2 * m] + rho[2 * m + 1]
        if not np.isfinite(g) or g <= 0:                 # no pairs left at this lag, or the first non-positive pair
            break
        m += 1
    K = max(2 * m - 1, 0)                              # rho_1 .. rho_{2m-1} (pairs 0..m-1 incl. rho_0)
    s = float(np.sum(rho[1:K + 1]))
    tau = max(1.0 + 2.0 * s, 1.0)
    return N / tau, K, tau


def interp_log(qx, y_log, q):
    o = np.argsort(qx)
    qx, y_log = np.asarray(qx, float)[o], np.asarray(y_log, float)[o]
    ok = np.isfinite(y_log)
    return np.interp(q, qx[ok], y_log[ok], left=np.nan, right=np.nan)


def measured_residuals(fit_run, raw_csv=None):
    """log10 tau_meas - log10 tau_ODE at the raw points (the fit's own points if they are raw)."""
    st = json.loads((fit_run / "settings.json").read_text())["config"]
    if st["trpl"].get("points") == "raw" or raw_csv is None:
        d = pd.read_csv(fit_run / "6_best_fit_at_data_points.csv")
        return d.qfls_eV.to_numpy(float), (np.log10(d.tau_diff_data_s) - np.log10(d.tau_diff_ode_s)).to_numpy(float)
    raw = pd.read_csv(raw_csv)
    sim = pd.read_csv(fit_run / "6_best_fit_ode_simulation.csv")
    y0 = interp_log(sim.qfls_nominal_eV, np.log10(sim.tau_diff_s), raw.qfls.to_numpy(float))
    return raw.qfls.to_numpy(float), np.log10(raw.tau_diff.to_numpy(float)) - y0


def surrogate_residuals(inf_run, q_target, n, gpu, n_jobs=8, seed=3):
    """NN - ODE for n prior draws at the inference run's points, interpolated to q_target (rows: curves)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from inference import runs, sbc, surrogate
    from inference.prior import Prior
    surrogate.configure_tensorflow()
    cfg = json.loads((inf_run / "settings.json").read_text())["config"]
    art = surrogate.load_network(cfg["nn"]["dir"], cfg["nn"].get("stem"))
    prior = Prior.from_artifacts(art, Eg=cfg["physics"]["Eg_eV"], order_traps=cfg["prior"]["order_traps"],
                                 photodoping_traps=cfg["prior"]["photodoping_traps"],
                                 bounds_override=cfg["prior"]["bounds_override"], fixed=cfg["prior"].get("fixed", {}),
                                 T=cfg["physics"]["T_K"])
    sig = runs.run_sigmas(inf_run)
    lp, _ = runs.make_log_post(cfg, inf_run, art, prior, "trpl", sig["trpl"], None)
    sur = lp.trpl_terms[0].surrogate
    q_used = np.asarray(sur.qfls_used, float)
    th = prior.sample(n, rng=np.random.default_rng(seed))
    y_nn = np.concatenate([sur.log10_tau(tf.constant(th[i:i + 1024])).numpy() for i in range(0, n, 1024)])
    ode = sbc.OdeTrplData(lp, prior, art.constants, T=cfg["physics"]["T_K"], n_jobs=n_jobs)
    ode.warm_up()
    y_ode = ode(th)[0]
    r = y_nn - y_ode
    cols = np.isfinite(r).mean(axis=0) >= 0.95          # points the ODE misses in most draws (e.g. exactly at t = 0)
    q_used, r = q_used[cols], r[:, cols]
    ok = np.all(np.isfinite(r), axis=1)
    r = r[ok]
    q_out = np.asarray(q_target, float)
    if len(q_used) != len(q_target) or not np.allclose(np.sort(q_used), np.sort(q_target)):
        r = np.array([interp_log(q_used, row, q_target) for row in r])
        keep = np.all(np.isfinite(r), axis=0)            # raw points outside the inference points' range dropped
        r, q_out = r[:, keep], q_out[keep]
    return r, q_out, {"n_draws": n, "n_used": int(len(r)), "points_inference": int(len(q_used)),
               "sigma_nn_test": float(np.sqrt(json.loads((Path(cfg["nn"]["dir"]) / "training_details.json").read_text())
                                              ["results"]["test_mse_log10"]))}


def sspl_residuals(fit_run):
    d = pd.read_csv(fit_run / "sspl_used_qfls_vs_suns.csv")
    c = pd.read_csv(fit_run / "6_best_fit_sspl_curve.csv")
    xcol = [k for k in c.columns if "sun" in k.lower() or k.lower().startswith("x")][0]
    ycol = [k for k in c.columns if "qfls" in k.lower() or k.lower().startswith("y")][0]
    m = interp_log(np.log10(c[xcol].to_numpy(float)), c[ycol].to_numpy(float), np.log10(d.x.to_numpy(float)))
    o = np.argsort(d.x.to_numpy(float))
    return d.x.to_numpy(float)[o], (d.y.to_numpy(float) - m)[o]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--film", action="append", required=True,
                    help="NAME:FIT_RUN:INFERENCE_RUN:DD_VS_0D_CSV[:RAW_POINTS_CSV]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-surrogate", type=int, default=5000)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--reuse-surrogate", default=None,
                    help="folder with surrogate_residuals_<film>.npz of an earlier run: NN - ODE residuals read from there "
                         "instead of new ODE runs (same prior draws, seed 3)")
    a = ap.parse_args()
    os.chdir(ROOT)
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for spec in a.film:
        parts = spec.split(":")
        name, fit_run, inf_run, ddcsv = parts[0], Path(parts[1]), Path(parts[2]), Path(parts[3])
        raw_csv = Path(parts[4]) if len(parts) > 4 else None
        q, r_meas = measured_residuals(fit_run, raw_csv)
        o = np.argsort(q); q, r_meas = q[o], r_meas[o]
        dq_meV = 1e3 * float(np.median(np.diff(q)))
        dd = pd.read_csv(ddcsv)
        r_dd = interp_log(dd.qfls_eV, dd.delta_dd_minus_0d, q)
        if a.reuse_surrogate:
            z = np.load(Path(a.reuse_surrogate) / f"surrogate_residuals_{name}.npz")
            r_nn, q_nn = np.asarray(z["r_nn_minus_ode"], float), np.asarray(z["qfls_eV"], float)
            sinfo = {"n_used": int(len(r_nn)), "reused_from": str(Path(a.reuse_surrogate) / f"surrogate_residuals_{name}.npz")}
        else:
            r_nn, q_nn, sinfo = surrogate_residuals(inf_run, q, a.n_surrogate, a.gpu)
        comps = {"measured": r_meas[None], "1D-0D": r_dd[None], "surrogate": r_nn}
        comp_q = {"measured": q, "1D-0D": q, "surrogate": q_nn}
        # combined error (2026-11-25): the components summed point by point, one row per surrogate draw (assumed
        # independent; the fixed measured and 1D-0D vectors are added to every NN-ODE row), at the surrogate's positions
        idx = np.searchsorted(q, q_nn)
        comps["combined"] = r_meas[idx][None] + r_dd[idx][None] + r_nn
        comps["1D-0D + surrogate"] = r_dd[idx][None] + r_nn          # only the two terms of sigma_trPL^2
        comp_q["combined"] = comp_q["1D-0D + surrogate"] = q_nn
        np.savez_compressed(out / f"surrogate_residuals_{name}.npz", qfls_eV=q_nn, r_nn_minus_ode=r_nn)
        try:
            qs, r_ss = sspl_residuals(fit_run)
            comps["ss-PL"] = r_ss[None]
        except Exception as e:                           # noqa: BLE001
            print(f"{name}: no ss-PL residuals ({e})")
        for comp, R in comps.items():
            N = R.shape[1] if comp != "ss-PL" else len(r_ss)
            for centred in (False, True):
                rho = acf(R, centred)
                ne, K, tau = neff_geyer(rho, N)
                if not centred:
                    lag = np.arange(len(rho))
                    pd.DataFrame({"lag": lag, "lag_meV": lag * (dq_meV if comp != "ss-PL" else np.nan), "rho_uncentred": rho,
                                  "rho_centred": acf(R, True)}).to_csv(out / f"autocorrelation_{name}_{comp}.csv",
                                                                     index=False, float_format="%.6g")
                    curves[(name, comp)] = (lag * dq_meV, rho, acf(R, True))
                rows.append({"film": name, "component": comp, "acf": "centred" if centred else "uncentred", "N": N,
                             "n_curves": R.shape[0], "rms_dec_or_eV": float(np.sqrt(np.nanmean(R ** 2))),
                             "mean_dec_or_eV": float(np.nanmean(R)), "K_geyer": K, "tau_int": tau, "N_eff": ne,
                             "lag_rho_below_0.5_meV": float(np.argmax(rho < 0.5) * dq_meV) if (rho < 0.5).any() and comp != "ss-PL"
                             else float("nan"), "point_spacing_meV": dq_meV if comp != "ss-PL" else float("nan")})
            if comp != "ss-PL":
                res_df = pd.DataFrame({"qfls_eV": comp_q[comp], **({"residual": R[0]} if R.shape[0] == 1 else
                                                        {"residual_median": np.nanmedian(R, 0)})})
                res_df.to_csv(out / f"residuals_{name}_{comp}.csv", index=False, float_format="%.6g")
        if comps.get("surrogate") is not None:
            per = [neff_geyer(acf(row[None]), len(row))[0] for row in r_nn[:2000]]
            rows.append({"film": name, "component": "surrogate (per curve, median)", "acf": "uncentred", "N": len(q_nn),
                         "n_curves": len(per), "N_eff": float(np.median(per)), "N_eff_p16": float(np.percentile(per, 16)),
                         "N_eff_p84": float(np.percentile(per, 84)), **{f"surrogate_{k}": v for k, v in sinfo.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(out / "neff_summary.csv", index=False, float_format="%.5g")
    md = ["# Correlation of the tr-PL residuals along the QFLS axis and N_eff", "",
          "N_eff = N / (1 + 2 Σ_{k=1..K} ρ_k), K from Geyer's initial positive sequence; ρ_k uncentred (relative to zero, "
          "a common offset counts as correlated error, as in −MSE/(2σ²)) and centred (fluctuation about the curve mean).", "",
          "| film | component | ACF | N | curves | RMS | mean | K | N_eff |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['film']} | {r['component']} | {r['acf']} | {r['N']} | {r['n_curves']} | "
                  f"{r.get('rms_dec_or_eV', float('nan')):.4g} | {r.get('mean_dec_or_eV', float('nan')):.3g} | "
                  f"{r.get('K_geyer', '')} | {r['N_eff']:.2f}"
                  + (f" ({r['N_eff_p16']:.1f}–{r['N_eff_p84']:.1f})" if "N_eff_p16" in r else "") + " |")
    md += ["", "RMS / mean: log10 τ_diff (dec) for tr-PL components, QFLS (eV) for ss-PL."]
    (out / "neff_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    films = list(dict.fromkeys(k[0] for k in curves))
    fig, axs = plt.subplots(1, len(films), figsize=(6 * len(films), 4), squeeze=False)
    for ax, f in zip(axs[0], films):
        for comp, col in (("measured", "k"), ("1D-0D", "C3"), ("surrogate", "C0"), ("combined", "C2")):
            if (f, comp) in curves:
                x, rho, rc = curves[(f, comp)]
                ne = t[(t.film == f) & (t.component == comp) & (t.acf == "uncentred")].N_eff.iloc[0]
                ax.plot(x, rho, "-", color=col, label=f"{comp} (N_eff = {ne:.1f})")
                ax.plot(x, rc, ":", color=col, lw=0.8)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xlabel("lag in QFLS (meV)"); ax.set_ylabel(r"autocorrelation $\rho_k$")
        ax.set_title(f"{f}: solid uncentred, dotted centred", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figures" / "residual_correlation.png", dpi=150); plt.close(fig)
    print("written:", out)


if __name__ == "__main__":
    main()
