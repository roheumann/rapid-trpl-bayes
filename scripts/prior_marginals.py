"""
prior_marginals.py — marginal priors induced by the ordering E_t1 <= E_t2, on the coordinates and with the GetDist
settings of the corner plots, and the prior mass inside the posterior intervals (2026-11-25)
=========================================================================================================================
Prior draws from the run's own prior (``Prior.sample``: uniform in the sampling coordinates log10 N_t, E_t/E_g, log10 tau,
draws violating the ordering rejected), transformed like the posterior in scripts/modes_corner.py (n_1 instead of E_t,
corner_export.physical_corner_spec) and smoothed with the same GetDist settings (prior ranges as boundaries).

    python scripts/prior_marginals.py <inference run> --name 85-15 --out <dir> [--n 200000]

Writes <out>/<name>/prior_<key>.csv (x in decades, p per decade; for Origin, dashed grey lines in the diagonal panels),
prior_vs_posterior_<name>.{csv,md}: prior mass inside each GetDist posterior interval (68.27 / 95.45 %, the run's
corner_modes_getdist/credible_intervals_getdist.csv), the prior's own 68/95 % intervals, analytic check of the
triangular E_t marginals, and figures/prior_marginals_<name>.png.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEVELS = (0.6827, 0.9545)


def load_prior(run):
    from inference import surrogate
    from inference.prior import Prior
    cfg = json.loads((run / "settings.json").read_text())["config"]
    art = surrogate.load_network(cfg["nn"]["dir"], cfg["nn"].get("stem"))
    prior = Prior.from_artifacts(art, Eg=cfg["physics"]["Eg_eV"], order_traps=cfg["prior"]["order_traps"],
                                 photodoping_traps=cfg["prior"]["photodoping_traps"],
                                 bounds_override=cfg["prior"]["bounds_override"], fixed=cfg["prior"].get("fixed", {}),
                                 T=cfg["physics"]["T_K"])
    return cfg, prior


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("run")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200000)
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.chdir(ROOT)
    import getdist.chains
    from getdist import MCSamples
    from inference import corner_export as ce
    getdist.chains.print_load_details = False
    run = Path(a.run)
    out = Path(a.out) / a.name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cfg, prior = load_prior(run)
    Eg = cfg["physics"]["Eg_eV"]
    th = prior.sample(a.n, rng=np.random.default_rng(1))

    # 1. marginal priors on the corner coordinates (as modes_corner.py --getdist)
    spec = ce.physical_corner_spec(prior)
    keys, ranges = spec["keys"], spec["ranges"]
    X = spec["dmap"].to_x(th)[:, spec["perm"]]
    mc = MCSamples(samples=X, names=list(keys), ranges={k: list(ranges[k]) for k in keys},
                   settings={"contours": list(LEVELS)})
    for k in keys:
        d = mc.get1DDensity(k)
        x, p = np.asarray(d.x, float), np.asarray(d.P, float)
        pd.DataFrame({"x_decades": x, "p_per_decade": p / np.trapezoid(p, x)}).to_csv(out / f"prior_{k}.csv", index=False,
                                                                                  float_format="%.6g")

    # 2. prior mass inside the posterior GetDist intervals (display coordinates: log10 values, E_t in eV)
    names = list(prior.names)
    disp = {}
    for i, n in enumerate(names):
        if n.startswith("Et_rel"):
            disp["Et_eV_" + n.rsplit("_", 1)[1]] = th[:, i] * Eg
        elif n != "log10_krad":
            disp[n] = th[:, i]
    post = pd.read_csv(run / "corner_modes_getdist" / "credible_intervals_getdist.csv").set_index("parameter")
    rows = []
    for k, v in disp.items():
        r = {"parameter": k}
        for tag in ("68", "95"):
            lo, hi = post.loc[k, f"getdist_lo{tag}"], post.loc[k, f"getdist_hi{tag}"]
            r[f"posterior_{tag}"] = f"[{lo:.4g}, {hi:.4g}] ({post.loc[k, f'getdist_type{tag}']})"
            r[f"prior_mass_in_posterior_{tag}"] = float(np.mean((v >= lo) & (v <= hi)))
        pm = MCSamples(samples=v[:, None], names=["x"], ranges={"x": [float(v.min()), float(v.max())]},
                       settings={"contours": list(LEVELS)}).getMargeStats().parWithName("x")
        for lev, lim, tag in zip(LEVELS, pm.limits, ("68", "95")):
            r[f"prior_interval_{tag}"] = f"[{lim.lower:.4g}, {lim.upper:.4g}] ({lim.limitType()})"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(Path(a.out) / f"prior_vs_posterior_{a.name}.csv", index=False, float_format="%.4f")

    # 3. analytic check: x = E_t/E_g uniform on [lo, hi] with x1 <= x2 -> p(x1) = 2 (b - x1)/(b - a)^2, p(x2) = 2 (x2 - a)/(b - a)^2
    i1, i2 = names.index("Et_rel_1"), names.index("Et_rel_2")
    a_, b_ = float(prior.lo[i1]), float(prior.hi[i1])
    hist1, e = np.histogram(th[:, i1], bins=24, range=(a_, b_), density=True)
    hist2, _ = np.histogram(th[:, i2], bins=24, range=(a_, b_), density=True)
    c = 0.5 * (e[1:] + e[:-1])
    dev = max(np.max(np.abs(hist1 - 2 * (b_ - c) / (b_ - a_) ** 2)), np.max(np.abs(hist2 - 2 * (c - a_) / (b_ - a_) ** 2)))
    md = [f"# Prior vs posterior — {a.name} (`{run}`)", "",
          f"{a.n:,} prior draws (uniform in log10 N_t, E_t/E_g ∈ [{a_}, {b_}], log10 τ; ordering E_t1 ≤ E_t2 by rejection). "
          f"Triangular E_t marginals p(x1) = 2(b−x1)/(b−a)², p(x2) = 2(x2−a)/(b−a)²: max deviation of the 24-bin histograms "
          f"{dev:.3f} (density in units of 1/(E_t/E_g); value at the peak {2 / (b_ - a_):.2f}).", "",
          "| parameter | posterior 68.27 % | prior mass inside | posterior 95.45 % | prior mass inside | prior's own 68.27 % | prior's own 95.45 % |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['parameter']} | {r['posterior_68']} | {r['prior_mass_in_posterior_68']:.2f} | {r['posterior_95']} | "
                  f"{r['prior_mass_in_posterior_95']:.2f} | {r['prior_interval_68']} | {r['prior_interval_95']} |")
    md += ["", "A posterior interval that holds about as much prior mass as its own level (0.68 / 0.95) is set by the prior; "
           "much less prior mass = constrained by the data. Prior marginals for the corner overlay: "
           f"`{out}/prior_<key>.csv` (x in decades of the corner axis, p per decade; for n_1 the axis is log10 n_1)."]
    (Path(a.out) / f"prior_vs_posterior_{a.name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.6))
    pf = run / "corner_modes_getdist" / "corner_modes.h5"
    import h5py
    with h5py.File(pf, "r") as f:
        for ax, k in zip(axs, keys):
            pr = pd.read_csv(out / f"prior_{k}.csv")
            ax.plot(pr.x_decades, pr.p_per_decade, "--", color="0.5", label="prior")
            if k in f["panels"]:
                g = f["panels"][k]
                ax.plot(g["joint_x"][()], g["joint_pdf"][()], "-", color="#B2182B", label="posterior (joint)")
            ax.set_xlabel(k, fontsize=7); ax.tick_params(labelsize=6)
    axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "figures" / f"prior_marginals_{a.name}.png", dpi=150); plt.close(fig)
    print("written:", out)


if __name__ == "__main__":
    main()
