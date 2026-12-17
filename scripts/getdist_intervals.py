"""
getdist_intervals.py — 1σ / 2σ (68.27 / 95.45 %) marginal credible intervals of a run's SMC posterior from GetDist, in
physical units (Robin, 2026-11-24)
=====================================================================================================================
Same samples and the same GetDist settings as scripts/modes_corner.py --getdist (equal-weight SMC draws, prior ranges
for the boundary correction).  GetDist's marginalised limits (MCSamples.getMargeStats): from its 1D density, two-tailed,
or one-tailed (an upper or lower limit only) where the posterior runs into a prior bound.  For comparison the
equal-tailed sample quantiles (16 / 84 %, 2.275 / 97.725 %) are listed as well.

    python scripts/getdist_intervals.py <run> [--smc smc] [--out <run>/corner_modes_getdist]

Writes <out>/credible_intervals_getdist.csv (sampling coordinates and physical units) and .md (physical units).
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LEVELS = (0.6827, 0.9545)
UNIT = {"Nt": "cm^-3", "taun": "s", "taup": "s", "Et": "eV"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("run")
    ap.add_argument("--smc", default="smc")
    ap.add_argument("--out", default=None)
    ap.add_argument("--h5", default=None, help="SMC file to use instead of <run>/<smc>/smc.h5 (e.g. a sigma-ladder step)")
    a = ap.parse_args()
    import getdist.chains
    from getdist import MCSamples
    getdist.chains.print_load_details = False

    run = Path(a.run)
    out = Path(a.out) if a.out else run / "corner_modes_getdist"
    out.mkdir(parents=True, exist_ok=True)
    Eg = json.loads((run / "settings.json").read_text())["config"]["physics"]["Eg_eV"]
    pb = pd.read_csv(run / "prior_bounds.csv").set_index("parameter")
    with h5py.File(Path(a.h5) if a.h5 else run / a.smc / "smc.h5", "r") as f:
        names = json.loads(f["inference"].attrs["names"])
        th = f["inference/theta_equal_weight"][()]

    cols, keys, ranges = [], [], {}
    for i, n in enumerate(names):
        if pb.loc[n, "scale"] == "fixed":
            continue
        lo, hi = float(pb.loc[n, "theta_lo"]), float(pb.loc[n, "theta_hi"])
        if n.startswith("Et_rel"):                               # E_t in eV
            k = "Et_eV_" + n.rsplit("_", 1)[1]
            cols.append(th[:, i] * Eg); ranges[k] = [lo * Eg, hi * Eg]
        else:
            k = n
            cols.append(th[:, i]); ranges[k] = [lo, hi]
        keys.append(k)
    X = np.column_stack(cols)
    mc = MCSamples(samples=X, names=keys, ranges=ranges, settings={"contours": list(LEVELS)})
    stats = mc.getMargeStats()

    rows = []
    for j, k in enumerate(keys):
        p = stats.parWithName(k)
        r = {"parameter": k, "prior_lo": ranges[k][0], "prior_hi": ranges[k][1], "mean": p.mean, "sd": p.err,
             "median": float(np.median(X[:, j]))}
        for lev, lim, tag in zip(LEVELS, p.limits, ("68", "95")):
            r[f"getdist_lo{tag}"], r[f"getdist_hi{tag}"], r[f"getdist_type{tag}"] = lim.lower, lim.upper, lim.limitType()
            q = (1 - lev) / 2
            r[f"quantile_lo{tag}"], r[f"quantile_hi{tag}"] = np.quantile(X[:, j], [q, 1 - q])
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "credible_intervals_getdist.csv", index=False, float_format="%.6g")

    def phys(k, v):
        return v if k.startswith("Et") else 10.0 ** v

    def fmt(k, v):
        return f"{v:.3f}" if k.startswith("Et") else f"{v:.2e}"

    def label(k):
        kind, trap = k.replace("log10_", "").replace("Et_eV", "Et").rsplit("_", 1)
        return f"{kind}{trap}", UNIT[kind]

    def interval(r, tag):
        k, ty = r["parameter"], r[f"getdist_type{tag}"]
        lo, hi = fmt(k, phys(k, r[f"getdist_lo{tag}"])), fmt(k, phys(k, r[f"getdist_hi{tag}"]))
        if ty.startswith("one tail upper"):
            return f"< {hi}"
        if ty.startswith("one tail lower"):
            return f"> {lo}"
        if ty == "none":
            return "unconstrained (whole prior)"
        return f"[{lo}, {hi}]"

    md = [f"# 1σ / 2σ marginal credible intervals from GetDist — `{run}`", "",
          f"{len(X):,} equal-weight SMC draws; GetDist marginalised limits at {LEVELS[0]:.2%} / {LEVELS[1]:.2%} "
          "(two-tailed, or one-tailed '<' / '>' where the posterior runs into a prior bound). Physical units.", "",
          "| parameter | unit | prior range | median | 68.27 % (1σ) | 95.45 % (2σ) |", "|---|---|---|---|---|---|"]
    for r in rows:
        k = r["parameter"]
        lab, unit = label(k)
        md.append(f"| {lab} | {unit} | {fmt(k, phys(k, r['prior_lo']))} – {fmt(k, phys(k, r['prior_hi']))} | "
                  f"{fmt(k, phys(k, r['median']))} | {interval(r, '68')} | {interval(r, '95')} |")
    (out / "credible_intervals_getdist.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
