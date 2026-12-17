"""
add_prior_to_corner_h5.py — induced prior marginals into a corner_modes.h5, for the prior overlay of the corner plot
(dashed prior curves in the diagonal panels) (Robin, 2026-11-26)
====================================================================================================================
Reads the prior curves of scripts/prior_marginals.py (<prior dir>/prior_<key>.csv: x in decades of the corner
axis, log10 n_1 for E_t; p per decade; GetDist-smoothed with the posterior's settings) and writes them as

    /prior/<key>/x, /prior/<key>/p        for every key of the file's param_order that has a CSV

into the corner file (an existing /prior is replaced; nothing else in the file is touched).  Checks that each curve
lies inside the panel range of the file and integrates to 1 like the posterior 1D marginals of /panels/<key>.

    python scripts/add_prior_to_corner_h5.py <run>/corner_modes_getdist/corner_modes.h5 \
        --prior-dir results/2trap_85-15_film/prior_marginals/85-15
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("h5", help="corner_modes.h5 of scripts/modes_corner.py")
    ap.add_argument("--prior-dir", required=True, help="folder with prior_<key>.csv (scripts/prior_marginals.py)")
    a = ap.parse_args()
    pdir = Path(a.prior_dir)
    with h5py.File(a.h5, "r+") as f:
        keys = json.loads(f.attrs["param_order"])
        if "prior" in f:
            del f["prior"]
        g = f.create_group("prior")
        g.attrs.update({"source": str(pdir.resolve()), "x": "decades of the corner axis (log10 n_1 for E_t)",
                        "p": "probability density per decade (integral 1)",
                        "note": "induced prior marginals, ordering E_t1 <= E_t2 (prior_marginals.py)"})
        for k in keys:
            csv = pdir / f"prior_{k}.csv"
            if not csv.exists():
                print(f"  {k}: no {csv.name}, skipped")
                continue
            t = pd.read_csv(csv)
            x, p = t.iloc[:, 0].to_numpy(float), t.iloc[:, 1].to_numpy(float)
            lo, hi = float(f["params"][k].attrs["lo"]), float(f["params"][k].attrs["hi"])
            post = f["panels"][k]
            mode = json.loads(f.attrs["modes"])[0]
            px, pp = post[f"{mode}_x"][()], post[f"{mode}_pdf"][()]
            s = g.create_group(k)
            s["x"], s["p"] = x, p
            print(f"  {k:14s} x {x[0]:.3f}..{x[-1]:.3f} (panel {lo:.3f}..{hi:.3f}), integral prior "
                  f"{np.trapezoid(p, x):.3f} / posterior {np.trapezoid(np.nan_to_num(pp), px):.3f}, max prior {p.max():.3f} "
                  f"/ posterior {np.nanmax(pp):.3f}")
            if x[0] < lo - 1e-4 or x[-1] > hi + 1e-4:       # CSV rounding (5 digits) is fine
                print(f"    WARNING: prior curve of {k} extends beyond the panel range")
    print(f"/prior written into {a.h5}")


if __name__ == "__main__":
    main()
