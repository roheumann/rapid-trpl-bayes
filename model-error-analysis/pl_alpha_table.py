"""
pl_alpha_table.py — alpha(E) table of a film from its PL-extended absorptance, for the PL emission weighting of the 1D
drift-diffusion model (dd_model.emission_weights) and the excitation alpha (Robin, 2026-11-25)
=====================================================================================================================
alpha(E) = -ln(1 - A(E)/A_max)/d, A_max = max A above 1.8 eV (the plateau 1 - R), d = thickness of the film the
absorptance was measured on (reflection-corrected, as alpha_spectrum.py / the 85:15 sigma_model).  Where A reaches
A_max (alpha infinite) alpha is capped at the largest finite value.  The table covers the FULL energy range of the
file (no 1.51-1.79 eV cut as in the MATLAB alpha_vs_E_SSPL.dat): a dense grid (--n points, log10 alpha interpolated
linearly in E between the measured points), ascending E, two columns "E_eV alpha_cm" for np.loadtxt.

    python model-error-analysis/pl_alpha_table.py --absorptance <file> --d-nm 450 --wavelength-nm 512 --out <dir> [--name 85-15]

Writes <out>/alpha_vs_E_<name>.dat, <out>/alpha_<name>.json (alpha at the excitation wavelength, A, A_max, range),
<out>/alpha_vs_E_<name>.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HC_EV_NM = 1239.841984


def read_absorptance(path):
    from importlib import import_module
    return import_module("sigma_model").read_absorptance(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--absorptance", required=True)
    ap.add_argument("--d-nm", type=float, required=True)
    ap.add_argument("--wavelength-nm", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="film")
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = read_absorptance(a.absorptance)
    E, A = df["E_eV"].to_numpy(float), df["A"].to_numpy(float)
    ok = np.isfinite(E) & np.isfinite(A) & (A > 0)
    E, A = E[ok], A[ok]
    o = np.argsort(E); E, A = E[o], A[o]
    a_max = float(A[E >= 1.8].max())
    d_cm = a.d_nm * 1e-7
    with np.errstate(all="ignore"):
        alpha = -np.log1p(-A / a_max) / d_cm
    fin = np.isfinite(alpha) & (alpha > 0)
    cap = float(alpha[fin].max())
    alpha = np.where(fin, alpha, cap)
    Eg = np.linspace(E.min(), E.max(), a.n)
    al = 10 ** np.interp(Eg, E, np.log10(alpha))
    np.savetxt(out / f"alpha_vs_E_{a.name}.dat", np.column_stack([Eg, al]), fmt="%.8e",
               header=f"E_eV alpha_cm  (reflection-corrected -ln(1-A/A_max)/d, d = {a.d_nm} nm, A_max = {a_max:.5f}, "
                      f"from {a.absorptance})")
    E_l = HC_EV_NM / a.wavelength_nm
    A_l = float(np.interp(E_l, E, A))
    info = {"absorptance_file": str(a.absorptance), "d_nm": a.d_nm, "A_max_above_1.8eV": a_max,
            "E_range_eV": [float(E.min()), float(E.max())], "n_measured": int(len(E)), "n_table": a.n,
            "alpha_cap_cm": cap, "n_capped": int((~fin).sum()),
            "excitation": {"wavelength_nm": a.wavelength_nm, "E_eV": E_l, "A": A_l,
                           "alpha_cm": float(-np.log1p(-A_l / a_max) / d_cm),
                           "alpha_plain_cm": float(-np.log1p(-A_l) / d_cm), "A_over_A_max": A_l / a_max}}
    (out / f"alpha_{a.name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].semilogy(E, A, "k.", ms=2); ax[0].axhline(a_max, color="0.5", ls=":")
    ax[0].axvline(E_l, color="C3", ls="--", label=f"{a.wavelength_nm:.0f} nm"); ax[0].set_xlabel("E (eV)"); ax[0].set_ylabel("absorptance A")
    ax[0].legend(fontsize=8)
    ax[1].semilogy(Eg, al, "C0-", label="table"); ax[1].semilogy(E, alpha, "k.", ms=2, label="from A")
    ax[1].axvline(E_l, color="C3", ls="--"); ax[1].set_xlabel("E (eV)"); ax[1].set_ylabel(r"$\alpha$ (cm$^{-1}$)")
    ax[1].set_title(f"{a.name}: alpha({a.wavelength_nm:.0f} nm) = {info['excitation']['alpha_cm']:.3g} /cm", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / f"alpha_vs_E_{a.name}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
