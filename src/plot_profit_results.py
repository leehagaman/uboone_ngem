"""Final plots of one run_profit.sh run: Delta-chi2 scans with confidence intervals, and 2D contours.

Reads the PROfit outputs in <run_dir>/<xml_name>/ (one directory per XML, PROfit tag = XML name) and
writes everything to <run_dir>/plots/, plus a text summary of every interval (summary.txt).

1D: for each study and each tested parameter whose Gaussian-prior and flat-prior runs both finished,
one plot with three curves against the physical scale (scale = 1 + sigma_frac * theta):
  * Gaussian prior alone             : the prior penalty theta^2, with no data
  * posterior, flat prior            : profile scan of the *_flat_<test> XML (the data alone)
  * posterior, Gaussian prior        : profile scan of the baseline XML (data + prior)
Each profile scan is profiled over every other nuisance parameter. Intervals are Delta-chi2 = 1, 2.71,
3.84 (68.3 / 90 / 95% CL, 1 dof), read from a cubic-spline interpolation of the scan points (the scan
grid usually misses the minimum, and a narrow curve may have no scan point below 1).

2D: for each study with a finished *_ncdelta_0pNp run, the PROfit surface scan of the NC Delta
radiative 0p and Np scalings (NormNCDeltaRad0p, NormNCDeltaRadNp, flat priors), with Delta-chi2 =
2.30 / 4.61 / 5.99 contours (68.3 / 90 / 95% CL, 2 dof), and one overlay of the 68.3% and 95% contours
of every study. The summary also lists the 1D profiled intervals of the two scalings.

Usage:
  python src/plot_profit_results.py <run_dir>
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

# study: (label, baseline XML name)
STUDIES = {
    "open_data": ("Open data", "bagels_full_open_data"),
    "asimov": ("Runs 1-5 Asimov", "bagels_full_pred_asimov"),
    "nuwro": ("NuWro fake data", "bagels_nuwro_fake_data"),
    "gibuu": ("GiBUU fake data", "bagels_gibuu_fake_data"),
}
STUDY_COLORS = {"open_data": "k", "asimov": "tab:blue", "nuwro": "tab:orange", "gibuu": "tab:green"}

# parameter: XML suffix of its flat-prior test, 1 sigma as a fraction of the nominal, label, short name
PARAMS_1D = {
    "RDecBR1gamma_UBGenie": dict(suffix="_flat_ncdelta", sigma_frac=0.5, short="ncdelta_br",
                                 label=r"NC $\Delta\to N\gamma$ branching-ratio scale (×GENIE)"),
    "NormNCCoh1g": dict(suffix="_flat_nccoh1g", sigma_frac=1.0, short="nc_coh_1g",
                        label=r"NC coherent 1$\gamma$ cross-section scale (×nominal)"),
}
# RDecBR1gamma_UBGenie: the universe weights of radiative events at theta = -3..3 are 0, 0, 0.5, 1, 1.5,
# 2, 2.5, so the BR is clamped at 0 for theta <= -2; scan points below scale 0 are dropped.

SUFFIX_2D = "_ncdelta_0pNp"
X2D, Y2D = "NormNCDeltaRad0p", "NormNCDeltaRadNp"   # scale = 1 + theta
LABEL_X2D = r"NC $\Delta$ radiative scale, true 0p (×GENIE)"
LABEL_Y2D = r"NC $\Delta$ radiative scale, true Np (×GENIE)"

LEVELS_1D = [(1.0, "68.3%"), (2.71, "90%"), (3.84, "95%")]
LEVELS_2D = [(2.30, "68.3%"), (4.61, "90%"), (5.99, "95%")]


# ---------------------------------------------------------------------------- reading

def output_file(run_dir, xml_name, what):
    """PROfit output of tag xml_name, output quantifier v1 (e.g. what = 'PROfile_points.txt')."""
    return os.path.join(run_dir, xml_name, f"{xml_name}_v1_{what}")


def read_profile_points(path):
    """{param_name: (theta array, delta_chi2 array)} sorted by theta, or None if the file is missing."""
    if not os.path.exists(path):
        return None
    scans = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # columns: param_index param_type param_name fixed_value delta_chi2 chi_post
            name = " ".join(parts[2:-3])
            scans.setdefault(name, ([], []))
            scans[name][0].append(float(parts[-3]))
            scans[name][1].append(float(parts[-2]))
    out = {}
    for name, (theta, dchi2) in scans.items():
        order = np.argsort(theta)
        out[name] = (np.asarray(theta)[order], np.asarray(dchi2)[order])
    return out


def read_surface(path):
    """(x values, y values, Delta-chi2 grid [iy, ix]) from PROfit's <tag>_surface.txt, or None."""
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        in_data = False
        for line in f:
            line = line.strip()
            if line.startswith("xval yval chi2"):
                in_data = True
                continue
            if in_data and line:
                v = line.split()
                rows.append((float(v[0]), float(v[1]), float(v[2])))
    if not rows:
        return None
    rows = np.array(rows)
    xs, ys = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    z = np.full((len(ys), len(xs)), np.nan)
    z[np.searchsorted(ys, rows[:, 1]), np.searchsorted(xs, rows[:, 0])] = rows[:, 2]
    if np.isnan(z).any():
        raise ValueError(f"{path}: surface grid has {int(np.isnan(z).sum())} missing points")
    return xs, ys, z - z.min()


# ---------------------------------------------------------------------------- 1D intervals

def smooth_curve(x, y, n=4001):
    xd = np.linspace(x[0], x[-1], n)
    return xd, np.maximum(CubicSpline(x, y)(xd), 0.0)


def interval(xd, yd, level):
    """(lo, hi, lo_at_edge, hi_at_edge) of {yd < level} around the minimum of the dense curve."""
    imin = int(np.argmin(yd))
    below = yd < level
    lo_i = imin
    while lo_i > 0 and below[lo_i - 1]:
        lo_i -= 1
    hi_i = imin
    while hi_i < len(yd) - 1 and below[hi_i + 1]:
        hi_i += 1
    return xd[lo_i], xd[hi_i], lo_i == 0, hi_i == len(yd) - 1


def fmt_interval(lo, hi, lo_edge, hi_edge, lo_phys=None):
    """lo_phys: the physical lower bound of the scan (scale 0); reaching it is a one-sided limit."""
    if lo_edge:
        lo_s = f"{lo:.3g} (physical bound)" if lo_phys is not None and abs(lo - lo_phys) < 1e-6 else f"<{lo:.3g} (scan edge)"
    else:
        lo_s = f"{lo:.3g}"
    hi_s = f">{hi:.3g} (scan edge)" if hi_edge else f"{hi:.3g}"
    return f"[{lo_s}, {hi_s}]"


def describe_scan(scale, dchi2, log, indent="    "):
    xd, yd = smooth_curve(scale, dchi2)
    best = xd[int(np.argmin(yd))]
    log(f"{indent}best fit scale {best:.3g}")
    for level, cl in LEVELS_1D:
        lo, hi, lo_e, hi_e = interval(xd, yd, level)
        log(f"{indent}{cl:>6} CL (dchi2 < {level}): {fmt_interval(lo, hi, lo_e, hi_e, lo_phys=0.0)}")
    return xd, yd, best


def to_scale(theta, dchi2, sigma_frac):
    scale = 1.0 + sigma_frac * theta
    keep = scale >= -1e-6     # below 0 the weights are clamped (RDecBR1gamma), not a physical scale
    return scale[keep], dchi2[keep]


# ---------------------------------------------------------------------------- 1D plots

def plot_1d(run_dir, study, param, cfg, outdir, log):
    label, base_xml = STUDIES[study]
    base = read_profile_points(output_file(run_dir, base_xml, "PROfile_points.txt"))
    flat = read_profile_points(output_file(run_dir, base_xml + cfg["suffix"], "PROfile_points.txt"))
    if base is None or flat is None or param not in base or param not in flat:
        return False

    log(f"\n{label}: {param}  ({cfg['label']})")
    fig, ax = plt.subplots(figsize=(7, 5))
    curves = [("posterior, flat prior", flat, "tab:red", "o"), ("posterior, Gaussian prior", base, "tab:blue", "s")]
    best = {}
    for name, scans, color, marker in curves:
        scale, dchi2 = to_scale(*scans[param], cfg["sigma_frac"])
        log(f"  {name}:")
        xd, yd, best[name] = describe_scan(scale, dchi2, log)
        ax.plot(scale, dchi2, marker, color=color, ms=4)
        ax.plot(xd, yd, "-", color=color, lw=1.5, label=f"{name} (best fit {best[name]:.2f})")
        lo, hi, _, _ = interval(xd, yd, 1.0)
        ax.axvspan(lo, hi, color=color, alpha=0.08, lw=0)

    xmax = max(to_scale(*flat[param], cfg["sigma_frac"])[0][-1], to_scale(*base[param], cfg["sigma_frac"])[0][-1])
    xs = np.linspace(0.0, xmax, 500)
    ax.plot(xs, ((xs - 1.0) / cfg["sigma_frac"]) ** 2, "--", color="tab:gray", lw=1.5,
            label=rf"Gaussian prior alone ($\sigma$ = {cfg['sigma_frac']:.0%})")

    for (level, cl), color in zip(LEVELS_1D, ["tab:green", "tab:orange", "tab:purple"]):
        ax.axhline(level, color=color, ls=":", lw=1)
        ax.text(xmax, level, f" {cl} ", color=color, va="bottom", ha="right", fontsize=9)
    ax.axvline(1.0, color="k", lw=0.8, alpha=0.4)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, 9.0)
    ax.set_xlabel(cfg["label"])
    ax.set_ylabel(r"$\Delta\chi^2$ (profiled over all other parameters)")
    ax.set_title(f"{label}: {param}", fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    stem = os.path.join(outdir, f"dchi2_{cfg['short']}_{study}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=150)
    plt.close(fig)
    log(f"  saved {stem}.pdf")
    return True


# ---------------------------------------------------------------------------- 2D plots

def plot_2d_one(ax, xs, ys, z, color, levels, styles, label=None):
    sx, sy = 1.0 + xs, 1.0 + ys
    cs = ax.contour(sx, sy, z, levels=[lv for lv, _ in levels], colors=[color], linestyles=styles, linewidths=1.6)
    iy, ix = np.unravel_index(np.argmin(z), z.shape)
    ax.plot(sx[ix], sy[iy], marker="*", color=color, ms=11, ls="none", label=label)
    return cs, (sx[ix], sy[iy])


def plot_2d(run_dir, outdir, log):
    found = {}
    for study, (label, base_xml) in STUDIES.items():
        xml = base_xml + SUFFIX_2D
        surf = read_surface(output_file(run_dir, xml, "surface.txt"))
        if surf is None:
            continue
        found[study] = surf
        xs, ys, z = surf
        log(f"\n{label}: NC Delta radiative 0p vs Np (2D surface, {len(xs)} x {len(ys)} grid)")

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        mesh = ax.pcolormesh(1.0 + xs, 1.0 + ys, np.minimum(z, 25.0), cmap="viridis_r", shading="nearest")
        fig.colorbar(mesh, ax=ax, label=r"$\Delta\chi^2$ (capped at 25)")
        cs, best = plot_2d_one(ax, xs, ys, z, "w", LEVELS_2D, ["solid", "dashed", "dotted"], label="best fit")
        ax.clabel(cs, fmt={lv: cl for lv, cl in LEVELS_2D}, fontsize=8)
        ax.plot(1.0, 1.0, "P", color="tab:red", ms=9, ls="none", label="GENIE (1, 1)")
        ax.set_xlabel(LABEL_X2D)
        ax.set_ylabel(LABEL_Y2D)
        ax.set_title(f"{label} (flat priors on both scalings)", fontsize=10)
        ax.legend(fontsize=9, loc="upper right")
        fig.tight_layout()
        stem = os.path.join(outdir, f"ncdelta_0p_vs_Np_{study}")
        for ext in ("pdf", "png"):
            fig.savefig(f"{stem}.{ext}", dpi=150)
        plt.close(fig)
        log(f"  best fit (0p, Np) scale = ({best[0]:.3g}, {best[1]:.3g})")
        jy, jx = np.argmin(np.abs(ys)), np.argmin(np.abs(xs))
        log(f"  Delta-chi2 at GENIE (1, 1) (grid point ({1 + xs[jx]:.3g}, {1 + ys[jy]:.3g})): {z[jy, jx]:.3g}")
        log(f"  saved {stem}.pdf")

        # 1D profiled intervals of the two scalings, from the same XML's profile scan
        prof = read_profile_points(output_file(run_dir, base_xml + SUFFIX_2D, "PROfile_points.txt"))
        for name in (X2D, Y2D):
            if prof is not None and name in prof:
                log(f"  {name} (1D, profiled over everything else incl. the other scaling):")
                describe_scan(*to_scale(*prof[name], 1.0), log, indent="      ")

    if len(found) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for study, (xs, ys, z) in found.items():
            plot_2d_one(ax, xs, ys, z, STUDY_COLORS[study], [LEVELS_2D[0], LEVELS_2D[2]], ["solid", "dashed"],
                        label=STUDIES[study][0])
        ax.plot(1.0, 1.0, "P", color="tab:red", ms=9, ls="none", label="GENIE (1, 1)")
        ax.plot([], [], "-", color="gray", label="68.3% CL")
        ax.plot([], [], "--", color="gray", label="95% CL")
        ax.set_xlabel(LABEL_X2D)
        ax.set_ylabel(LABEL_Y2D)
        ax.set_title("NC $\\Delta$ radiative 0p vs Np (flat priors)", fontsize=10)
        ax.legend(fontsize=9, loc="upper right")
        fig.tight_layout()
        stem = os.path.join(outdir, "ncdelta_0p_vs_Np_all_studies")
        for ext in ("pdf", "png"):
            fig.savefig(f"{stem}.{ext}", dpi=150)
        plt.close(fig)
        log(f"\nsaved {stem}.pdf")
    return len(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="run_profit.sh run directory (contains one directory per XML)")
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir)
    outdir = os.path.join(run_dir, "plots")
    os.makedirs(outdir, exist_ok=True)

    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log(f"PROfit results in {run_dir}")
    n1 = sum(plot_1d(run_dir, study, param, cfg, outdir, log)
             for study in STUDIES for param, cfg in PARAMS_1D.items())
    n2 = plot_2d(run_dir, outdir, log)
    log(f"\n{n1} Delta-chi2 plots and {n2} 2D surfaces in {outdir}")
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
