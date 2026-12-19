"""Final plots of one run_profit.sh run: Delta-chi2 scans with confidence intervals, and 2D contours.

Reads the PROfit outputs in <run_dir>/<xml_name>/ (one directory per XML, PROfit tag = XML name) and
writes everything to plots/profit/<run_dir name>/ in the repo (or --outdir), plus a text summary of every interval (summary.txt).
Also copies, per XML into <outdir>/<xml_name>/, PROfit's merged histogram arrays (merged_*plots*.jpg) and the
pull-ordered vertical pull plots.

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
2.30 / 4.61 / 5.99 contours (68.3 / 90 / 95% CL, 2 dof), and one overlay of the 90% contours
of every study. Np is on the x axis and 0p on the y axis. As in the historical exclusion plots, each
contour is hatched on its excluded side and the MiniBooNE NC Delta scaling is shown as 1/2/3 sigma bands; the
Delta-chi2 colour map of each study is saved separately (*_dchi2map). The summary also lists the 1D profiled intervals of the two scalings.

Usage:
  python src/plot_profit_results.py <run_dir>
"""

import argparse
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.path as mpath  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline, RegularGridInterpolator  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

# study: (label, baseline XML name)
STUDIES = {
    "open_data": ("Open data", "bagels_full_open_data"),
    "asimov": ("Runs 1-5 Asimov", "bagels_full_pred_asimov"),
    "nuwro": ("NuWro fake data", "bagels_nuwro_fake_data"),
    "gibuu": ("GiBUU fake data", "bagels_gibuu_fake_data"),
}
# summary (overlay) plots are made for each of these study subsets: file-name tag -> studies
SUMMARY_SETS = {
    "all_studies": ["open_data", "asimov", "nuwro", "gibuu"],
    "open_data_asimov": ["open_data", "asimov"],     # without the NuWro and GiBUU fake data
}
STUDY_COLORS = {"open_data": "k", "asimov": "tab:blue", "nuwro": "tab:orange", "gibuu": "tab:green"}

# parameter: XML suffix of its flat-prior test, 1 sigma as a fraction of the nominal, label, short name
PARAMS_1D = {
    "RDecBR1gamma_UBGenie": dict(suffix="_flat_ncdelta", sigma_frac=0.5, short="ncdelta_br",
                                 # published MicroBooNE data result vs x_Delta (shown with open data only)
                                 ref_curves=[("microboone_ncdelta_xdelta_dchi2_WC_Pandora_digitized.csv",
                                              r"$\Delta\chi^2$ digitized data Wire-Cell + Pandora")],
                                 # the overall scale is x_Delta itself: MiniBooNE x_Delta bands as in the 2D plots
                                 miniboone=True,
                                 label=r"NC $\Delta\to N\gamma$ branching-ratio scale (×GENIE)"),
    "NormNCCoh1g": dict(suffix="_flat_nccoh1g", sigma_frac=1.0, short="nc_coh_1g",
                        label=r"NC coherent 1$\gamma$ cross-section scale (×nominal)",
                        # previous MicroBooNE NC coherent 1g search (Pandora): upper limit of 24x the prediction
                        ref_limits=[(24.0, "MicroBooNE Pandora")]),
}
# RDecBR1gamma_UBGenie: the universe weights of radiative events at theta = -3..3 are 0, 0, 0.5, 1, 1.5,
# 2, 2.5, so the BR is clamped at 0 for theta <= -2; scan points below scale 0 are dropped.

SUFFIX_2D = "_ncdelta_0pNp"
# The surface is scanned with --xvar NormNCDeltaRad0p --yvar NormNCDeltaRadNp; it is plotted transposed, with Np
# on the x axis and 0p on the y axis (as in the historical plots).
X2D, Y2D = "NormNCDeltaRadNp", "NormNCDeltaRad0p"   # plotted x and y; scale = 1 + theta
LABEL_X2D = r"NC $\Delta$ radiative scale, true Np (×GENIE)"
LABEL_Y2D = r"NC $\Delta$ radiative scale, true 0p (×GENIE)"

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

def cl_label_x(xmax, ref_limits):
    """x of the right-aligned CL-level labels: the right edge, or just left of the leftmost reference limit."""
    return min([xmax] + [x - 0.015 * xmax for x, _ in ref_limits or []])


def draw_ref_curves(ax, ref_curves):
    """Digitized published Delta-chi2 curves (csv in small_data_files with columns x_delta,dchi2)."""
    for name, label in ref_curves or []:
        path = os.path.join(SMALL_DATA_DIR, name)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
        assert lines[0].strip() == "x_delta,dchi2", lines[0]
        x, y = np.loadtxt(lines[1:], delimiter=",", unpack=True)
        ax.plot(x, y, "-.", color=DIGITIZED_COLOR, lw=2.0, zorder=2, label=label)


def draw_miniboone_1d(ax):
    """MiniBooNE x_Delta = 3.18 +- 2.18/4.8 1/2/3 sigma bands (as draw_miniboone, for the overall scale)."""
    for n in (3, 2, 1):
        ax.axvspan(MINIBOONE_X_DELTA - n * MINIBOONE_X_DELTA_ERR, MINIBOONE_X_DELTA + n * MINIBOONE_X_DELTA_ERR,
                   color=MINIBOONE_COLORS[n], lw=0, zorder=0)
    return [mpatches.Patch(fc=MINIBOONE_COLORS[n], label=f"MiniBooNE {n}$\\sigma$") for n in (1, 2, 3)]


def legend_with(ax, extra_handles, **kw):
    """Legend with extra handles; with extra handles (MiniBooNE bands) the legend is long, so it goes outside the
    axes on the right (the figure is widened to keep the axes size)."""
    handles, _ = ax.get_legend_handles_labels()
    if extra_handles:
        fig = ax.get_figure()
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + 3.6, h)
        kw = dict(kw, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.legend(handles=handles + list(extra_handles or []), **kw)


def draw_ref_limits(ax, ref_limits, ymax=9.0):
    """Previous 90% CL upper limits: dashed vertical line with a leftward arrow, a label, and a point where it
    crosses the 90% CL (1 dof) Delta-chi2 line."""
    for x, label in ref_limits or []:
        ax.axvline(x, color="tab:brown", ls="--", lw=1.6, zorder=1)
        ax.plot([x], [LEVELS_1D[1][0]], "o", color="tab:brown", ms=8, zorder=6)
        xr = ax.get_xlim()
        dx = 0.12 * (xr[1] - xr[0])
        ax.annotate("", xy=(x - dx, 0.17 * ymax), xytext=(x, 0.17 * ymax),
                    arrowprops=dict(arrowstyle="-|>", color="tab:brown", lw=1.6))
        ax.text(x - 0.01 * (xr[1] - xr[0]), 0.18 * ymax, f"{label}\nFC 90% CL: < {x:g}", color="tab:brown", ha="right",
                va="bottom", fontsize=9, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))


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
    xmax = max([xmax] + [x + 1.0 for x, _ in cfg.get("ref_limits") or []])
    xs = np.linspace(0.0, xmax, 500)
    ax.plot(xs, ((xs - 1.0) / cfg["sigma_frac"]) ** 2, "--", color="tab:gray", lw=1.5,
            label=rf"Gaussian prior alone ($\sigma$ = {cfg['sigma_frac']:.0%})")

    for (level, cl), color in zip(LEVELS_1D, ["tab:green", "tab:orange", "tab:purple"]):
        ax.axhline(level, color=color, ls=":", lw=1)
        ax.text(cl_label_x(xmax, cfg.get("ref_limits")), level, f" {cl} ", color=color, va="bottom", ha="right",
                fontsize=9, zorder=5,
                bbox=dict(fc="w", ec="none", alpha=0.8, pad=0.5))
    ax.axvline(1.0, color="k", lw=0.8, alpha=0.4)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, 9.0)
    ax.set_xlabel(cfg["label"])
    ax.set_ylabel(r"$\Delta\chi^2$ (profiled over all other parameters)")
    draw_ref_limits(ax, cfg.get("ref_limits"))
    if study == "open_data":
        draw_ref_curves(ax, cfg.get("ref_curves"))
    mb = draw_miniboone_1d(ax) if cfg.get("miniboone") else []
    ax.set_title(f"{label}: {param}", fontsize=10)
    legend_with(ax, mb, fontsize=9, loc="upper right")
    fig.tight_layout()
    stem = os.path.join(outdir, f"dchi2_{cfg['short']}_{study}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=150)
    plt.close(fig)
    log(f"  saved {stem}.pdf")
    return True


def plot_1d_all_studies(scans_by_study, sigma_frac, xlabel, title, stem, log, ref_limits=None, ref_curves=None,
                        miniboone=False):
    """Overlay of the flat-prior posteriors of several studies; scans_by_study: {study: (theta, dchi2)}.
    sigma_frac = None: no Gaussian prior reference curve."""
    if len(scans_by_study) < 2:
        return False
    fig, ax = plt.subplots(figsize=(7, 5))
    xmax = 0.0
    for study, (theta, dchi2) in scans_by_study.items():
        scale, d = to_scale(theta, dchi2, sigma_frac or 1.0)
        xd, yd = smooth_curve(scale, d)
        best = xd[int(np.argmin(yd))]
        col = STUDY_COLORS[study]
        ax.plot(scale, d, "o", color=col, ms=3)
        ax.plot(xd, yd, "-", color=col, lw=1.6, label=f"{STUDIES[study][0]} (best fit {best:.2f})")
        xmax = max(xmax, scale[-1])
    xmax = max([xmax] + [x + 1.0 for x, _ in ref_limits or []])
    if sigma_frac is not None:
        xs = np.linspace(0.0, xmax, 500)
        ax.plot(xs, ((xs - 1.0) / sigma_frac) ** 2, "--", color="tab:gray", lw=1.5,
                label=rf"Gaussian prior alone ($\sigma$ = {sigma_frac:.0%}), for reference")
    for level, cl in LEVELS_1D:
        ax.axhline(level, color="k", ls=":", lw=0.8, alpha=0.6)
        ax.text(cl_label_x(xmax, ref_limits), level, f" {cl} ", color="0.3", va="bottom", ha="right",
                fontsize=9, zorder=5,
                bbox=dict(fc="w", ec="none", alpha=0.8, pad=0.5))
    ax.axvline(1.0, color="k", lw=0.8, alpha=0.4)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, 9.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\Delta\chi^2$ (profiled over all other parameters)")
    draw_ref_limits(ax, ref_limits)
    if "open_data" in scans_by_study:
        draw_ref_curves(ax, ref_curves)
    mb = draw_miniboone_1d(ax) if miniboone else []
    ax.set_title(title, fontsize=10)
    legend_with(ax, mb, fontsize=9, loc="upper right")
    save(fig, stem)
    log(f"saved {stem}.pdf")
    return True


def plot_1d_flat_overlays(run_dir, outdir, log):
    log("")
    n = 0
    for param, cfg in PARAMS_1D.items():
        scans = {}
        for study, (_, base_xml) in STUDIES.items():
            flat = read_profile_points(output_file(run_dir, base_xml + cfg["suffix"], "PROfile_points.txt"))
            if flat is not None and param in flat:
                scans[study] = flat[param]
        for tag, studies in SUMMARY_SETS.items():
            sub = {k: v for k, v in scans.items() if k in studies}
            n += plot_1d_all_studies(sub, cfg["sigma_frac"], cfg["label"], f"{param}: flat-prior posteriors",
                                     os.path.join(outdir, f"dchi2_{cfg['short']}_{tag}_flat"), log,
                                     ref_limits=cfg.get("ref_limits"), ref_curves=cfg.get("ref_curves"),
                                     miniboone=cfg.get("miniboone", False))
    for param, short, label in ((X2D, "ncdelta_Np", LABEL_X2D), (Y2D, "ncdelta_0p", LABEL_Y2D)):
        scans = {}
        for study, (_, base_xml) in STUDIES.items():
            prof = read_profile_points(output_file(run_dir, base_xml + SUFFIX_2D, "PROfile_points.txt"))
            if prof is not None and param in prof:
                scans[study] = prof[param]
        for tag, studies in SUMMARY_SETS.items():
            sub = {k: v for k, v in scans.items() if k in studies}
            n += plot_1d_all_studies(sub, None, label,
                                     f"{param}: flat prior, profiled over the other scaling and all other parameters",
                                     os.path.join(outdir, f"dchi2_{short}_{tag}_flat"), log)
    return n


# ---------------------------------------------------------------------------- PROfit plots

# PROfit outputs copied per XML: the merged histogram arrays (from src/pdf_grid.py in run_profit.sh) and the
# pull-ordered vertical pull plots.
COPY_PATTERNS = ["merged_plots.jpg", "merged_hist_plots.jpg", "merged_hist_plots_legacypostfiterror.jpg",
                 "{xml}_v1_PROfile_vertical_pullordered.pdf",
                 "{xml}_legacypostfiterror_PROfile_vertical_pullordered.pdf",
                 "{xml}_v1_PROfile_postfit_covariance_pulls.pdf"]

# Single pages pulled out of the spline + covariance fit's covariance pull PDF (cropped to the drawn area): the
# per-systematic leading-mode pulls and the per-systematic shares of the covariance pull chi^2, each the first
# page (top 25 systematics). Pages are found by their title text, since the number of mode/bin pages varies.
COV_PULL_PAGES = {"cov_syst_pulls": "pull", "cov_syst_chi2_share": "chi2"}


def extract_cov_pull_pages(pdf_path, dst_stem, log):
    import subprocess
    import pypdf
    reader = pypdf.PdfReader(pdf_path)
    found = {}
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if "Covariance systematics 0" not in text:
            continue
        kind = "chi2" if "χ" in text else "pull"
        found.setdefault(kind, i)
    for suffix, kind in COV_PULL_PAGES.items():
        if kind not in found:
            log(f"  {os.path.basename(pdf_path)}: no '{kind}' covariance systematics page found")
            continue
        i = found[kind]
        # PROfit pages are rotated with an offset crop box: flatten the page first, then crop to the drawn area
        flat = f"{dst_stem}_{suffix}.tmp.pdf"
        subprocess.run(["pdftocairo", "-pdf", "-f", str(i + 1), "-l", str(i + 1), pdf_path, flat], check=True)
        bbox = subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=bbox", flat],
                              capture_output=True, text=True).stderr
        hires = [ln for ln in bbox.splitlines() if ln.startswith("%%HiResBoundingBox:")]
        page = pypdf.PdfReader(flat).pages[0]
        if hires:
            x0, y0, x1, y1 = (float(v) for v in hires[0].split()[1:])
            pad = 4
            page.mediabox = page.cropbox = pypdf.generic.RectangleObject([x0 - pad, y0 - pad, x1 + pad, y1 + pad])
        writer = pypdf.PdfWriter()
        writer.add_page(page)
        with open(f"{dst_stem}_{suffix}.pdf", "wb") as f:
            writer.write(f)
        os.remove(flat)


def copy_profit_plots(run_dir, outdir, log):
    n = 0
    for xml in sorted(os.listdir(run_dir)):
        src_dir = os.path.join(run_dir, xml)
        if not (os.path.isdir(src_dir) and xml.startswith("bagels_")):
            continue
        names = sorted(pat.format(xml=xml) for pat in COPY_PATTERNS)
        names = [nm for nm in names if os.path.exists(os.path.join(src_dir, nm))]
        if not names:
            continue
        dst_dir = os.path.join(outdir, xml)
        os.makedirs(dst_dir, exist_ok=True)
        for nm in names:
            shutil.copy2(os.path.join(src_dir, nm), os.path.join(dst_dir, nm))
        n += len(names)
        cov_pdf = f"{xml}_v1_PROfile_postfit_covariance_pulls.pdf"
        if cov_pdf in names:
            extract_cov_pull_pages(os.path.join(src_dir, cov_pdf), os.path.join(dst_dir, f"{xml}_v1"), log)
    log(f"\ncopied {n} PROfit histogram-array, pull and covariance pull plots to {outdir}/<xml name>/")


# ---------------------------------------------------------------------------- 2D plots

# MiniBooNE NC Delta radiative scaling band, as in the historical 2D exclusion plots
# (exclusion_plots_2d_v12_1d_profiles.ipynb): MiniBooNE 2021 (PRD 103, 052002, 200 < E_nu^QE < 1250 MeV,
# neutrino + antineutrino mode) x_Delta = 3.18 +- 2.18/4.8, with the overall scaling the MicroBooNE true
# Np / 0p mix (35 MeV proton threshold) of the historical analysis: x_Delta = 0.5275 x_Np + 0.4725 x_0p.
MINIBOONE_X_DELTA, MINIBOONE_X_DELTA_ERR = 3.18, 2.18 / 4.8
MINIBOONE_NP_FRAC, MINIBOONE_0P_FRAC = 0.5275392317285588, 0.472460768271441
MINIBOONE_COLORS = {3: "#FFFB2B", 2: "#FFDE21", 1: "#FFBD17"}   # n sigma -> color (yellow, orange, gold)
HATCH_WIDTH_FRAC = 0.035   # width of the hatched band on the excluded side, as a fraction of the axis range
HATCH_GRID = 600           # fine grid (per axis) the hatched bands are built on

# Published MicroBooNE WC+Pandora 90% CL Feldman-Cousins exclusion and sensitivity (6.80e20 POT data / Asimov),
# digitized from the paper figures; excluded side = away from the origin. (file, label, line style)
SMALL_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "small_data_files")
DIGITIZED = [
    ("microboone_ncdelta_0p_Np_90CL_FC_WC_Pandora_digitized.csv", "90% FC digitized data Wire-Cell + Pandora", "-."),
    ("microboone_ncdelta_0p_Np_90CL_FC_WC_Pandora_sensitivity_digitized.csv",
     "90% FC digitized sensitivity Wire-Cell + Pandora", "--"),
]
DIGITIZED_COLOR = "tab:purple"


def draw_miniboone(ax, xlim, ylim):
    gx, gy = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 400))
    nsig = np.abs(MINIBOONE_NP_FRAC * gx + MINIBOONE_0P_FRAC * gy - MINIBOONE_X_DELTA) / MINIBOONE_X_DELTA_ERR
    for n in (3, 2, 1):
        ax.contourf(gx, gy, nsig, [0, n], colors=[MINIBOONE_COLORS[n]], zorder=0)
    return [mpatches.Patch(fc=MINIBOONE_COLORS[n], label=f"MiniBooNE {n}$\\sigma$") for n in (1, 2, 3)]


def hatch_excluded_mask(ax, fx, fy, excluded, color):
    """Hatch a band of uniform width on the excluded side of the boundary of `excluded` (a boolean mask on the
    fine grid fy x fx): every excluded point closer than HATCH_WIDTH_FRAC (axis fraction) to an allowed point.
    Needs no contour orientation."""
    if excluded.all() or not excluded.any():
        return
    dist = distance_transform_edt(excluded) / (len(fx) - 1)   # same sampling on both axes -> axis fraction
    band = (excluded & (dist < HATCH_WIDTH_FRAC)).astype(float)
    with plt.rc_context({"hatch.color": color, "hatch.linewidth": 1.0}):
        ax.contourf(fx, fy, band, [0.5, 1.5], colors="none", hatches=["////"], zorder=2)


def fine_grid(xlim, ylim):
    return np.linspace(*xlim, HATCH_GRID), np.linspace(*ylim, HATCH_GRID)


def draw_excluded_hatch(ax, sx, sy, z, level, color, xlim, ylim):
    """Hatched band on the excluded side (Delta-chi2 > level) of the level contour of the surface, from a fine
    bilinear interpolation of it."""
    fx, fy = fine_grid(xlim, ylim)
    zf = RegularGridInterpolator((sy, sx), z, method="linear", bounds_error=False, fill_value=None)(
        np.stack(np.meshgrid(fy, fx, indexing="ij"), axis=-1))
    hatch_excluded_mask(ax, fx, fy, zf > level, color)


def draw_digitized(ax, xlim, ylim):
    """The digitized published 90% CL contours (lines from the Np axis to the 0p axis), each hatched on its
    excluded side. Returns their legend handles (missing files are skipped)."""
    handles = []
    for name, label, ls in DIGITIZED:
        path = os.path.join(SMALL_DATA_DIR, name)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            lines = [ln for ln in f if ln.strip() and not ln.startswith("#")]
        assert lines[0].strip() == "x_Np,x_0p", lines[0]
        x, y = np.loadtxt(lines[1:], delimiter=",", unpack=True)
        ax.plot(x, y, ls, color=DIGITIZED_COLOR, lw=2.0, zorder=3)
        fx, fy = fine_grid(xlim, ylim)
        gx, gy = np.meshgrid(fx, fy)
        allowed = mpath.Path(np.column_stack([np.r_[0.0, x], np.r_[0.0, y]])).contains_points(
            np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        hatch_excluded_mask(ax, fx, fy, ~allowed, DIGITIZED_COLOR)
        handles.append(mlines.Line2D([], [], color=DIGITIZED_COLOR, ls=ls, lw=2, label=label))
    return handles


def contour_lines(ax, sx, sy, z, levels, styles, color, lw=2.0):
    return ax.contour(sx, sy, z, levels=levels, colors=[color], linestyles=styles, linewidths=lw, zorder=3)


def finish_2d_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(LABEL_X2D)
    ax.set_ylabel(LABEL_Y2D)


def genie_marker(ax):
    return ax.scatter([1.0], [1.0], marker="*", s=260, color="tab:blue", edgecolors="k", zorder=10,
                      label="GENIE prediction (1, 1)")


def save(fig, stem):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=150)
    plt.close(fig)


def plot_2d(run_dir, outdir, log):
    found = {}
    for study, (label, base_xml) in STUDIES.items():
        xml = base_xml + SUFFIX_2D
        surf = read_surface(output_file(run_dir, xml, "surface.txt"))
        if surf is None:
            continue
        xs0p, ysNp, z0 = surf          # PROfit x = 0p, y = Np; transpose to plot Np on x and 0p on y
        xs, ys, z = ysNp, xs0p, z0.T
        sx, sy = 1.0 + xs, 1.0 + ys    # scale = 1 + theta
        found[study] = (sx, sy, z)
        xlim, ylim = (sx[0], sx[-1]), (sy[0], sy[-1])
        iy, ix = np.unravel_index(np.argmin(z), z.shape)
        best = (sx[ix], sy[iy])
        log(f"\n{label}: NC Delta radiative 0p vs Np (2D surface, {len(xs)} x {len(ys)} grid)")

        # exclusion style: MiniBooNE bands, 68.3 / 90 / 95% CL contours hatched on the excluded side
        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        mb_handles = draw_miniboone(ax, xlim, ylim)
        styles = ["solid", "dashed", "dotted"]
        contour_lines(ax, sx, sy, z, [lv for lv, _ in LEVELS_2D], styles, "k")
        for lv, _ in LEVELS_2D:
            draw_excluded_hatch(ax, sx, sy, z, lv, "k", xlim, ylim)
        dig = draw_digitized(ax, xlim, ylim)
        bf = ax.scatter([best[0]], [best[1]], marker="X", s=90, color="k", zorder=10, label="best fit")
        gm = genie_marker(ax)
        cl_handles = [mlines.Line2D([], [], color="k", ls=st, lw=2, label=f"{cl} CL") for (_, cl), st in zip(LEVELS_2D, styles)]
        ax.legend(handles=cl_handles + [bf] + dig + [gm] + mb_handles, fontsize=8.5,
                  loc="upper right", framealpha=0.9)
        finish_2d_axes(ax, xlim, ylim)
        ax.set_title(f"{label} (flat priors on both scalings, 2 dof Wilks)", fontsize=10)
        stem = os.path.join(outdir, f"ncdelta_0p_vs_Np_{study}")
        save(fig, stem)

        # Delta-chi2 map
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        mesh = ax.pcolormesh(sx, sy, np.minimum(z, 25.0), cmap="viridis_r", shading="nearest")
        fig.colorbar(mesh, ax=ax, label=r"$\Delta\chi^2$ (capped at 25)")
        cs = contour_lines(ax, sx, sy, z, [lv for lv, _ in LEVELS_2D], styles, "w", lw=1.6)
        ax.clabel(cs, fmt={lv: cl for lv, cl in LEVELS_2D}, fontsize=8)
        ax.scatter([best[0]], [best[1]], marker="X", s=90, color="w", zorder=10, label="best fit")
        genie_marker(ax)
        ax.legend(fontsize=9, loc="upper right")
        finish_2d_axes(ax, xlim, ylim)
        ax.set_title(f"{label} (flat priors on both scalings)", fontsize=10)
        save(fig, stem + "_dchi2map")

        log(f"  best fit (Np, 0p) scale = ({best[0]:.3g}, {best[1]:.3g})")
        jy, jx = np.argmin(np.abs(ys)), np.argmin(np.abs(xs))
        log(f"  Delta-chi2 at GENIE (1, 1) (grid point ({1 + xs[jx]:.3g}, {1 + ys[jy]:.3g})): {z[jy, jx]:.3g}")
        log(f"  saved {stem}.pdf and {stem}_dchi2map.pdf")

        # 1D profiled intervals of the two scalings, from the same XML's profile scan
        prof = read_profile_points(output_file(run_dir, base_xml + SUFFIX_2D, "PROfile_points.txt"))
        for name in (Y2D, X2D):
            if prof is not None and name in prof:
                log(f"  {name} (1D, profiled over everything else incl. the other scaling):")
                describe_scan(*to_scale(*prof[name], 1.0), log, indent="      ")

    for tag, studies in SUMMARY_SETS.items():
        plot_2d_overlay({k: v for k, v in found.items() if k in studies}, outdir, tag, log)
    return len(found)


def plot_2d_overlay(found, outdir, tag, log):
    if len(found) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 6.0))
        sx0, sy0, _ = next(iter(found.values()))
        xlim, ylim = (sx0[0], sx0[-1]), (sy0[0], sy0[-1])
        mb_handles = draw_miniboone(ax, xlim, ylim)
        handles = []
        for study, (sx, sy, z) in found.items():
            col = STUDY_COLORS[study]
            contour_lines(ax, sx, sy, z, [LEVELS_2D[1][0]], ["solid"], col)
            draw_excluded_hatch(ax, sx, sy, z, LEVELS_2D[1][0], col, xlim, ylim)
            iy, ix = np.unravel_index(np.argmin(z), z.shape)
            ax.scatter([sx[ix]], [sy[iy]], marker="X", s=70, color=col, zorder=10)
            handles.append(mlines.Line2D([], [], color=col, lw=2, marker="X", ms=7, label=STUDIES[study][0]))
        dig = draw_digitized(ax, xlim, ylim)
        gm = genie_marker(ax)
        ax.legend(handles=handles + dig + [gm] + mb_handles, fontsize=8.5, loc="upper right",
                  framealpha=0.9)
        finish_2d_axes(ax, xlim, ylim)
        ax.set_title(f"NC $\\Delta$ radiative 0p vs Np, {LEVELS_2D[1][1]} CL (flat priors, 2 dof Wilks; X = best fit)",
                     fontsize=9.5)
        stem = os.path.join(outdir, f"ncdelta_0p_vs_Np_{tag}")
        save(fig, stem)
        log(f"\nsaved {stem}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="run_profit.sh run directory (contains one directory per XML)")
    ap.add_argument("--outdir", default=None,
                    help="where to write the plots and summary.txt (default: plots/profit/<run_dir name> in the repo)")
    args = ap.parse_args()
    run_dir = os.path.abspath(args.run_dir.rstrip("/"))
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outdir = args.outdir or os.path.join(repo_dir, "plots", "profit", os.path.basename(run_dir))
    os.makedirs(outdir, exist_ok=True)

    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log(f"PROfit results in {run_dir}")
    n1 = sum(plot_1d(run_dir, study, param, cfg, outdir, log)
             for study in STUDIES for param, cfg in PARAMS_1D.items())
    n2 = plot_2d(run_dir, outdir, log)
    n1 += plot_1d_flat_overlays(run_dir, outdir, log)
    copy_profit_plots(run_dir, outdir, log)
    log(f"\n{n1} Delta-chi2 plots and {n2} 2D surfaces in {outdir}")
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
