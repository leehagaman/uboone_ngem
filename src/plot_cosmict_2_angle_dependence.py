"""Angle dependence of the wc_cosmict_2_dQ_dx_end data/MC disagreement, for stopping muon-like tracks
(wc_cosmict_2_particle_type == 13 and wc_cosmict_2_flag_inside == 1), after the WC generic preselection:

1. <out_dir>/composition_by_angle_to_drift_stopping_muons.{pdf,png}: one panel per region of the angle α between
   the tagged track and the drift direction, with the prediction stacked by event origin and area-normalized to the
   data in each panel (shape only, stat. errors only).
2. <out_dir>/angle_slices_full_systematics_stopping_muons.{pdf,png}: the same regions joined end to end into one
   histogram, through make_histogram_plot with the full reweightable + DetVar systematics (so the χ² includes the
   correlations between slices).

The code is taken from ipynb_notebooks/cosmict_2_dQ_dx_end_study.ipynb (sections 3a and 5), which has the details.

Usage:
    python src/plot_cosmict_2_angle_dependence.py [--out-dir plots/bdt_var_p_values]
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.file_locations import intermediate_files_location
from src.plot_helpers import make_histogram_plot
from src.signal_categories import del1g_detailed_category_queries

plt.rcParams.update({"font.size": 12})

# α regions (degrees), the same in both plots
ANGLE_EDGES = [0, 30, 50, 70, 90]
STOPPING_CUT = (pl.col("wc_cosmict_2_particle_type") == 13) & (pl.col("wc_cosmict_2_flag_inside") == 1)
STOPPING_TEXT = "stopping muon-like: wc_cosmict_2_particle_type == 13 and wc_cosmict_2_flag_inside == 1"

# same open-data prediction samples as plot_many_variables.py
PRED_FILETYPES = ["nu_overlay", "nue_overlay", "dirt_overlay", "ext", "nc_pi0_overlay", "numucc_pi0_overlay",
                  "ncdeltarad_overlay", "NC_coherent_1g_reweighted", "numucc_rad_corr_sim"]

PRESEL_PATH = f"{intermediate_files_location}/presel_df_train_vars.parquet"
DETVAR_PATH = f"{intermediate_files_location}/detvar_presel_df_train_vars.parquet"


def angle_to_drift_expr():
    """Angle (deg) between the cosmic-tagger-2 track and the drift direction x: cos α = |sin θ cos φ|."""
    th, ph = np.radians(1) * pl.col("wc_cosmict_2_theta"), np.radians(1) * pl.col("wc_cosmict_2_phi")
    return (th.sin() * ph.cos()).abs().clip(0, 1).arccos() * 180 / np.pi


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", dpi=150)
    print(f"saved {out_dir / name}.pdf")


# ---------------------------------------------------------------------------------------------------------------
# 1. per-angle composition panels (shape only)
# ---------------------------------------------------------------------------------------------------------------

BINS = np.round(np.arange(0.5, 3.5001, 0.1), 2)
CENTERS = 0.5 * (BINS[1:] + BINS[:-1])
DIP = (1.5, 1.8)
BUMP = (2.0, 2.4)
CORE = (0.8, 3.2)
ORIGINS = ["νμ CC in-FV", "other ν in-FV", "ν out-FV", "dirt", "overlay, cosmic-dominated", "EXT (beam-off data)"]
ORIGIN_COLORS = dict(zip(ORIGINS, ["xkcd:sky blue", "xkcd:light orange", "xkcd:lavender", "xkcd:brown", "xkcd:grey", "xkcd:green"]))


def load_composition_df():
    cols = ["wc_cosmict_2_filled", "wc_cosmict_2_dQ_dx_end", "wc_cosmict_2_theta", "wc_cosmict_2_phi",
            "wc_cosmict_2_particle_type", "wc_cosmict_2_flag_inside", "filetype", "wc_net_weight_open_data",
            "wc_match_completeness_energy", "wc_truth_energyInside", "wc_truth_inFV", "wc_truth_numuCC"]
    df = pl.read_parquet(PRESEL_PATH, columns=cols)
    df = df.filter((pl.col("wc_cosmict_2_filled") == 1) & pl.col("filetype").is_in(PRED_FILETYPES + ["data"]))
    # overlay events whose reconstructed activity is <10% matched to the true neutrino energy deposit are
    # "cosmic-dominated" (the Wire-Cell cosmic definition), so the tagged track is a data cosmic
    cosmic_dominated = (pl.col("wc_truth_energyInside") <= 0) | (pl.col("wc_match_completeness_energy") < 0.1 * pl.col("wc_truth_energyInside"))
    return df.with_columns(
        pl.when(pl.col("filetype") == "data").then(pl.lit("data"))
        .when(pl.col("filetype") == "ext").then(pl.lit("EXT (beam-off data)"))
        .when(cosmic_dominated).then(pl.lit("overlay, cosmic-dominated"))
        .when(pl.col("filetype") == "dirt_overlay").then(pl.lit("dirt"))
        .when(~pl.col("wc_truth_inFV")).then(pl.lit("ν out-FV"))
        .when(pl.col("wc_truth_numuCC")).then(pl.lit("νμ CC in-FV"))
        .otherwise(pl.lit("other ν in-FV"))
        .alias("origin"),
        angle_to_drift_expr().alias("angle_to_drift"),
    )


def weights(d):
    if d.height and d.get_column("filetype")[0] != "data":
        return d.get_column("wc_net_weight_open_data").to_numpy().astype(float)
    return np.ones(d.height)


def hist(d):
    x, ww = d.get_column("wc_cosmict_2_dQ_dx_end").to_numpy().astype(float), weights(d)
    return np.histogram(x, bins=BINS, weights=ww)[0], np.histogram(x, bins=BINS, weights=ww ** 2)[0]


def window_frac(d, lo, hi):
    """Weighted fraction of the CORE events in [lo, hi), with its stat. error."""
    x, ww = d.get_column("wc_cosmict_2_dQ_dx_end").to_numpy().astype(float), weights(d)
    core = (x >= CORE[0]) & (x < CORE[1])
    inw = core & (x >= lo) & (x < hi)
    W, Win = ww[core].sum(), ww[inw].sum()
    if W <= 0:
        return np.nan, np.nan
    f = Win / W
    var_in, var_out = (ww[inw] ** 2).sum(), (ww[core & ~inw] ** 2).sum()
    return f, np.sqrt((1 - f) ** 2 * var_in + f ** 2 * var_out) / W


def stack_on_axes(ax, axr, d_data, d_pred):
    core = (CENTERS >= CORE[0]) & (CENTERS < CORE[1])
    hd, _ = hist(d_data)
    hs = {o: hist(d_pred.filter(pl.col("origin") == o)) for o in ORIGINS}
    tot = sum(h for h, _ in hs.values())
    tot2 = sum(h2 for _, h2 in hs.values())
    scale = hd[core].sum() / tot[core].sum()
    bottom = np.zeros(len(CENTERS))
    for o in ORIGINS:
        h = hs[o][0] * scale
        ax.bar(CENTERS, h, width=np.diff(BINS), bottom=bottom, color=ORIGIN_COLORS[o], label=o, align="center")
        bottom += h
    tot, tot2 = tot * scale, tot2 * scale ** 2
    ax.errorbar(CENTERS, hd, yerr=np.sqrt(hd), fmt="o", color="k", ms=2.5, label="data")
    r = np.divide(hd, tot, out=np.ones_like(hd), where=tot > 0)
    rerr = np.divide(np.sqrt(hd), tot, out=np.zeros_like(hd), where=tot > 0)
    rel = np.divide(np.sqrt(tot2), tot, out=np.zeros_like(tot), where=tot > 0)
    axr.fill_between(BINS, np.r_[1 - rel, 1 - rel[-1]], np.r_[1 + rel, 1 + rel[-1]], step="post", color="grey", alpha=0.3)
    axr.errorbar(CENTERS, r, yerr=rerr, fmt="o", color="k", ms=2.5)
    axr.axhline(1, color="k", lw=0.5)
    axr.set_ylim(0.3, 2.2)
    for lo, hi, c in [(*DIP, "C0"), (*BUMP, "C3")]:
        for a in (ax, axr):
            a.axvspan(lo, hi, color=c, alpha=0.08)
    return scale


def angle_panels(df, out_dir, name, extra_cut=None, extra_cut_text=None):
    data, pred = df.filter(pl.col("origin") == "data"), df.filter(pl.col("origin") != "data")
    regions = list(zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:]))
    fig, axes = plt.subplots(2, len(regions), figsize=(4.6 * len(regions), 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05, "wspace": 0.25})
    common = "Preselection, open data, wc_cosmict_2_filled == 1"
    if extra_cut_text:
        common += ", " + extra_cut_text
    fig.suptitle(common + "\n"
                 "Panels: α = angle between the cosmic-tagger-2 track and the drift direction x = "
                 "arccos(|sin θ · cos φ|),  θ = wc_cosmict_2_theta (deg from beam),  φ = wc_cosmict_2_phi (deg)\n"
                 "α = 0°: track along the drift;  α = 90°: track parallel to the wire planes",
                 fontsize=11, y=1.04)
    for k, (lo, hi) in enumerate(regions):
        sel = (pl.col("angle_to_drift") >= lo) & (pl.col("angle_to_drift") < hi)
        if extra_cut is not None:
            sel = sel & extra_cut
        d_data, d_pred = data.filter(sel), pred.filter(sel)
        scale = stack_on_axes(axes[0, k], axes[1, k], d_data, d_pred)
        fd, ed = window_frac(d_data, *BUMP)
        fp, ep = window_frac(d_pred, *BUMP)
        axes[0, k].set_title(f"{lo:.0f}° ≤ α < {hi:.0f}°\n{d_data.height} data events, pred × {scale:.2f}\n"
                             f"excess-window frac. data/pred = {fd / fp:.2f} ± {np.hypot(ed / fp, fd * ep / fp ** 2):.2f}", fontsize=10)
        axes[1, k].set_xlabel("wc_cosmict_2_dQ_dx_end")
    axes[0, 0].set_ylabel("events")
    axes[1, 0].set_ylabel("data / pred\n(shape only)")
    axes[0, -1].legend(fontsize=7, loc="upper right")
    save(fig, out_dir, name)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# 2. angle slices joined into one histogram, with full systematics
# ---------------------------------------------------------------------------------------------------------------

SLICE_LO, SLICE_HI, SLICE_STEP = 0.6, 3.0, 0.2  # dQ/dx bins within each slice
SLICE_WIDTH = SLICE_HI - SLICE_LO
SLICED_VAR = "cosmict_2_dQ_dx_end_angle_slices"
N_SLICES = len(ANGLE_EDGES) - 1
_within = np.round(np.arange(SLICE_LO, SLICE_HI + 1e-9, SLICE_STEP), 6)
SLICE_BINS = np.unique(np.round(np.concatenate([_within + k * SLICE_WIDTH for k in range(N_SLICES)]), 6))


def add_sliced_var(d):
    """Slice k holds wc_cosmict_2_dQ_dx_end (clipped to the slice range) + k * SLICE_WIDTH for tracks with α in region k."""
    alpha = angle_to_drift_expr()
    k = pl.lit(None, dtype=pl.Float64)
    for i, (lo, hi) in enumerate(zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:])):
        upper = (alpha <= hi) if i == N_SLICES - 1 else (alpha < hi)
        k = pl.when((alpha >= lo) & upper).then(pl.lit(float(i))).otherwise(k)
    x = pl.col("wc_cosmict_2_dQ_dx_end").cast(pl.Float64).clip(SLICE_LO, SLICE_HI - 1e-6)
    return d.with_columns(pl.when(pl.col("wc_cosmict_2_filled") == 1).then(x + k * SLICE_WIDTH).otherwise(None).alias(SLICED_VAR))


def load_sliced_dfs():
    presel_schema = pl.read_parquet_schema(PRESEL_PATH)
    detvar_schema = pl.read_parquet_schema(DETVAR_PATH)
    # the same base columns plot_many_variables.py loads, plus the cosmic-tagger-2 columns used here
    category_columns = set()
    for query in del1g_detailed_category_queries:
        category_columns |= set(eval(query, {"pl": pl, "__builtins__": {}}).meta.root_names())
    base_columns = (
        {"filename", "run", "subrun", "event", "filetype", "vartype",
         "wc_net_weight_open_data", "wc_net_weight", "wc_net_weight_sce_recomb2", "pandora_weightTune",
         "normal_overlay", "del1g_overlay", "iso1g_overlay",
         "wc_cosmict_2_filled", "wc_cosmict_2_theta", "wc_cosmict_2_phi", "wc_cosmict_2_dQ_dx_end",
         "wc_cosmict_2_particle_type", "wc_cosmict_2_flag_inside"}
        | {c for c in list(presel_schema) + list(detvar_schema) if c.startswith(("norm_goal_pot_", "normalizing_run_period_"))}
        | category_columns
    )

    def read(path, schema):
        d = add_sliced_var(pl.read_parquet(path, columns=[c for c in schema if c in base_columns]))
        return d.filter(pl.col(SLICED_VAR).is_not_null())

    weights_df = pl.read_parquet(f"{intermediate_files_location}/presel_weights_df.parquet")
    return read(PRESEL_PATH, presel_schema), read(DETVAR_PATH, detvar_schema), weights_df


def sliced_plot(full_df, full_detvar_df, weights_df, cut, cut_text, selname, out_dir, name):
    d, dv = full_df.filter(cut), full_detvar_df.filter(cut)
    info = make_histogram_plot(
        pred_sel_df=d.filter(pl.col("filetype").is_in(PRED_FILETYPES)), data_sel_df=d.filter(pl.col("filetype") == "data"),
        bins=SLICE_BINS, include_overflow=False, include_underflow=False, log_y=False, include_legend=False,
        var=SLICED_VAR, display_var="wc_cosmict_2_dQ_dx_end, in slices of α (angle to drift)",
        title=f"Preselection, wc_cosmict_2_filled == 1{cut_text}", selname=selname,
        include_ratio=True, include_decomposition=True, include_sys_breakdown_panels=True, include_detvar_variation_panels=True,
        use_rw_systematics=True, use_detvar_systematics=True, detvar_df=dv, weights_df=weights_df, require_all_rw_events=True,
        vertical_lines=[k * SLICE_WIDTH + SLICE_LO for k in range(1, N_SLICES)],
        show=False, return_p_value_info=True,
    )
    fig = plt.gcf()
    main_ax = next(a for a in fig.axes if a.get_ylabel().startswith("Counts"))
    for k, (lo, hi) in enumerate(zip(ANGLE_EDGES[:-1], ANGLE_EDGES[1:])):
        main_ax.text(SLICE_LO + (k + 0.5) * SLICE_WIDTH, 0.80, f"{lo}° ≤ α < {hi}°", transform=main_ax.get_xaxis_transform(),
                     ha="center", va="top", fontsize=10, bbox=dict(facecolor="white", alpha=0.8, lw=0))
    # tick labels show the dQ/dx value within each slice
    ticks = [k * SLICE_WIDTH + v for k in range(N_SLICES) for v in (1.0, 2.0)]
    for a in fig.axes:
        lo_, hi_ = a.get_xlim()
        # only the panels whose x axis is the sliced variable (not the decomposition index axis)
        if SLICE_LO - 0.3 <= lo_ <= SLICE_LO + 0.3 and abs(hi_ - (SLICE_LO + N_SLICES * SLICE_WIDTH)) < 0.3:
            a.set_xticks(ticks, [f"{(t - SLICE_LO) % SLICE_WIDTH + SLICE_LO:.0f}" for t in ticks])
            if a is not main_ax:  # slice boundaries on the breakdown and DetVar panels too
                for k in range(1, N_SLICES):
                    a.axvline(SLICE_LO + k * SLICE_WIDTH, color="k", ls="--", lw=0.8)
    fig.text(0.5, 0.92, "α = arccos(|sin θ · cos φ|), θ = wc_cosmict_2_theta, φ = wc_cosmict_2_phi;  "
             f"dQ/dx clipped to [{SLICE_LO}, {SLICE_HI}) in each slice", ha="center", va="bottom", fontsize=11)
    save(fig, out_dir, name)
    plt.close(fig)
    print(f"{name}: no DetVar chi2/ndf = {info['nodetvar_chi2']:.1f}/{info['ndf']}, "
          f"with DetVar chi2/ndf = {info['tot_chi2']:.1f}/{info['ndf']} ({info['tot_sigma']:.2f} sigma)")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="plots/bdt_var_p_values")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    angle_panels(load_composition_df(), out_dir, "composition_by_angle_to_drift_stopping_muons",
                 extra_cut=STOPPING_CUT, extra_cut_text=STOPPING_TEXT)

    # the selname matches cosmict_2_dQ_dx_end_study.ipynb, so the systematic covariances are shared through the cache
    full_df, full_detvar_df, weights_df = load_sliced_dfs()
    sliced_plot(full_df, full_detvar_df, weights_df, STOPPING_CUT, ", particle_type == 13, flag_inside == 1",
                "wc_generic_sel__cosmict2_stopping_mu_angle_slices", out_dir, "angle_slices_full_systematics_stopping_muons")
