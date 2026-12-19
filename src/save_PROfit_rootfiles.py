#!/usr/bin/env python
"""Write the PROfit input ROOT files from the processed dataframes.

This is the command-line, plot-free version of ipynb_notebooks/save_PROfit_rootfiles.ipynb.
It produces two kinds of output (both written with the PyROOT std::vector<double>
writer that PROfit's SetBranchAddress pattern expects):

  * nominal MC + data with GENIE spline weights ->  minimal_withspline[_nuwro]_df.root
  * one detector-variation file per vartype     ->  minimal_detvar[_nuwro]_<vartype>_df.root
    (two CV files, one per DetVar CV group: _CV_ for the LY / WireMod variations and
    _CV_sce_recomb2_ for SCE / Recomb2; see df_helpers.detvar_weight_col)

Three "studies" share every writer and differ only in what plays prediction and data
(see STUDIES):

  * default:  runs 1-5 open-data weighting (wc_net_weight_open_data).  Prediction =
              overlays + EXT + dirt (+ the reweighted rad-corr / coherent-1g samples),
              data = real data.
  * --nuwro:  NuWro fake-data study (wc_net_weight_nuwro).  Prediction = overlays only,
              normalized per run period to the NuWro POT with the run 4b/4d/4bcd
              overlays folded into the 4c group.  EXT and dirt have no weight in that
              config, and the rad-corr / coherent-1g samples are not in the fake data,
              so all four are left out.  Data = the NuWro fake data,
              written with isdata == 1 (and isnuwro == 1) so an open-data PROfit XML
              applies unchanged; it keeps its own NuWro-config weight, gets unit spline
              branches like real data, and is kept whole (never in the train/test
              split).  The DetVar weights are rescaled per run period from the
              expected-full-dataset POT to the NuWro POT so the CV / variation mix
              matches the prediction.  The total NuWro POT (for the XML pot attributes)
              is printed.
  * --full-pred-asimov:  runs 1-5 full-prediction Asimov study (wc_net_weight_full_pred, every
              period scaled to the expected full-dataset data POT).  Prediction = everything
              in the open-data prediction (overlays, EXT, dirt, rad-corr, coherent 1g); no
              data role (PROfit uses the CV prediction as Asimov fake data when the XML has
              no <data> section).  The DetVar weights already target the expected
              full-dataset POT, so this study reuses the open-data DetVar files and writes
              none of its own.
  * --gibuu:  GiBUU fake-data study (wc_net_weight_gibuu), set up like --nuwro.  GiBUU
              exists only for run 4c, so only the run 4b/4c/4d overlays (folded into one
              4c group) carry a weight: the prediction keeps just those rows, and the DetVar
              files keep only the run 4b/4c/4d DetVar events, rescaled to the GiBUU POT.
              The GiBUU fake data is written with isdata == 1.

Usage:
    python src/save_PROfit_rootfiles.py                    # open data: splines + detvar
    python src/save_PROfit_rootfiles.py --nuwro            # NuWro fake-data study
    python src/save_PROfit_rootfiles.py --gibuu            # GiBUU fake-data study
    python src/save_PROfit_rootfiles.py --full-pred-asimov # runs 1-5 full-prediction Asimov study
    python src/save_PROfit_rootfiles.py --no-detvar        # nominal only
    python src/save_PROfit_rootfiles.py --training all_vars
"""

import argparse
import os
import time

import numpy as np
import polars as pl
import xgboost as xgb
from tqdm import tqdm

from file_locations import intermediate_files_location, most_recent_bdt_training_run
from df_helpers import format_duration
from df_helpers import detvar_weight_col, DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL
from df_helpers import select_bdt_test_events
from postprocessing import GENIE_CV_WEIGHT_COL, GENIE_SPLINE_WEIGHT_COL, UNIT_BASE_WEIGHT_FILETYPES
from signal_categories import train_category_labels
from reco_categories import reco_category_expr
from ntuple_variables.variables import combined_training_vars
from bdt_training_setup import bdt_feature_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================================
# Configuration
# ============================================================================

DEFAULT_TRAINING = most_recent_bdt_training_run

# Filetypes with no GENIE spline weights that are written with constant unit spline
# branches (the data role of each study, and EXT when it is part of the prediction).
NO_SPLINE_FILETYPES = ["data", "ext", "nuwro_fake_data", "gibuu_fake_data"]

# Per-event flag (written as a branch) for a valid GENIE tune weight; where it is False the
# GENIE-derived spline weights are written as one (see unit_genie_weights_where_invalid).
GENIE_WEIGHTS_VALID_COL = "genie_weights_valid"

# net_weight split into its GENIE tune factor and the rest, written as branches so PROfit
# can apply the GENIE knob weights (which already include the tune weight: their CV
# element is weightTune) on top of the non-GENIE part only, while the CV keeps the full
# weight.  genie_cv_weight * non_genie_net_weight == net_weight; genie_cv_weight is the
# tune weight where it is valid (and so applied in net_weight), else one.
GENIE_CV_WEIGHT_OUT_COL = "genie_cv_weight"
NON_GENIE_NET_WEIGHT_COL = "non_genie_net_weight"

# DetVar detailed_run_period -> NuWro normalizing run period, for the --nuwro DetVar
# rescale.  The DetVar configs group {3, 3a, 3b_1mil or 3b_500k} -> "3" and {4b, 4c, 4d,
# 4bcd} -> "4nota"; the NuWro config groups the same detailed periods as "3" and "4c".
# Because the rescale keeps each DetVar group's per-(filetype, group) denominator POTs and
# only swaps the goal POT, net_weight_nuwro = net_weight * goal_nuwro / goal_detvar exactly.
DETVAR_TO_NUWRO_RUN_PERIOD = {
    "1": "1", "2": "2",
    "3": "3", "3a": "3", "3b_1mil": "3", "3b_500k": "3",
    "4a": "4a",
    "4b": "4c", "4c": "4c", "4d": "4c", "4bcd": "4c",
    "5": "5",
}

# DetVar detailed_run_period -> GiBUU normalizing run period, for the --gibuu DetVar rescale.
# GiBUU only has run 4c (weighted with the run 4b/4c/4d overlays), so the DetVar events of
# every other run period are dropped (the study sets detvar_drop_unmapped).
DETVAR_TO_GIBUU_RUN_PERIOD = {"4b": "4c", "4c": "4c", "4d": "4c", "4bcd": "4c"}

# Fake-data prediction: overlays only.  No EXT or dirt (not part of the fake data), and no
# rad-corr / coherent-1g samples (not in the NuWro or GiBUU generators' predictions).
FAKE_DATA_PREDICTION_FILETYPES = [
    "nu_overlay", "nue_overlay", "nc_pi0_overlay", "ncdeltarad_overlay", "numucc_pi0_overlay",
]

# The studies.  Prediction / excluded filetypes are explicit allowlists: every
# filetype found in all_df must be in one of prediction_filetypes, excluded_filetypes
# or be the data_filetype, otherwise the script raises -- so a new sample has to be
# classified on purpose.  The raw 1g overlays are excluded everywhere (kept only through
# their reweighted filetypes).  To include fullosc, move it into a prediction list.
STUDIES = {
    "open_data": dict(
        label="runs 1-5 open-data weighting",
        net_weight_col="wc_net_weight_open_data",
        weight_config_name="open_data",     # suffix of the normalizing_run_period_* / norm_goal_pot_* helper columns
        data_filetype="data",
        prediction_filetypes=[
            "nu_overlay", "nue_overlay", "nc_pi0_overlay", "ncdeltarad_overlay", "numucc_pi0_overlay",
            "dirt_overlay", "ext",
            "numucc_rad_corr_sim", "NC_coherent_1g_reweighted",
        ],
        excluded_filetypes=[
            "nuwro_fake_data",               # only in the --nuwro study
            "gibuu_fake_data",               # GiBUU fake data (no PROfit study yet)
            "isotropic_one_gamma_overlay",   # raw 1g overlay, kept as NC_coherent_1g_reweighted
            "delete_one_gamma_overlay",      # raw 1g overlay
            "fullosc_overlay",               # evaluation-only sample
        ],
        nominal_output="minimal_withspline_df.root",
        detvar_prefix="minimal_detvar_",
        detvar_run_period_map=None,          # DetVar weights used as written by create_detvar_df.py
    ),
    "nuwro": dict(
        label="NuWro fake-data weighting",
        net_weight_col="wc_net_weight_nuwro",
        weight_config_name="nuwro",
        data_filetype="nuwro_fake_data",
        prediction_filetypes=FAKE_DATA_PREDICTION_FILETYPES,
        excluded_filetypes=[
            "data",                          # real data: not part of the fake-data study
            "ext",                           # no weight in the NuWro config (no beam-off in the fake data)
            "dirt_overlay",                  # no weight in the NuWro config (no dirt in the fake data)
            "numucc_rad_corr_sim",           # not in the NuWro prediction
            "NC_coherent_1g_reweighted",     # not in the NuWro prediction
            "gibuu_fake_data",               # only in the --gibuu study
            "isotropic_one_gamma_overlay",
            "delete_one_gamma_overlay",
            "fullosc_overlay",
        ],
        nominal_output="minimal_withspline_nuwro_df.root",
        detvar_prefix="minimal_detvar_nuwro_",
        detvar_run_period_map=DETVAR_TO_NUWRO_RUN_PERIOD,   # rescale DetVar weights to the NuWro POT per group
    ),
    "full_pred_asimov": dict(
        label="runs 1-5 full-prediction Asimov weighting",
        net_weight_col="wc_net_weight_full_pred",
        weight_config_name="full_pred",
        data_filetype=None,                  # Asimov: PROfit uses the CV prediction as the data
        prediction_filetypes=[
            "nu_overlay", "nue_overlay", "nc_pi0_overlay", "ncdeltarad_overlay", "numucc_pi0_overlay",
            "dirt_overlay", "ext",
            "numucc_rad_corr_sim", "NC_coherent_1g_reweighted",
        ],
        excluded_filetypes=[
            "data",                          # real data: no weight in the full_pred config
            "nuwro_fake_data",
            "gibuu_fake_data",
            "isotropic_one_gamma_overlay",
            "delete_one_gamma_overlay",
            "fullosc_overlay",
        ],
        nominal_output="minimal_withspline_full_pred_df.root",
        detvar_prefix=None,                  # reuses the open-data minimal_detvar_* files, see save_detvar
        detvar_run_period_map=None,
    ),
    "gibuu": dict(
        label="GiBUU fake-data weighting",
        net_weight_col="wc_net_weight_gibuu",
        weight_config_name="gibuu",
        data_filetype="gibuu_fake_data",
        prediction_filetypes=FAKE_DATA_PREDICTION_FILETYPES,
        excluded_filetypes=[
            "data",
            "ext",
            "dirt_overlay",
            "numucc_rad_corr_sim",
            "NC_coherent_1g_reweighted",
            "nuwro_fake_data",
            "isotropic_one_gamma_overlay",
            "delete_one_gamma_overlay",
            "fullosc_overlay",
        ],
        nominal_output="minimal_withspline_gibuu_df.root",
        detvar_prefix="minimal_detvar_gibuu_",
        detvar_run_period_map=DETVAR_TO_GIBUU_RUN_PERIOD,
        detvar_drop_unmapped=True,           # only the run 4b/4c/4d DetVar events
        prediction_weighted_rows_only=True,  # only the run 4b/4c/4d overlays have a GiBUU-config weight
    ),
}

# DetVar has its own weighting configs (create_detvar_df.py), one per DetVar CV group,
# with weight columns DETVAR_WEIGHT_COL / DETVAR_SCE_RECOMB2_WEIGHT_COL (each run period
# scaled to the expected full-dataset data POT, over only that group's CV POT); the
# detvar covariance is a fractional (CV-var)/CV difference so the absolute
# normalization cancels.  norm_goal_pot_<config name> is each config's per-group goal POT
# (the same values in both configs).
DETVAR_GOAL_POT_COLS = {
    DETVAR_WEIGHT_COL: "norm_goal_pot_detvar",
    DETVAR_SCE_RECOMB2_WEIGHT_COL: "norm_goal_pot_detvar_sce_recomb2",
}

# Integer code for the filetype string, written as the `filetype_code` branch so PROfit
# can use it in cv_variation_matching_vars (TTreeFormula can't match on a string
# branch).  Needed since the DetVar files mix nu_overlay and nue_overlay samples, whose
# (run, subrun, event) keys are not guaranteed to be distinct.  Append
# only -- existing codes are baked into written ROOT files.
FILETYPE_CODES = {
    "nu_overlay": 1,
    "nue_overlay": 2,
    "nc_pi0_overlay": 3,
    "numucc_pi0_overlay": 4,
    "dirt_overlay": 5,
    "ext": 6,
    "data": 7,
    "nuwro_fake_data": 8,
    "delete_one_gamma_overlay": 9,
    "isotropic_one_gamma_overlay": 10,
    "fullosc_overlay": 11,
    # 12 was "numuCC_rad_corrected" (reweighted del1g rows, removed 2026-10-06); don't reuse
    "NC_coherent_1g_reweighted": 13,
    "numucc_rad_corr_sim": 14,
    "ncdeltarad_overlay": 15,
    "gibuu_fake_data": 16,
}


def _filetype_code_expr():
    """Polars expression mapping the filetype string column to its FILETYPE_CODES int
    (Int32, 0 for anything not in the table)."""
    return (
        pl.col("filetype")
        .replace_strict(FILETYPE_CODES, default=0, return_dtype=pl.Int32)
        .alias("filetype_code")
    )

# The detector-variation samples PROfit expects (CV + the variations used by the
# covariance).  Only these get a ROOT file (the CV gets one per DetVar CV group, see
# DETVAR_CV_SCE_RECOMB2_NAME); any other vartype value (e.g. the empty "" that
# create_detvar_df.py mislabels some events with) is skipped with a warning.
DETVAR_VARTYPES = ["CV", "LYAtt", "LYDown", "LYRayleigh", "WireModX", "WireModYZ", "WireModThetaXZ", "WireModThetaYZ", "Recomb2", "SCE"]
# output name of the CV file for the SCE / Recomb2 DetVar CV group (the main group's CV is "CV")
DETVAR_CV_SCE_RECOMB2_NAME = "CV_sce_recomb2"

# The reco categories (and therefore the prob_<category> BDT-score columns) come from
# the training definition.
RECO_CATEGORIES = train_category_labels
TRAINING_VARS = combined_training_vars

# ---------------------------------------------------------------------------
# Variables saved to the output ROOT trees.
#
# OUTPUT_SCALAR_COLUMNS lists the non-spline scalar branches.  In addition the pipeline
# always appends, for the NOMINAL file:
#     prob_<category>                (one BDT score per reco category)
#     isdata, isext, isdirt          (filetype flags)
#     <study net_weight_col>         (raw POT net weight of the study, e.g. wc_net_weight_open_data)
#     filetype_code, isnuwro         (see FILETYPE_CODES; isnuwro flags the NuWro fake data)
#     has_spline_weights, fraction_with_spline_weights, spline_processed_fraction_weight
#     net_weight                     (final weight = open-data weight x spline-fraction weight)
#     genie_weights_valid            (False where the GENIE tune weight was invalid; those
#                                     events' GENIE-derived spline weights are written as one)
#     genie_cv_weight, non_genie_net_weight
#                                    (net_weight = genie_cv_weight x non_genie_net_weight; the
#                                     XMLs fill the CV with both, and the GENIE knobs, whose
#                                     weights include the tune, with non_genie_net_weight only)
#     weightsReint + every GENIE spline-knob column (from spline_weights_df)
#     truth_ncdeltarad_0p, truth_ncdeltarad_Np, truth_ccdeltarad and the matching
#                                    TRUTH_NORM_KNOBS spline lists (NormNCDeltaRad0p, ...)
# and for each DETVAR file: filetype, filetype_code, vartype, run, subrun, event,
#     isdata/isext/isdirt, reco_category, wc_kine_reco_Enu, net_weight, genie_cv_weight,
#     non_genie_net_weight, prob_<category>.
#     (There are two CV files, one per DetVar CV group: minimal_detvar_CV_df.root for the
#     LY / WireMod variations and minimal_detvar_CV_sce_recomb2_df.root for SCE /
#     Recomb2, each with net_weight normalized to that group's CV POT.  They need two
#     PROfit <DetVarSection>s.  Within one group the CV keys are unique, so PROfit's
#     cv_variation_matching_vars should be "filetype_code,run,subrun,event";
#     filetype_code (FILETYPE_CODES) separates the nu_overlay and nue_overlay samples.)
#
# Edit this list to change which non-spline variables are written.
# ---------------------------------------------------------------------------
OUTPUT_SCALAR_COLUMNS = [
    "filetype",
    "run",
    "subrun",
    "event",
    "reco_category",
    "wc_kine_reco_Enu",
    "afro_1mu1p_sel",
    "afro_1mu1p_true",
    "afro_1mu1p_PMiss",
    "afro_1mu1p_Pn",
    "afro_1mu1p_Pt",
    "afro_1mu1p_Q2"
]

# Truth-selected normalization knobs, written as spline branches of the nominal file (not in
# spline_weights_df): weight = 1 + sigma_frac * knob on the events of the truth flag, 1 elsewhere.
# Used by the *_ncdelta_0pNp XMLs (make_derived_xmls.py), which replace RDecBR1gamma_UBGenie (NC and
# CC Delta -> N gamma together) by separate NC 0p / NC Np scalings (flat priors) and a CC one (50%
# Gaussian).  0p / Np = no / at least one true primary proton above 35 MeV kinetic energy.
#   name: (truth flag column, XML knobvals, sigma_frac)
TRUTH_NORM_KNOBS = {
    "NormNCDeltaRad0p": ("truth_ncdeltarad_0p", list(range(-1, 15)), 1.0),   # scale 0x to 15x
    "NormNCDeltaRadNp": ("truth_ncdeltarad_Np", list(range(-1, 15)), 1.0),
    "NormCCDeltaRad":   ("truth_ccdeltarad",    [-2, -1, 0, 1, 2],      0.5),
}


def truth_norm_knob_flag_exprs():
    """The truth flags of TRUTH_NORM_KNOBS (False for data / EXT, which have no truth)."""
    delta_rad = pl.col("wc_truth_NCDelta") == 1   # misnamed: NC and CC Delta radiative
    nc_delta_rad = pl.col("wc_truth_NCDeltaRad")
    np35 = pl.col("wc_true_num_prim_protons_35") > 0
    return [
        (nc_delta_rad & ~np35).fill_null(False).alias("truth_ncdeltarad_0p"),
        (nc_delta_rad & np35).fill_null(False).alias("truth_ncdeltarad_Np"),
        (pl.col("wc_truth_isCC") & delta_rad).fill_null(False).alias("truth_ccdeltarad"),
    ]


def truth_norm_knob_exprs():
    """List columns of the TRUTH_NORM_KNOBS weights, from the truth flags."""
    exprs = []
    for name, (flag, knobvals, sigma_frac) in TRUTH_NORM_KNOBS.items():
        varied = [1.0 + sigma_frac * k for k in knobvals]
        exprs.append(pl.when(pl.col(flag))
                     .then(pl.lit(varied, dtype=pl.List(pl.Float64)))
                     .otherwise(pl.lit([1.0] * len(knobvals), dtype=pl.List(pl.Float64)))
                     .alias(name))
    return exprs


# Batch size for the DetVar BDT inference.
DETVAR_INFERENCE_BATCH_SIZE = 100_000


# ============================================================================
# Helpers
# ============================================================================

def _prob_cols():
    return [f"prob_{c}" for c in RECO_CATEGORIES]


def _reco_category_expr():
    """Each event's reco category (src/reco_categories.py) as its index in RECO_CATEGORIES, or
    len(RECO_CATEGORIES) for "unselected" events (null for events without a BDT prediction)."""
    indices = {cat: i for i, cat in enumerate(RECO_CATEGORIES)} | {"unselected": len(RECO_CATEGORIES)}
    return reco_category_expr(RECO_CATEGORIES).replace_strict(indices, default=None, return_dtype=pl.Int32)


# ROOT branch format (kept identical to the notebook's proven PyROOT writer): scalar
# columns become POD branches; List[float] columns become std::vector<double> object
# branches (what PROfit's SetBranchAddress expects); integer columns that contain nulls
# fall through to float (NaN), matching the earlier uproot-based writer.
_INT_DTYPES = {pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64}


def _column_kind(dtype, has_nulls):
    if isinstance(dtype, pl.List):
        return "list"
    if dtype in (pl.String, pl.Utf8):
        return "str"
    if dtype == pl.Boolean:
        return "bool"
    if dtype in _INT_DTYPES and not has_nulls:
        return "int"
    return "float"


def _bind_branches(tree, kinds, ROOT):
    buffers = {}
    for col, kind in kinds.items():
        if kind == "list":
            buf = ROOT.std.vector("double")()
            tree.Branch(col, buf)
        elif kind == "str":
            buf = ROOT.std.string()
            tree.Branch(col, buf)
        elif kind == "bool":
            buf = np.zeros(1, dtype=np.bool_)
            tree.Branch(col, buf, f"{col}/O")
        elif kind == "int":
            buf = np.zeros(1, dtype=np.int32)
            tree.Branch(col, buf, f"{col}/I")
        else:
            buf = np.zeros(1, dtype=np.float64)
            tree.Branch(col, buf, f"{col}/D")
        buffers[col] = buf
    return buffers


def _extract_columns(df, kinds):
    columns = {}
    for col, kind in kinds.items():
        s = df[col]
        if kind == "list":
            columns[col] = s.fill_null([]).to_list()
        elif kind == "str":
            columns[col] = s.fill_null("").to_list()
        elif kind == "bool":
            columns[col] = s.fill_null(False).to_numpy()
        elif kind == "int":
            columns[col] = s.to_numpy().astype(np.int32)
        else:
            columns[col] = s.to_numpy().astype(np.float64)
    return columns


def _fill_rows(tree, n, columns, buffers, kinds, desc):
    for i in tqdm(range(n), desc=desc):
        for col, kind in kinds.items():
            buf = buffers[col]
            v = columns[col][i]
            if kind == "list":
                buf.clear()
                if v is not None:
                    for x in v:
                        buf.push_back(float(x))
            elif kind == "str":
                buf.assign(str(v) if v is not None else "")
            elif kind == "bool":
                buf[0] = bool(v)
            else:
                buf[0] = v
        tree.Fill()


def _import_root():
    """Import ROOT and remove its signal handlers.  ROOT installs SIGSEGV/SIGBUS handlers
    that intercept benign signals from polars' Rust threads/deallocation and turn them
    into spurious 'crashes'; resetting them lets polars and ROOT coexist."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gSystem.ResetSignals()
    return ROOT


def write_df_to_root(df_to_save, output_path, desc="writing"):
    """Write an eager polars DataFrame to a ROOT TTree named 'tree' (used for the small
    per-vartype detvar files, which have no huge list columns)."""
    ROOT = _import_root()  # imported lazily: heavy, and only needed when actually writing
    kinds = {c: _column_kind(df_to_save.schema[c], df_to_save[c].null_count() > 0)
             for c in df_to_save.columns}
    f = ROOT.TFile.Open(output_path, "RECREATE")
    tree = ROOT.TTree("tree", "tree")
    buffers = _bind_branches(tree, kinds, ROOT)
    columns = _extract_columns(df_to_save, kinds)
    _fill_rows(tree, df_to_save.height, columns, buffers, kinds, desc)
    tree.Write()
    f.Close()
    print(f"  wrote {df_to_save.height} events to {output_path}")


def _spline_list_lengths(spline_path):
    """Return (fixed_len, head_len) for every list column of the spline parquet.

    fixed_len[c] is the common length if every non-empty row agrees (enables the memcpy
    fast path), else None.  Empty/null lists are samples without that weight family
    (e.g. numucc_rad_corr_sim has no weightsReint universes); _fill_root_batch writes them
    as fixed_len unit weights (no variation), since PROfit aborts on a universe count that
    differs between events.  head_len[c] is the first row's length (the common length if
    that row is empty), used to build the data/ext unit spline lists."""
    schema = pl.scan_parquet(spline_path).collect_schema()
    list_cols = [c for c, dt in schema.items() if isinstance(dt, pl.List)]
    if not list_cols:
        return {}, {}
    fixed_len, head_len = {}, {}
    heads = pl.scan_parquet(spline_path).select(
        [pl.col(c).list.len().alias(c) for c in list_cols]).head(1).collect()
    # One small query per column.  Do NOT fold these into a single giant select: with
    # ~144 list.len() aggregations in one streaming select, polars 1.34 silently returns
    # garbage min/max (observed weightsReint min=0 max=39696000 when every row is
    # exactly 1000), which demotes fixed-length columns to the slow push_back path.
    for c in list_cols:
        filled_len = pl.col(c).list.len().filter(pl.col(c).list.len().fill_null(0) > 0)
        agg = pl.scan_parquet(spline_path).select(
            mn=filled_len.min(), mx=filled_len.max(),
            n_empty=(pl.col(c).list.len().fill_null(0) == 0).sum(),
        ).collect(engine="streaming")
        mn, mx, n_empty = agg["mn"][0], agg["mx"][0], agg["n_empty"][0]
        fixed_len[c] = int(mn) if (mn is not None and mn == mx) else None
        head = heads[c][0]
        head_len[c] = int(head) if head else (int(mx) if mx is not None else 0)
        if n_empty:
            print(f"  {c}: {n_empty} rows with no universes are written as "
                  f"{fixed_len[c] if fixed_len[c] is not None else 'empty'} unit weights", flush=True)
    n_fixed = sum(v is not None for v in fixed_len.values())
    print(f"  {n_fixed}/{len(list_cols)} list columns use the fixed-length memcpy fast path", flush=True)
    return fixed_len, head_len


def _bind_branches_fast(tree, out_cols, kinds, fixed_len, ROOT):
    """Bind one branch per output column.  Fixed-length list columns get a fixed-size
    std::vector plus a numpy view onto its buffer, so each row is filled with a single
    memcpy (view[:] = row) instead of ~1000 Python<->C++ push_back calls (the original
    per-element writer was billions of calls for the 1000-universe weightsReint).
    Variable-length list columns fall back to push_back."""
    buffers, views = {}, {}
    for col in out_cols:
        kind = kinds[col]
        if kind == "list":
            L = fixed_len.get(col)
            if L is not None:
                buf = ROOT.std.vector("double")(L)
                tree.Branch(col, buf)
                views[col] = np.frombuffer(buf.data(), dtype=np.float64, count=L)
            else:
                buf = ROOT.std.vector("double")()
                tree.Branch(col, buf)
        elif kind == "str":
            buf = ROOT.std.string()
            tree.Branch(col, buf)
        elif kind == "bool":
            buf = np.zeros(1, dtype=np.bool_)
            tree.Branch(col, buf, f"{col}/O")
        elif kind == "int":
            buf = np.zeros(1, dtype=np.int32)
            tree.Branch(col, buf, f"{col}/I")
        else:
            buf = np.zeros(1, dtype=np.float64)
            tree.Branch(col, buf, f"{col}/D")
        buffers[col] = buf
    return buffers, views


def _fill_root_batch(tree, batch, out_cols, kinds, fixed_len, buffers, views, desc):
    """Fill `tree` from an eager polars DataFrame holding every column in out_cols."""
    # pre-extract each column once for the whole batch (tag drives the per-row fill)
    data = {}
    for col in out_cols:
        kind = kinds[col]
        s = batch[col]
        if kind == "list":
            L = fixed_len.get(col)
            if L is not None:
                # (n, L) contiguous float64 -- one Arrow->numpy conversion for the batch;
                # empty/null rows (samples without this weight family) stay unit weights
                filled = (s.list.len().fill_null(0) > 0).to_numpy()
                arr = np.ones((len(s), L), dtype=np.float64)
                arr[filled] = s.filter(filled).list.to_array(L).to_numpy()
                data[col] = ("list_fixed", arr)
            else:
                data[col] = ("list_var", s.fill_null([]).to_list())
        elif kind == "str":
            data[col] = ("str", s.fill_null("").to_list())
        elif kind == "bool":
            data[col] = ("bool", s.fill_null(False).to_numpy())
        elif kind == "int":
            data[col] = ("int", s.to_numpy().astype(np.int32))
        else:
            data[col] = ("float", s.to_numpy().astype(np.float64))

    for i in tqdm(range(batch.height), desc=desc):
        for col in out_cols:
            tag, arr = data[col]
            if tag == "list_fixed":
                views[col][:] = arr[i]            # single memcpy into the vector buffer
            elif tag == "list_var":
                buf = buffers[col]
                buf.clear()
                v = arr[i]
                if v is not None:
                    for x in v:
                        buf.push_back(float(x))
            elif tag == "str":
                buffers[col].assign(str(arr[i]))
            elif tag == "bool":
                buffers[col][0] = bool(arr[i])
            else:
                buffers[col][0] = arr[i]
        tree.Fill()


def genie_weights_valid_expr():
    """True where the event's GENIE tune weight was applied in net_weight.

    postprocessing.genie_base_weight_expr replaces cv*spline by one when the product is
    invalid (null, non-finite, <= 0 or > 30).  This also requires the tune weight itself
    to be finite and positive: the -1 sentinel of rows without a GENIE weight (e.g. the
    Del1g/Iso1g and derived rad-corr / coherent-1g samples) appears as tune = spline = -1,
    whose product is a "valid" +1 there (giving the same unit weight by coincidence).
    """
    tune = pl.col(GENIE_CV_WEIGHT_COL)
    base = tune * pl.col(GENIE_SPLINE_WEIGHT_COL)
    return (
        ~pl.col("filetype").is_in(list(UNIT_BASE_WEIGHT_FILETYPES))
        & base.is_not_null() & base.is_finite() & (base > 0.0) & (base <= 30.0)
        & tune.is_not_null() & tune.is_finite() & (tune > 0.0)
    )


def genie_cv_weight_expr():
    """The GENIE tune weight applied in net_weight: weightTune where valid, else one."""
    return pl.when(genie_weights_valid_expr()).then(pl.col(GENIE_CV_WEIGHT_COL)).otherwise(1.0)


def unit_genie_weights_where_invalid(spline_schema):
    """Set the GENIE-derived weights of an event to one where GENIE_WEIGHTS_VALID_COL is False.

    When the GENIE tune weight is invalid (zero, negative, NaN or > 30) postprocessing drops it
    from net_weight, but the stored knob vectors still start at that tune weight, and can hold
    negative or infinite values.  PROfit's force_0_cv divides each bin's knob sums by the
    knob-0 sum, so one such entry in a sparse bin can cancel the other events' and blow the
    ratio up.  Unit vectors keep such an event flat, matching its CV weight.  Covers the
    *_UBGenie vectors, the z-expansion vectors derived from them and the z-expansion CV
    scalars; flux, hadron-production, re-interaction and SCC weights do not carry the tune.
    (Same as save_PROfit_rootfiles_zexp.py.)
    """
    valid = pl.col(GENIE_WEIGHTS_VALID_COL)
    exprs = []
    for col, dtype in spline_schema.items():
        if isinstance(dtype, pl.List) and (col.endswith("_UBGenie") or col.startswith("weight_spline_FAzexp")):
            ones = pl.col(col).list.eval(pl.element().is_not_null().cast(dtype.inner))
            exprs.append(pl.when(valid).then(pl.col(col)).otherwise(ones).alias(col))
        elif col.startswith("weight_") and col.endswith("_FA"):
            exprs.append(pl.when(valid).then(pl.col(col)).otherwise(1.0).alias(col))
    return exprs


def write_withspline_root(mc_df, data_df, spline_path, output_path, net_weight_col, batch_size=131_072):
    """Write the nominal minimal_withspline tree with bounded memory.

    Instead of sinking the whole MC<->spline join to one intermediate parquet (whose
    1000-wide weightsReint/piplus/piminus list columns are ~40 GB and drove polars'
    streaming sink past 100 GB RSS on runs 1-5), stream the 19 GB spline parquet in
    row batches: join each batch against the small in-memory MC table (scalars only),
    compute net_weight, and fill the ROOT tree directly.  Peak memory is one spline
    batch plus the MC table, independent of the total spline size.  data/ext rows are
    appended afterwards with constant unit spline branches.

    mc_df must already carry fraction_with_spline_weights / spline_processed_fraction_weight
    (from the per-filetype fractions join); data_df is the untouched data/ext minimal df.
    net_weight_col names the POT-weight column (in both dfs) that becomes net_weight
    (the study's STUDIES[...]["net_weight_col"]).
    """
    import pyarrow.parquet as pq

    ROOT = _import_root()
    keys = ["filetype", "run", "subrun", "event"]

    spline_schema = pl.scan_parquet(spline_path).collect_schema()
    fixed_len, head_len = _spline_list_lengths(spline_path)

    # output columns: full spline schema, then the MC-side scalars, then the flag/weight
    mc_extra_cols = [c for c in mc_df.columns if c not in keys]
    knob_cols = list(TRUTH_NORM_KNOBS)
    out_cols = (list(spline_schema.names()) + knob_cols + ["has_spline_weights"] + mc_extra_cols
                + ["net_weight", NON_GENIE_NET_WEIGHT_COL])
    # truth-selected normalization knobs: fixed-length lists (unit weights for data / EXT below)
    for name, (_, knobvals, _) in TRUTH_NORM_KNOBS.items():
        fixed_len[name] = len(knobvals)

    # branch kinds; integer columns that contain nulls anywhere fall through to float
    # (NaN), matching write_df_to_root / the earlier uproot-based writer.
    kinds = {}
    spline_int_cols = [c for c, dt in spline_schema.items()
                       if not isinstance(dt, pl.List) and dt in _INT_DTYPES]
    # one query per column (see _spline_list_lengths for why we avoid wide multi-agg
    # selects on streaming scans: polars 1.34 can return silently wrong values under load)
    spline_nulls = {}
    for c in spline_int_cols:
        n = pl.scan_parquet(spline_path).select(pl.col(c).null_count()).collect(engine="streaming").item()
        spline_nulls[c] = n > 0
    for c, dt in spline_schema.items():
        kinds[c] = _column_kind(dt, spline_nulls.get(c, False))
    for c in knob_cols:
        kinds[c] = "list"
    kinds["has_spline_weights"] = "bool"
    for c in mc_extra_cols:
        has_nulls = (mc_df[c].null_count() > 0) or (c in data_df.columns and data_df[c].null_count() > 0)
        kinds[c] = _column_kind(mc_df.schema[c], has_nulls)
    kinds["net_weight"] = "float"
    kinds[NON_GENIE_NET_WEIGHT_COL] = "float"

    pf = pq.ParquetFile(spline_path)
    n_spline = pf.metadata.num_rows
    n_batches = -(-n_spline // batch_size)
    print(f"  streaming {n_spline} spline rows in {n_batches} batches "
          f"(joining {mc_df.height} MC events)...", flush=True)

    f = ROOT.TFile.Open(output_path, "RECREATE")
    tree = ROOT.TTree("tree", "tree")
    buffers, views = _bind_branches_fast(tree, out_cols, kinds, fixed_len, ROOT)

    # ---- MC: spline batch (probe) x in-memory MC scalars (hash side) ----
    n_mc_written = 0
    for b, rb in enumerate(pf.iter_batches(batch_size=batch_size)):
        batch = (
            pl.from_arrow(rb)
            .join(mc_df, on=keys, how="inner")
            .with_columns([
                pl.lit(True).alias("has_spline_weights"),
                (pl.col(net_weight_col) * pl.col("spline_processed_fraction_weight")).alias("net_weight"),
            ])
            .with_columns((pl.col("net_weight") / pl.col(GENIE_CV_WEIGHT_OUT_COL)).alias(NON_GENIE_NET_WEIGHT_COL))
            .with_columns(unit_genie_weights_where_invalid(spline_schema))
            .with_columns(truth_norm_knob_exprs())
            .select(out_cols)
        )
        n_mc_written += batch.height
        _fill_root_batch(tree, batch, out_cols, kinds, fixed_len, buffers, views,
                         f"nominal MC batch {b + 1}/{n_batches}")

    # ---- data/ext: constant spline branches, per-row scalars ----
    # constants (same values the old writer produced from the lit() columns): unit
    # spline lists, empty strings for the spline-only string columns, has_spline_weights
    # True, unit fraction weights.
    data_cols = set(data_df.columns)
    for c in out_cols:
        if c in data_cols or c in ("net_weight", NON_GENIE_NET_WEIGHT_COL):
            continue
        kind = kinds[c]
        if kind == "list":
            L = fixed_len.get(c)
            if L is not None:
                views[c][:] = 1.0
            else:
                buffers[c].clear()
                for _ in range(head_len[c]):
                    buffers[c].push_back(1.0)
        elif kind == "str":
            buffers[c].assign("")
        elif kind == "bool":
            buffers[c][0] = (c == "has_spline_weights")
        elif kind == "int":
            buffers[c][0] = 0
        else:
            buffers[c][0] = 1.0 if c in ("fraction_with_spline_weights",
                                         "spline_processed_fraction_weight") else np.nan

    update_cols = [c for c in out_cols if c in data_cols]
    data_extract = {}
    for c in update_cols:
        kind = kinds[c]
        s = data_df[c]
        if kind == "str":
            data_extract[c] = ("str", s.fill_null("").to_list())
        elif kind == "bool":
            data_extract[c] = ("bool", s.fill_null(False).to_numpy())
        elif kind == "int":
            data_extract[c] = ("int", s.to_numpy().astype(np.int32))
        else:
            data_extract[c] = ("float", s.to_numpy().astype(np.float64))
    net = data_df[net_weight_col].to_numpy().astype(np.float64)
    data_genie_cv = data_df[GENIE_CV_WEIGHT_OUT_COL].to_numpy().astype(np.float64)

    for i in tqdm(range(data_df.height), desc="nominal data/ext"):
        for c in update_cols:
            tag, arr = data_extract[c]
            if tag == "str":
                buffers[c].assign(str(arr[i]))
            elif tag == "bool":
                buffers[c][0] = bool(arr[i])
            else:
                buffers[c][0] = arr[i]
        buffers["net_weight"][0] = net[i]   # data/ext net_weight = the POT weight itself
        buffers[NON_GENIE_NET_WEIGHT_COL][0] = net[i] / data_genie_cv[i]
        tree.Fill()

    tree.Write()
    f.Close()
    total = n_mc_written + data_df.height
    print(f"  wrote {total} events ({n_mc_written} MC + {data_df.height} data/ext) to {output_path}")



# ============================================================================
# Nominal MC + data (with spline weights)
# ============================================================================

def _check_filetypes(present, study):
    """Every filetype in all_df must be classified by the study (prediction / excluded /
    data); warn about listed prediction filetypes that are absent."""
    known = set(study["prediction_filetypes"]) | set(study["excluded_filetypes"]) | {study["data_filetype"]}
    unknown = sorted(set(present) - known)
    if unknown:
        raise ValueError(
            f"filetypes {unknown} are in all_df but not in this study's prediction_filetypes / "
            f"excluded_filetypes / data_filetype -- decide where they belong and add them to STUDIES")
    missing = sorted(set(study["prediction_filetypes"]) - set(present))
    if missing:
        print(f"  WARNING: prediction filetypes {missing} are not present in all_df")
    if study["data_filetype"] is not None and study["data_filetype"] not in present:
        raise ValueError(f"no {study['data_filetype']} rows in all_df")


def build_minimal_df(training, study):
    """Return the lazy minimal nominal df (prediction test events + the data-role
    sample), scored and with a reco_category, before spline merging."""
    prob_cols = _prob_cols()
    net_weight_col = study["net_weight_col"]

    all_df = pl.scan_parquet(f"{intermediate_files_location}/all_df.parquet")
    preds = pl.scan_parquet(f"{PROJECT_ROOT}/training_outputs/{training}/predictions.parquet")
    merged = all_df.join(preds, on=["filetype", "run", "subrun", "event"], how="left")

    present = merged.select(pl.col("filetype").unique()).collect(engine="streaming")["filetype"].to_list()
    _check_filetypes(present, study)

    # BDT scores: fill missing with -1
    merged = merged.with_columns([pl.col(p).fill_null(-1) for p in prob_cols])

    pred = merged.filter(pl.col("filetype").is_in(study["prediction_filetypes"]))
    data = merged.filter(pl.col("filetype") == study["data_filetype"]) if study["data_filetype"] is not None \
        else merged.filter(pl.lit(False))   # Asimov study: no data role

    # generic preselection; every prediction row must carry a weight in this config, except in
    # a study whose config weights only some run periods (GiBUU), where the rest are dropped
    pred = pred.filter(pl.col("wc_kine_reco_Enu") > 0)
    if study.get("prediction_weighted_rows_only", False):
        pred = pred.filter(pl.col(net_weight_col).is_not_null())
        counts = (pred.group_by("filetype").agg(pl.len().alias("n"), pl.col(net_weight_col).sum().alias("w"))
                  .sort("filetype").collect(engine="streaming"))
        print(f"  prediction rows with a {net_weight_col} (the others are dropped):")
        for row in counts.iter_rows(named=True):
            print(f"    {row['filetype']:<20} {row['n']:>9} events, weighted {row['w']:.1f}")
        no_rows = sorted(set(study["prediction_filetypes"]) - set(counts["filetype"].to_list()))
        if no_rows:
            raise ValueError(f"prediction filetypes {no_rows} have no rows with a {net_weight_col}")
    n_unweighted = pred.filter(pl.col(net_weight_col).is_null()).select(pl.len()).collect(engine="streaming").item()
    if n_unweighted:
        raise ValueError(f"{n_unweighted} prediction rows have a null {net_weight_col}; the weighting config "
                         f"does not cover one of {study['prediction_filetypes']}")

    # BDT test events (scaled up to the full normalization) and not_trained events (kept whole)
    pred = select_bdt_test_events(pred, [net_weight_col])

    # the data role is kept whole (real data or NuWro fake data: never trained on)
    data = data.filter(pl.col("wc_kine_reco_Enu") > 0)

    combined = pl.concat([pred, data], how="vertical")
    combined = combined.with_columns(truth_norm_knob_flag_exprs()).with_columns([
        _reco_category_expr().alias("reco_category"),
        genie_weights_valid_expr().alias(GENIE_WEIGHTS_VALID_COL),
        genie_cv_weight_expr().cast(pl.Float64).alias(GENIE_CV_WEIGHT_OUT_COL),
    ])

    # isdata flags the study's data role (real data, or the NuWro fake data in --nuwro)
    # so the same PROfit XML (isdata == 1 data section; isdata==0 && isext==0 &&
    # isdirt==0 overlays) applies to both studies.
    truth_flags = [flag for flag, _, _ in TRUTH_NORM_KNOBS.values()]
    minimal = combined.select(OUTPUT_SCALAR_COLUMNS + [net_weight_col, GENIE_WEIGHTS_VALID_COL, GENIE_CV_WEIGHT_OUT_COL]
                              + truth_flags + prob_cols).with_columns([
        _filetype_code_expr(),
        ((pl.col("filetype") == study["data_filetype"]) if study["data_filetype"] is not None
         else pl.lit(False)).alias("isdata"),
        (pl.col("filetype") == "ext").alias("isext"),
        (pl.col("filetype") == "dirt_overlay").alias("isdirt"),
        (pl.col("filetype") == "nuwro_fake_data").alias("isnuwro"),
    ])
    # all_df.parquet files made before postprocessing.py zero-filled the fullosc-only
    # branches: null here becomes NaN in ROOT, where wc_fullosc==0 is always false.
    fullosc_cols = [c for c in ("wc_fullosc", "wc_fullosc_cv_weight")
                    if c in minimal.collect_schema().names()]
    if fullosc_cols:
        minimal = minimal.with_columns([pl.col(c).fill_null(0.0) for c in fullosc_cols])
    return minimal


def compute_spline_fractions(mc_df, spline_path):
    """Per-filetype fraction of MC events that carry spline weights, and its inverse
    (the weight that scales the surviving events back up to the full normalization).
    Keys-only left join against the spline parquet, so no list columns are read."""
    keys = ["filetype", "run", "subrun", "event"]
    spline_keys = pl.scan_parquet(spline_path).select(keys).with_columns(pl.lit(True).alias("_matched"))
    return (
        mc_df.lazy().select(keys)
        .join(spline_keys, on=keys, how="left")
        .group_by("filetype")
        .agg([pl.len().alias("num_events"), pl.col("_matched").sum().alias("num_with_spline_weights")])
        .with_columns((pl.col("num_with_spline_weights") / pl.col("num_events")).alias("fraction_with_spline_weights"))
        .with_columns((1.0 / pl.col("fraction_with_spline_weights")).alias("spline_processed_fraction_weight"))
        .select(["filetype", "fraction_with_spline_weights", "spline_processed_fraction_weight"])
        .collect(engine="streaming")
    )


def get_goal_pot(study):
    """{normalizing_run_period: goal POT} of the study's weighting config, read from
    all_df's norm_goal_pot_<config> helper column on the data-role rows (one value per
    group), so nothing is hardcoded.  Raises if a group carries more than one value."""
    name = study["weight_config_name"]
    nrp_col, goal_col = f"normalizing_run_period_{name}", f"norm_goal_pot_{name}"
    table = (
        pl.scan_parquet(f"{intermediate_files_location}/all_df.parquet")
        # the data-role rows, or in the Asimov study (no data role) the prediction rows
        .filter(pl.col("filetype") == study["data_filetype"] if study["data_filetype"] is not None
                else pl.col("filetype").is_in(study["prediction_filetypes"]) & pl.col(nrp_col).is_not_null())
        .group_by(nrp_col)
        .agg([pl.col(goal_col).min().alias("mn"), pl.col(goal_col).max().alias("mx")])
        .sort(nrp_col)
        .collect(engine="streaming")
    )
    goal = {}
    for row in table.iter_rows(named=True):
        nrp, mn, mx = row[nrp_col], row["mn"], row["mx"]
        # relative tolerance: some rows (the derived rad-corr / coherent rows) carry the goal POT
        # through a float32, e.g. 3.152e20 vs 3.1520000660e20
        if nrp is None or mn is None or mn <= 0 or not np.isclose(mn, mx, rtol=1e-6, atol=0):
            raise ValueError(f"inconsistent {goal_col} for normalizing run period {nrp!r}: min={mn}, max={mx}")
        goal[nrp] = float(mn)
    if not goal:
        raise ValueError(f"no {study['data_filetype'] or 'prediction'} rows with a {nrp_col} found in all_df")
    return goal


def print_goal_pot(goal, study):
    print(f"  {study['data_filetype'] or 'Asimov'} POT per normalizing run period:")
    for nrp, pot in goal.items():
        print(f"    {nrp:>4}: {pot:.4e}")
    print(f"  total POT (for the PROfit XML pot attributes): {sum(goal.values()):.4e}")


def save_nominal(training, output_dir, study):
    """Prediction + data role with spline weights -> study['nominal_output'].

    The minimal df (~30 scalar columns) is small enough to hold in memory; only the
    spline parquet with its 1000-wide list columns is big, and write_withspline_root
    streams that in bounded batches.  MC events without spline weights are dropped
    (inner join) and each filetype is weighted up by 1/fraction_with_spline_weights;
    the data role and EXT (no spline weights) are written with unit spline branches."""
    spline_path = f"{intermediate_files_location}/spline_weights_df.parquet"
    net_weight_col = study["net_weight_col"]

    print(f"Building nominal minimal df ({study['label']})...")
    minimal_df = build_minimal_df(training, study)
    unit_spline = [ft for ft in NO_SPLINE_FILETYPES
                   if ft == study["data_filetype"] or ft in study["prediction_filetypes"]]
    mc_df = minimal_df.filter(~pl.col("filetype").is_in(unit_spline)).collect(engine="streaming")
    data_df = minimal_df.filter(pl.col("filetype").is_in(unit_spline)).collect(engine="streaming")
    print(f"  {mc_df.height} MC events, {data_df.height} events written with unit spline branches ({unit_spline})")
    print(f"  preselected prediction total (before spline-fraction weighting): "
          f"{mc_df[net_weight_col].sum() + data_df.filter(pl.col('filetype') != study['data_filetype'])[net_weight_col].sum():.1f}")
    if study["data_filetype"] is not None:
        print(f"  preselected {study['data_filetype']} total: "
              f"{data_df.filter(pl.col('filetype') == study['data_filetype'])[net_weight_col].sum():.1f}")

    print("Merging spline weights...")
    fractions = compute_spline_fractions(mc_df, spline_path)
    for row in fractions.sort("filetype").iter_rows(named=True):
        frac = row["fraction_with_spline_weights"]
        print(f"    {row['filetype']}: fraction_with_spline_weights = "
              f"{frac if frac is None else f'{frac:.4f}'}")
    mc_df = mc_df.join(fractions, on="filetype", how="left")

    output_path = f"{output_dir}/{study['nominal_output']}"
    write_withspline_root(mc_df, data_df, spline_path, output_path, net_weight_col=net_weight_col)

    print_goal_pot(get_goal_pot(study), study)


# ============================================================================
# Detector variations
# ============================================================================

def score_detvar_df(training, extra_cols=()):
    """Return the scored DetVar minimal df (all vartypes): ids, flags, reco_category,
    wc_kine_reco_Enu, both DetVar CV-group weight columns and the prob_ columns, plus any
    extra_cols carried through untouched (the --nuwro DetVar rescale uses these to
    rescale the run-period mix)."""
    print("Building DetVar minimal dfs...")
    prob_cols = _prob_cols()

    model = xgb.XGBClassifier()
    model.load_model(f"{PROJECT_ROOT}/training_outputs/{training}/bdt.json")

    # The BDT was trained on the combined_training_vars of its time; if the variable
    # lists in src/ntuple_variables/ have changed since, positional inference would be
    # silently wrong (numpy input carries no feature names), so check the count first.
    n_model_features = model.get_booster().num_features()
    if len(TRAINING_VARS) != n_model_features:
        raise ValueError(
            f"Training variable mismatch for training '{training}': the BDT was trained with "
            f"{n_model_features} features but the current combined_training_vars has "
            f"{len(TRAINING_VARS)}. The variable lists in src/ntuple_variables/ have changed "
            f"since this BDT was trained -- retrain with src/train.py (and rerun so "
            f"predictions.parquet matches too)."
        )

    # Collect only the columns we need (ids + weight + inference vars), so the BDT
    # scores can be attached by position and we never hold the full detvar df.
    # dict.fromkeys dedups columns that are both an explicit id/weight and a training var
    # (e.g. wc_kine_reco_Enu is in TRAINING_VARS), which .select would reject as duplicate.
    keep = list(dict.fromkeys(
        ["filetype", "vartype", "run", "subrun", "event", "wc_kine_reco_Enu", DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL,
         GENIE_CV_WEIGHT_COL, GENIE_SPLINE_WEIGHT_COL]
        + TRAINING_VARS + list(extra_cols)))
    presel = (
        pl.scan_parquet(f"{intermediate_files_location}/detvar_presel_df_train_vars.parquet")
        .select(keep)
        .collect()
    )
    print(f"  {presel.height} detvar events")

    # batched inference over the training variables
    probs = []
    for start in tqdm(range(0, presel.height, DETVAR_INFERENCE_BATCH_SIZE), desc="detvar inference"):
        x = bdt_feature_matrix(presel.slice(start, DETVAR_INFERENCE_BATCH_SIZE), TRAINING_VARS)
        probs.append(model.predict_proba(x))
    probs = np.vstack(probs)

    presel = presel.with_columns([pl.Series(prob_cols[i], probs[:, i]) for i in range(len(prob_cols))])
    presel = presel.with_columns([pl.col(p).fill_null(-1) for p in prob_cols])
    presel = presel.with_columns(_reco_category_expr().alias("reco_category"))
    presel = presel.with_columns([
        _filetype_code_expr(),
        (pl.col("filetype") == "data").alias("isdata"),
        (pl.col("filetype") == "ext").alias("isext"),
        (pl.col("filetype") == "dirt_overlay").alias("isdirt"),
        genie_cv_weight_expr().cast(pl.Float64).alias(GENIE_CV_WEIGHT_OUT_COL),
    ])

    unknown_filetypes = presel.filter(pl.col("filetype_code") == 0)["filetype"].unique().to_list()
    if unknown_filetypes:
        raise ValueError(f"filetypes {unknown_filetypes} are missing from FILETYPE_CODES -- add them (append only)")

    detvar_minimal = presel.select(
        ["filetype", "filetype_code", "vartype", "run", "subrun", "event", "isdata", "isext", "isdirt",
         "reco_category", "wc_kine_reco_Enu", DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL, GENIE_CV_WEIGHT_OUT_COL]
        + prob_cols + list(extra_cols)
    )
    return detvar_minimal


def split_detvar_by_cv_group(detvar_minimal):
    """Split the scored DetVar df into {output name: df}, one per DETVAR_VARTYPES plus a
    second CV (DETVAR_CV_SCE_RECOMB2_NAME), each with the single net_weight column of its
    DetVar CV group.  Each variation is written with its own group's weight; the CV is
    written once per group, each with only the CV rows in that group (see
    df_helpers.detvar_weight_col)."""
    present = detvar_minimal["vartype"].unique().to_list()
    unexpected = [v for v in present if v not in DETVAR_VARTYPES]
    if unexpected:
        counts = detvar_minimal.filter(pl.col("vartype").is_in(unexpected)).group_by("vartype").agg(pl.len().alias("n"))
        print(f"  WARNING: skipping {counts.select(pl.col('n').sum()).item()} events with unexpected vartype(s) "
              f"{counts.to_dicts()} -- not writing ROOT files for them (likely mislabeled in create_detvar_df.py)")

    outputs = {}
    for name in DETVAR_VARTYPES + [DETVAR_CV_SCE_RECOMB2_NAME]:
        if name == "CV":
            vartype, weight_col = "CV", DETVAR_WEIGHT_COL
        elif name == DETVAR_CV_SCE_RECOMB2_NAME:
            vartype, weight_col = "CV", DETVAR_SCE_RECOMB2_WEIGHT_COL
        else:
            vartype, weight_col = name, detvar_weight_col(name)
        df = detvar_minimal.filter((pl.col("vartype") == vartype) & pl.col(weight_col).is_not_null())
        if df.height == 0:
            print(f"  WARNING: no events for detvar output '{name}'; skipping")
            continue
        n_dropped = detvar_minimal.filter((pl.col("vartype") == vartype) & pl.col(weight_col).is_null()).height
        if vartype != "CV" and n_dropped:
            raise ValueError(f"{n_dropped} '{vartype}' events have a null {weight_col}")
        outputs[name] = (
            df.with_columns(pl.col(weight_col).alias("net_weight"))
            .with_columns((pl.col("net_weight") / pl.col(GENIE_CV_WEIGHT_OUT_COL)).alias(NON_GENIE_NET_WEIGHT_COL))
            .drop([DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL])
        )
    return outputs


def write_detvar_files(detvar_outputs, output_dir, file_prefix="minimal_detvar_"):
    """Write one <file_prefix><name>_df.root per output of split_detvar_by_cv_group."""
    for name, df_to_save in detvar_outputs.items():
        output_path = f"{output_dir}/{file_prefix}{name}_df.root"
        write_df_to_root(df_to_save, output_path, desc=f"detvar {name}")



def rescale_detvar_weights(detvar_minimal, run_period_map, goal, drop_unmapped=False):
    """Multiply each DetVar event's weights (both CV-group weight columns) by (goal POT of
    its mapped group) / (the DetVar configs' goal POT of its own group, the same in both
    configs), see DETVAR_TO_NUWRO_RUN_PERIOD.  With drop_unmapped, DetVar events of run
    periods missing from run_period_map are dropped (CV and variations alike) instead of
    raising, see DETVAR_TO_GIBUU_RUN_PERIOD."""
    if drop_unmapped:
        dropped = detvar_minimal.filter(~pl.col("detailed_run_period").is_in(list(run_period_map)))
        print(f"  dropping {dropped.height} DetVar events of run periods "
              f"{sorted(dropped['detailed_run_period'].unique().to_list())} (not in this study)")
        detvar_minimal = detvar_minimal.filter(pl.col("detailed_run_period").is_in(list(run_period_map)))
    present = detvar_minimal["detailed_run_period"].unique().to_list()
    unmapped = sorted(p for p in present if p not in run_period_map)
    if unmapped:
        raise ValueError(f"DetVar detailed_run_period(s) {unmapped} are missing from the run-period map")
    missing_goal = sorted({run_period_map[p] for p in present} - set(goal))
    if missing_goal:
        raise ValueError(f"DetVar events map to run period(s) {missing_goal} that have no goal POT")

    goal_cols = list(DETVAR_GOAL_POT_COLS.values())
    for weight_col, goal_col in DETVAR_GOAL_POT_COLS.items():
        if detvar_minimal.filter(pl.col(weight_col).is_not_null()
                                 & (pl.col(goal_col).is_null() | (pl.col(goal_col) <= 0))).height:
            raise ValueError(f"DetVar rows with a {weight_col} but a null/zero {goal_col}")
    # the two configs share the per-group goal POT, so take whichever is set on the row
    detvar_goal = pl.coalesce(goal_cols).cast(pl.Float64)
    both_goals = detvar_minimal.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in goal_cols]))
    if both_goals.height and not np.allclose(both_goals[goal_cols[0]].to_numpy(), both_goals[goal_cols[1]].to_numpy()):
        raise ValueError(f"the DetVar configs' goal POTs ({goal_cols}) differ on the same rows")

    mapped = pl.col("detailed_run_period").replace_strict(run_period_map, return_dtype=pl.String)
    scale = mapped.replace_strict(goal, return_dtype=pl.Float64) / detvar_goal

    summary = (
        detvar_minimal.with_columns(scale.alias("_scale"))
        .group_by(["filetype", "detailed_run_period"])
        .agg([pl.len().alias("n"), pl.col("_scale").min().alias("scale_min"), pl.col("_scale").max().alias("scale_max")])
        .sort(["filetype", "detailed_run_period"])
    )
    print("  DetVar weight rescale (expected-full-dataset POT -> study POT), per filetype / detailed_run_period:")
    for row in summary.iter_rows(named=True):
        print(f"    {row['filetype']:<12} {row['detailed_run_period']:<7} -> group "
              f"{run_period_map[row['detailed_run_period']]:<3} x{row['scale_min']:.4f}  ({row['n']} events)")
        if abs(row["scale_min"] - row["scale_max"]) > 1e-6 * abs(row["scale_min"]):
            raise ValueError(f"non-constant rescale within {row['filetype']} {row['detailed_run_period']}: "
                             f"{row['scale_min']} .. {row['scale_max']}")

    return (
        detvar_minimal
        .with_columns([(pl.col(c) * scale).alias(c) for c in DETVAR_GOAL_POT_COLS])
        .drop(["detailed_run_period"] + goal_cols)
    )


def save_detvar(training, output_dir, study):
    if study["detvar_prefix"] is None:
        print(f"No DetVar files for this study ({study['label']}): its XML uses the open-data "
              f"minimal_detvar_* files, whose weights already target the expected full-dataset POT.")
        return
    run_period_map = study["detvar_run_period_map"]
    if run_period_map is None:
        detvar_minimal = score_detvar_df(training)
    else:
        detvar_minimal = score_detvar_df(training, extra_cols=["detailed_run_period", *DETVAR_GOAL_POT_COLS.values()])
        goal = get_goal_pot(study)
        print_goal_pot(goal, study)
        detvar_minimal = rescale_detvar_weights(detvar_minimal, run_period_map, goal,
                                                drop_unmapped=study.get("detvar_drop_unmapped", False))
    write_detvar_files(split_detvar_by_cv_group(detvar_minimal), output_dir, file_prefix=study["detvar_prefix"])


# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Write PROfit input ROOT files from the processed dataframes.")
    parser.add_argument("--training", default=DEFAULT_TRAINING,
                        help=f"training_outputs/<name> to read predictions + BDT from (default: {DEFAULT_TRAINING})")
    parser.add_argument("--output-dir", default=intermediate_files_location,
                        help="directory to write the ROOT files into (default: intermediate_files_location)")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--nuwro", action="store_true",
                       help="NuWro fake-data study: NuWro-POT weighting, NuWro fake data as the data role "
                            "(isdata == 1), DetVar weights rescaled to the NuWro POT; writes the *_nuwro_* files")
    which.add_argument("--gibuu", action="store_true",
                       help="GiBUU fake-data study: GiBUU-POT weighting of the run 4b/4c/4d overlays, GiBUU fake "
                            "data as the data role (isdata == 1), run 4b/4c/4d DetVar rescaled to the GiBUU POT; "
                            "writes the *_gibuu_* files")
    which.add_argument("--full-pred-asimov", action="store_true",
                       help="runs 1-5 full-prediction Asimov study: full_pred weighting (expected full-dataset POT), "
                            "full open-data prediction, no data role; writes minimal_withspline_full_pred_df.root "
                            "and reuses the open-data DetVar files")
    parser.add_argument("--no-splines", action="store_true", help="skip the nominal MC+data spline ROOT file")
    parser.add_argument("--no-detvar", action="store_true", help="skip the per-vartype detvar ROOT files")
    args = parser.parse_args()
    study = STUDIES["nuwro" if args.nuwro else "gibuu" if args.gibuu
                    else "full_pred_asimov" if args.full_pred_asimov else "open_data"]
    print(f"Study: {study['label']} ({study['net_weight_col']}, data role = {study['data_filetype']})")

    start = time.time()
    if not args.no_splines:
        save_nominal(args.training, args.output_dir, study)
    if not args.no_detvar:
        save_detvar(args.training, args.output_dir, study)
    print(f"Done in {format_duration(time.time() - start)}", flush=True)
    # All ROOT files are written and closed; skip Python/polars teardown, which can
    # segfault while ROOT is loaded (ROOT's signal handlers vs polars' Rust threads).
    os._exit(0)


if __name__ == "__main__":
    main()
