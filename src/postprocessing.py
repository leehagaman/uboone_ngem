import gc
import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

from collections import defaultdict

from ntuple_variables.variables import pandora_vector_vars, pandora_vector_vars_with_prefix, vector_columns
from signal_categories import topological_category_queries, topological_category_labels
from signal_categories import del1g_detailed_category_queries, del1g_detailed_category_labels
from signal_categories import del1g_simple_category_queries, del1g_simple_category_labels
from signal_categories import filetype_category_queries, filetype_category_labels
from signal_categories import erin_category_queries, erin_category_labels

from file_locations import intermediate_files_location
from pot_and_trigger_numbers import expected_full_dataset_data_POT_by_detailed_period

from pi0_dalitz_reweighting import get_dalitz_rest_frame_observables

from afro_1mu1p_selection import REQUIRED_RECO_SELECTION_COLUMNS, REQUIRED_TRUE_1MU1P_COLUMNS
from afro_1mu1p_selection import STV_COLUMN_NAMES, TRUE_STV_COLUMN_NAMES
from afro_1mu1p_selection import evaluate_reco_event as evaluate_afro_1mu1p_reco_event
from afro_1mu1p_selection import passes_wc_cuts as passes_afro_1mu1p_wc_cuts
from afro_1mu1p_selection import evaluate_true_1mu1p_kinematics as evaluate_afro_true_1mu1p_kinematics
from afro_1mu1p_selection import stv_columns_from_vectors

def change_dtypes(df):
    """
    Convert Float64 to Float32 and Int64 to Int32 to reduce memory usage.
    Clips Int64 values to Int32 range before conversion.
    """
    print("Converting dtypes to reduce memory usage...")
    memory_before = df.estimated_size() / (1024**3)
    print(f"Estimated memory usage before conversion: {memory_before:.4f} GB")
    print()

    # Get columns to convert
    float64_cols = [col for col, dtype in df.schema.items() if dtype == pl.Float64]
    int64_cols = [col for col, dtype in df.schema.items() if dtype == pl.Int64]

    print(f"Converting {len(float64_cols)} Float64 columns to Float32")
    print(f"Converting {len(int64_cols)} Int64 columns to Int32 (clipping values to Int32 range)")

    # Convert Float64 to Float32
    if float64_cols:
        df = df.with_columns([pl.col(col).cast(pl.Float32) for col in float64_cols])
        gc.collect()

    # Convert Int64 to Int32, clipping values to Int32 range
    # Int32 range: -2,147,483,648 to 2,147,483,647
    int32_min = -2147483648
    int32_max = 2147483647

    if int64_cols:
        # Clip values to Int32 range, then cast to Int32 in batches to limit peak memory
        print(f"Converting {len(int64_cols)} Int64 columns to Int32")
        batch_size = 50
        for i in range(0, len(int64_cols), batch_size):
            batch = int64_cols[i:i + batch_size]
            df = df.with_columns([
                pl.col(col).clip(int32_min, int32_max).cast(pl.Int32)
                for col in batch
            ])
            gc.collect()

    memory_after = df.estimated_size() / (1024**3)
    memory_saved_gb = memory_before - memory_after
    print(f"\nEstimated memory usage after conversion: {memory_after:.4f} GB")
    print(f"Memory saved: {memory_saved_gb:.4f} GB ({memory_saved_gb/memory_before*100:.1f}%)")

    return df



def _orthogonalization_masks():
    """Return the per-event-type Polars mask expressions used for orthogonalization.

    These define how the dedicated samples (ncdeltarad/nc_pi0/nue/numucc_pi0 overlays) and the
    inclusive nu_overlay are split into non-overlapping truth classes, plus the
    simple per-filetype masks (dirt/ext/nuwro/gibuu/del1g/iso1g/fullosc/rad_corr_sim/data).  Returned as a
    dict so both do_orthogonalization_and_POT_weighting and the weighting helpers
    share one definition.
    """
    def is_filetype(filetype):
        return pl.col("filetype") == filetype

    # ── Truth building blocks ──
    in_fv = pl.col("wc_truth_vtxInside") == 1
    is_nc = pl.col("wc_truth_isCC") == 0
    is_cc = pl.col("wc_truth_isCC") == 1
    is_nue = pl.col("wc_truth_nuPdg").abs() == 12
    is_numu = pl.col("wc_truth_nuPdg") == 14
    one_prim_pi0 = pl.col("wc_truth_NprimPio") == 1
    # wc_truth_NCDelta flags both NC and CC Delta radiative, so is_nc is required below
    delta_rad = pl.col("wc_truth_NCDelta") == 1

    # ── Truth classes covered by a dedicated sample (all mutually disjoint) ──
    # NC Delta rad takes precedence over NC 1pi0: the ~1.5% of NC Delta rad events
    # that also have one primary pi0 belong to the NC Delta rad class (and are dropped
    # from nc_pi0_overlay).
    true_nc_delta_rad = is_nc & delta_rad & in_fv
    true_nc_1pi0 = is_nc & one_prim_pi0 & in_fv & ~true_nc_delta_rad
    true_nue_cc = is_cc & is_nue & in_fv
    true_numucc_pi0 = is_cc & is_numu & one_prim_pi0 & in_fv

    # Each class is taken from its dedicated sample and from nu_overlay (combined POT);
    # nu_overlay keeps everything else as "other".
    masks = {}
    masks["ncdeltarad_overlay_true_nc_delta_rad"] = is_filetype("ncdeltarad_overlay") & true_nc_delta_rad
    masks["nu_overlay_true_nc_delta_rad"] = is_filetype("nu_overlay") & true_nc_delta_rad
    masks["nc_pi0_overlay_true_nc_1pi0"] = is_filetype("nc_pi0_overlay") & true_nc_1pi0
    masks["nu_overlay_true_nc_1pi0"] = is_filetype("nu_overlay") & true_nc_1pi0
    masks["nue_overlay_true_nue_cc"] = is_filetype("nue_overlay") & true_nue_cc
    masks["nu_overlay_true_nue_cc"] = is_filetype("nu_overlay") & true_nue_cc
    masks["numucc_pi0_overlay_true_numucc_pi0"] = is_filetype("numucc_pi0_overlay") & true_numucc_pi0
    masks["nu_overlay_true_numucc_pi0"] = is_filetype("nu_overlay") & true_numucc_pi0
    masks["nu_overlay_other"] = is_filetype("nu_overlay") & ~(
        true_nc_delta_rad | true_nc_1pi0 | true_nue_cc | true_numucc_pi0
    )

    # ── Samples taken whole ──
    masks["dirt"] = is_filetype("dirt_overlay")
    masks["ext"] = is_filetype("ext")
    masks["nuwro"] = is_filetype("nuwro_fake_data")
    masks["gibuu"] = is_filetype("gibuu_fake_data")
    # del1g minus its nueCC events (in or out of FV): the sample is used for the 1gamma
    # NC / numuCC BDT training classes, and a nueCC event with one photon deleted is an
    # electron + photon event that belongs in neither those classes nor any prediction
    masks["del1g"] = is_filetype("delete_one_gamma_overlay") & ~(is_cc & is_nue)
    masks["iso1g"] = is_filetype("isotropic_one_gamma_overlay")
    masks["fullosc"] = is_filetype("fullosc_overlay")
    masks["rad_corr_sim"] = is_filetype("numucc_rad_corr_sim")
    masks["data"] = is_filetype("data")
    return masks


def orthogonalization_combined_mask():
    """The union of all _orthogonalization_masks: the rows do_orthogonalization_and_POT_weighting keeps.
    Every mask uses only raw ntuple columns, so it can also be applied when the per-file dfs are read."""
    masks = _orthogonalization_masks()
    return (
        masks["ncdeltarad_overlay_true_nc_delta_rad"] | masks["nu_overlay_true_nc_delta_rad"]
        | masks["nc_pi0_overlay_true_nc_1pi0"] | masks["nu_overlay_true_nc_1pi0"]
        | masks["numucc_pi0_overlay_true_numucc_pi0"] | masks["nu_overlay_true_numucc_pi0"]
        | masks["nue_overlay_true_nue_cc"] | masks["nu_overlay_true_nue_cc"]
        | masks["nu_overlay_other"]
        | masks["dirt"] | masks["ext"] | masks["nuwro"] | masks["gibuu"] | masks["del1g"] | masks["iso1g"] | masks["fullosc"] | masks["rad_corr_sim"] | masks["data"]
    )


# Filetypes whose base (cv*spline) weight is forced to 1.0: real data, cosmic
# EXT, and NuWro / GiBUU fake data (different generators, so GENIE tune/spline weights
# do not apply).  In configs where these play the "data" role their net weight
# is goal_pot / their own POT; in configs where they are excluded they get a
# null weight instead.
UNIT_BASE_WEIGHT_FILETYPES = ("data", "ext", "nuwro_fake_data", "gibuu_fake_data")

# Source of the GENIE CV (MicroBooNE tune) and spline weights that form the base weight.
#
# Since 2026-09-10 these are the Pandora ntuple's `weightTune` / `weightSpline`
# (nuselection/NeutrinoSelectionFilter, loaded with the pandora_ prefix), NOT WC's
# T_eval weight_cv / weight_spline.  In events with more than one GENIE interaction
# (pile-up in one spill; ~79% of dirt events, ~0.3% of nu_overlay) WC's weight_cv (and,
# in Runs 1-3, weight_spline) is taken from a different MCTruth than the neutrino that
# WC's own truth_nu* branches -- and every other tree -- report, ~60% of the time.  The
# Pandora values are consistent with that neutrino (tune != 1 exactly for CC QE / CC MEC,
# == 1 otherwise) and with the stored GENIE universes, whose universe 0 IS weightTune.
# See ipynb_notebooks/genie_tune_weight_mismatch.ipynb.  The WC columns are kept
# untouched in the dataframes (wc_weight_cv, wc_weight_spline) for comparison; the
# validity clamp below (non-finite, <= 0 or > 30 -> 1.0) also covers the raw Pandora
# pathologies (0, inf, negative values), which WC sanitizes to 1.0 on its side.
GENIE_CV_WEIGHT_COL = "pandora_weightTune"
GENIE_SPLINE_WEIGHT_COL = "pandora_weightSpline"
WC_CV_WEIGHT_COL = "wc_weight_cv"
WC_SPLINE_WEIGHT_COL = "wc_weight_spline"


def genie_base_weight_expr():
    """Polars expression for the sanitized GENIE base weight: cv*spline from the
    GENIE_CV_WEIGHT_COL / GENIE_SPLINE_WEIGHT_COL columns, forced to 1.0 for the
    UNIT_BASE_WEIGHT_FILETYPES and wherever the product is null, non-finite, <= 0 or > 30
    (invalid or sentinel values)."""
    weight_temp = pl.col(GENIE_CV_WEIGHT_COL) * pl.col(GENIE_SPLINE_WEIGHT_COL)
    return (
        pl.when(pl.col("filetype").is_in(list(UNIT_BASE_WEIGHT_FILETYPES)))
        .then(pl.lit(1.0))
        .when(
            weight_temp.is_null() | weight_temp.is_nan() | weight_temp.is_infinite() |
            (weight_temp <= 0.0) | (weight_temp > 30.0)
        )
        .then(pl.lit(1.0))
        .otherwise(weight_temp)
    )


def report_cv_weight_source_mismatch(df, tol=0.05):
    """Print, per filetype, how often the Pandora tune weight (used) and WC's weight_cv
    (kept for debugging) disagree by more than `tol`, among rows where both are valid.
    Large fractions are expected for dirt (multi-interaction events); anything
    substantial elsewhere would point at a misaligned nuselection tree."""
    if WC_CV_WEIGHT_COL not in df.columns or GENIE_CV_WEIGHT_COL not in df.columns:
        return
    valid = (
        pl.col(WC_CV_WEIGHT_COL).is_finite() & (pl.col(WC_CV_WEIGHT_COL) > 0)
        & pl.col(GENIE_CV_WEIGHT_COL).is_finite() & (pl.col(GENIE_CV_WEIGHT_COL) > 0)
        & ~pl.col("filetype").is_in(list(UNIT_BASE_WEIGHT_FILETYPES))
    )
    # lazy, so only the columns used here are filtered (an eager filter copies every column)
    rep = (
        df.lazy().filter(valid)
        .group_by("filetype")
        .agg([
            pl.len().alias("n_valid"),
            (((pl.col(GENIE_CV_WEIGHT_COL) / pl.col(WC_CV_WEIGHT_COL)) - 1).abs() > tol).mean().alias("frac_mismatch"),
        ])
        .sort("filetype")
        .collect()
    )
    print(f"  CV weight source check ({GENIE_CV_WEIGHT_COL} vs {WC_CV_WEIGHT_COL}, |ratio-1| > {tol:.0%}):")
    for row in rep.iter_rows(named=True):
        print(f"    {row['filetype']:<28} n={row['n_valid']:>9,}  mismatch fraction = {row['frac_mismatch']:.4f}")


def _build_normalizing_run_period_expr(run_period_map):
    """when/then chain mapping detailed_run_period -> normalizing_run_period (else null)."""
    expr = None
    for drp, nrp in run_period_map.items():
        cond = pl.col("detailed_run_period") == drp
        expr = pl.when(cond).then(pl.lit(nrp)) if expr is None else expr.when(cond).then(pl.lit(nrp))
    return expr.otherwise(pl.lit(None).cast(pl.String))


def _compute_config_pot_dics(pot_dic, config):
    """Compute, for one weighting config, the three per-(filetype, normalizing_run_period)
    and per-normalizing_run_period POT dictionaries used to build the weight.

    Returns (normalizing_run_period_pot_dic, norm_goal_pot_dic, summed_POT_dics) where
    summed_POT_dics maps each overlap class name to its per-normalizing_run_period dict.
    """
    run_period_map = config["run_period_map"]
    normalizing_run_periods = sorted(set(run_period_map.values()))

    # POT per (filetype, normalizing_run_period); detailed periods not in the map
    # are simply dropped (their events get a null weight in this config).
    normalizing_run_period_pot_dic = defaultdict(float)
    for (filetype, drp), v in pot_dic.items():
        nrp = run_period_map.get(drp)
        if nrp is not None:
            normalizing_run_period_pot_dic[(filetype, nrp)] += v

    # Goal (target) POT per normalizing_run_period.
    norm_goal_pot_dic = {nrp: 0.0 for nrp in normalizing_run_periods}
    if config.get("goal_pot") is not None:
        # explicit per-group target POT (e.g. expected full-dataset POT)
        for nrp in normalizing_run_periods:
            if nrp not in config["goal_pot"]:
                raise ValueError(f"config '{config['name']}': goal_pot missing normalizing_run_period {nrp}")
            norm_goal_pot_dic[nrp] = float(config["goal_pot"][nrp])
    else:
        # sum the "goal" filetypes' POT per group (e.g. data, or nuwro fake data)
        goal_filetypes = config["goal_pot_filetypes"]
        goal_in_files = False
        for (filetype, drp), v in pot_dic.items():
            if filetype in goal_filetypes:
                nrp = run_period_map.get(drp)
                if nrp is not None:
                    goal_in_files = True
                    norm_goal_pot_dic[nrp] += v
        if goal_in_files:
            if config.get("total_pot") is not None:
                total = sum(norm_goal_pot_dic.values())
                scale = config["total_pot"] / total
                norm_goal_pot_dic = {k: v * scale for k, v in norm_goal_pot_dic.items()}
        else:
            # no goal-filetype POT present at all: normalize each group to its
            # nu_overlay CV POT instead.  (DetVar used to rely on this; it now passes
            # an explicit goal_pot.)  Groups without nu_overlay POT stay at 0 here and
            # are caught by the zero-goal check in _add_config_weight_columns.
            for (filetype, nrp), v in normalizing_run_period_pot_dic.items():
                if filetype == 'nu_overlay':
                    norm_goal_pot_dic[nrp] += v

    # Summed POTs for the overlapping truth classes (a dedicated sample plus the
    # inclusive nu_overlay share one combined denominator per group).
    summed = {"nc_delta_rad": {}, "nc_1pi0": {}, "nue_cc": {}, "numucc_pi0": {}}
    for nrp in normalizing_run_periods:
        summed["nc_delta_rad"][nrp] = 0.0
        summed["nc_1pi0"][nrp] = 0.0
        summed["nue_cc"][nrp] = 0.0
        summed["numucc_pi0"][nrp] = 0.0
    for (filetype, nrp), v in normalizing_run_period_pot_dic.items():
        if filetype in ('ncdeltarad_overlay', 'nu_overlay'):
            summed["nc_delta_rad"][nrp] += v
        if filetype in ('nc_pi0_overlay', 'nu_overlay'):
            summed["nc_1pi0"][nrp] += v
        if filetype in ('nue_overlay', 'nu_overlay'):
            summed["nue_cc"][nrp] += v
        if filetype in ('numucc_pi0_overlay', 'nu_overlay'):
            summed["numucc_pi0"][nrp] += v

    return dict(normalizing_run_period_pot_dic), norm_goal_pot_dic, summed


def _add_config_weight_columns(df, pot_dic, masks, config):
    """Add one weighting config's columns to df (suffixed by config['name']):
        normalizing_run_period_<name>, norm_goal_pot_<name>,
        wc_normrunperiod_eventtype_POT_<name>, and config['weight_col'].

    Rows whose detailed_run_period is not in the config's run_period_map, or whose
    filetype is in config['exclude_filetypes'], get a null weight (and are skipped
    by the validation).  Assumes weight_cv_weight_spline already exists on df.
    """
    name = config["name"]
    weight_col = config["weight_col"]
    run_period_map = config["run_period_map"]
    exclude_filetypes = set(config.get("exclude_filetypes", []))
    normalizing_run_periods = sorted(set(run_period_map.values()))

    nrp_col = f"normalizing_run_period_{name}"
    goal_col = f"norm_goal_pot_{name}"
    eventtype_pot_col = f"wc_normrunperiod_eventtype_POT_{name}"

    print(f"  config '{name}': computing POT dictionaries...")
    normalizing_run_period_pot_dic, norm_goal_pot_dic, summed = _compute_config_pot_dics(pot_dic, config)

    print(f"    normalizing_run_period_pot_dic: {dict(sorted(normalizing_run_period_pot_dic.items()))}")
    print(f"    norm_goal_pot_dic: {dict(sorted(norm_goal_pot_dic.items()))}")

    # normalizing_run_period column for this config
    df = df.with_columns(_build_normalizing_run_period_expr(run_period_map).alias(nrp_col))

    # goal POT column
    goal_expr = None
    for nrp, pot_val in norm_goal_pot_dic.items():
        cond = pl.col(nrp_col) == nrp
        goal_expr = pl.when(cond).then(pl.lit(pot_val)) if goal_expr is None else goal_expr.when(cond).then(pl.lit(pot_val))
    goal_expr = goal_expr.otherwise(pl.lit(None).cast(pl.Float64))
    df = df.with_columns(goal_expr.alias(goal_col))

    # per-(filetype, normalizing_run_period) denominator POT, with summed-POT
    # overrides for the overlapping truth classes
    eventtype_expr = None
    for (filetype, nrp), normalizing_pot in sorted(normalizing_run_period_pot_dic.items()):
        if normalizing_pot == 0:
            raise ValueError(f"config '{name}': normalizing_pot is zero for {filetype} {nrp}!")
        cond = (pl.col("filetype") == filetype) & (pl.col(nrp_col) == nrp)
        eventtype_expr = pl.when(cond).then(pl.lit(normalizing_pot)) if eventtype_expr is None else eventtype_expr.when(cond).then(pl.lit(normalizing_pot))
    eventtype_expr = eventtype_expr.otherwise(pl.lit(None).cast(pl.Float64))

    for nrp in normalizing_run_periods:
        in_nrp = pl.col(nrp_col) == nrp
        eventtype_expr = (
            pl.when(masks["ncdeltarad_overlay_true_nc_delta_rad"] & in_nrp).then(pl.lit(summed["nc_delta_rad"][nrp]))
            .when(masks["nu_overlay_true_nc_delta_rad"] & in_nrp).then(pl.lit(summed["nc_delta_rad"][nrp]))
            .when(masks["nc_pi0_overlay_true_nc_1pi0"] & in_nrp).then(pl.lit(summed["nc_1pi0"][nrp]))
            .when(masks["nu_overlay_true_nc_1pi0"] & in_nrp).then(pl.lit(summed["nc_1pi0"][nrp]))
            .when(masks["numucc_pi0_overlay_true_numucc_pi0"] & in_nrp).then(pl.lit(summed["numucc_pi0"][nrp]))
            .when(masks["nu_overlay_true_numucc_pi0"] & in_nrp).then(pl.lit(summed["numucc_pi0"][nrp]))
            .when(masks["nue_overlay_true_nue_cc"] & in_nrp).then(pl.lit(summed["nue_cc"][nrp]))
            .when(masks["nu_overlay_true_nue_cc"] & in_nrp).then(pl.lit(summed["nue_cc"][nrp]))
            .otherwise(eventtype_expr)
        )
    df = df.with_columns(eventtype_expr.alias(eventtype_pot_col))

    # rows that legitimately have no weight in this config: unmapped run period or
    # excluded filetype
    valid_row = pl.col(nrp_col).is_not_null()
    if exclude_filetypes:
        valid_row = valid_row & ~pl.col("filetype").is_in(list(exclude_filetypes))

    # validate denominator on the rows that should have a weight
    # lazy with only the columns needed here: an eager filter copies every column, which the
    # ~25M-row DetVar df cannot afford
    check_df = (df.lazy().filter(valid_row)
                .select(list(dict.fromkeys([eventtype_pot_col, goal_col, "filetype", "detailed_run_period", nrp_col])))
                .collect())
    if check_df[eventtype_pot_col].is_null().any() or (check_df[eventtype_pot_col] == 0).any():
        num_null = check_df[eventtype_pot_col].is_null().sum()
        num_zero = (check_df[eventtype_pot_col] == 0).sum()
        zeros_df = check_df.filter((check_df[eventtype_pot_col] == 0) | check_df[eventtype_pot_col].is_null())
        for i in range(min(zeros_df.height, 10)):
            print(f"    {eventtype_pot_col}={zeros_df[eventtype_pot_col][i]}, filetype={zeros_df['filetype'][i]}, "
                  f"detailed_run_period={zeros_df['detailed_run_period'][i]}, {nrp_col}={zeros_df[nrp_col][i]}")
        raise ValueError(f"config '{name}': {eventtype_pot_col} has {num_null} null and {num_zero} zero values!")

    # validate the goal POT on the rows that should have a weight: a zero (or null)
    # goal would silently give every event in that normalizing run period weight 0
    # (e.g. a period with no goal-filetype POT, or with no nu_overlay POT in the
    # nu_overlay-fallback case), which no other check catches
    zero_goal_df = check_df.filter(pl.col(goal_col).is_null() | (pl.col(goal_col) <= 0))
    if zero_goal_df.height > 0:
        combos = (
            zero_goal_df.group_by(["filetype", "detailed_run_period", nrp_col])
            .agg(pl.len().alias("n_events"))
            .sort(["filetype", "detailed_run_period"])
            .to_dicts()
        )
        raise ValueError(
            f"config '{name}': {zero_goal_df.height} rows that should be weighted have a zero/null goal POT "
            f"({goal_col}), so they would all silently get weight 0! Affected (filetype, detailed_run_period, "
            f"{nrp_col}): {combos}. norm_goal_pot_dic={dict(sorted(norm_goal_pot_dic.items()))}"
        )

    # net weight = base (cv*spline, or 1.0 for data/ext/nuwro) * goal/denominator,
    # null where the row has no weight in this config
    weight_expr = (
        pl.when(valid_row)
        .then(pl.col("weight_cv_weight_spline") * (pl.col(goal_col) / pl.col(eventtype_pot_col)))
        .otherwise(pl.lit(None).cast(pl.Float64))
    )
    df = df.with_columns(weight_expr.alias(weight_col))

    weight_check_df = df.lazy().filter(valid_row).select(weight_col).collect()
    if weight_check_df[weight_col].is_null().any() or weight_check_df[weight_col].is_nan().any() or weight_check_df[weight_col].is_infinite().any():
        num_null = weight_check_df[weight_col].is_null().sum()
        num_nan = weight_check_df[weight_col].is_nan().sum()
        num_infinite = weight_check_df[weight_col].is_infinite().sum()
        raise ValueError(f"config '{name}': {weight_col} has {num_null} null, {num_nan} nan, {num_infinite} infinite values!")

    n_weighted = weight_check_df.height
    print(f"    -> {weight_col}: {n_weighted} weighted events "
          f"(of {df.height}; {df.height - n_weighted} get null weight)")
    return df


def do_orthogonalization_and_POT_weighting(df, pot_dic, weight_configs):
    """Orthogonalize the combined dataframe and add one net-weight column per config.

    Orthogonalization (row filtering + the cv*spline base weight) is done once and
    is config-independent.  Then, for each entry in ``weight_configs``, a separate
    POT-normalized net-weight column (and its suffixed helper columns) is added, so
    the same dataframe can be histogrammed at several different normalizations
    (e.g. full-dataset prediction, runs-1-5 open data, NuWro fake data).

    ``weight_configs`` is a list of dicts, each with keys:
        name              : str, suffix for this config's helper columns
        weight_col        : str, output net-weight column name
        run_period_map    : dict detailed_run_period -> normalizing_run_period;
                            detailed periods absent from the map get a null weight
        goal_pot          : dict normalizing_run_period -> target POT, or None
        goal_pot_filetypes: list of filetypes whose POT sum is the per-group goal
                            when goal_pot is None (e.g. ["data"] or ["nuwro_fake_data"])
        total_pot         : float or None; if set (and goal_pot is None), rescale the
                            summed goal POT so its total equals this value
        exclude_filetypes : list of filetypes to give a null weight in this config

    Returns the orthogonalized dataframe with all configs' weight columns added.
    """
    print("in do_orthogonalization_and_POT_weighting")
    print(f"  weight configs: {[c['name'] for c in weight_configs]}")

    print("pot_dic:")
    for k, v in sorted(pot_dic.items(), key=lambda item: item[0]):
        print(f"    {k}: {v}")
    print()

    masks = _orthogonalization_masks()

    original_length = df.height

    # ── Orthogonalization: keep only the events we want (config-independent) ──
    print("applying combined (orthogonalization) mask...")
    combined_mask = orthogonalization_combined_mask()
    # a filter copies every column, so skip it when every row passes (create_detvar_df applies
    # the mask while reading, and a second full copy of the DetVar df does not fit in memory)
    n_keep = df.select(combined_mask.sum()).item()
    if n_keep < original_length:
        df = df.filter(combined_mask)
        gc.collect()

    # ── Base weight: cv*spline (Pandora weightTune*weightSpline, see GENIE_CV_WEIGHT_COL),
    #    forced to 1.0 for data/ext/nuwro/gibuu and invalid ──
    print(f"adding base weight_cv_weight_spline (from {GENIE_CV_WEIGHT_COL} * {GENIE_SPLINE_WEIGHT_COL})...")
    missing = [c for c in (GENIE_CV_WEIGHT_COL, GENIE_SPLINE_WEIGHT_COL) if c not in df.columns]
    if missing:
        raise ValueError(
            f"columns {missing} are missing: the per-file dataframes predate the switch of the GENIE CV "
            f"weight source to the Pandora tree (2026-09-10) -- recreate them with create_df.py --create_file_dfs")
    report_cv_weight_source_mismatch(df)
    weight_temp = genie_base_weight_expr()
    # nue_overlay: fold in the flux-sampling reweight
    # (create_df.add_nue_flux_sampling_weight), the target/sample ratio of the
    # cv*spline-weighted events/POT spectrum, on top of cv*spline (so the product
    # reproduces the target spectrum exactly).  Applied after the
    # validity clamp above (like the fullosc weight below) because it is
    # legitimately 0 (zero-target bins, energies past the table's range), which
    # the <=0 clamp would otherwise turn into 1.
    if (df["filetype"] == "nue_overlay").any():
        if "nue_flux_sampling_weight" not in df.columns:
            raise ValueError("nue_overlay events present but the nue_flux_sampling_weight column is missing "
                             "(recreate the per-file dataframes with create_df.py)!")
        weight_temp = (
            pl.when(pl.col("filetype") == "nue_overlay")
            .then(weight_temp * pl.col("nue_flux_sampling_weight"))
            .otherwise(weight_temp)
        )
    # fullosc appearance sample: fold in fullosc_cv_weight (the per-event weight
    # recovering the numu-parent flux for the matched nue event).  Applied after
    # the validity clamp above because fullosc_cv_weight legitimately ranges well
    # past the 30.0 cv*spline sanity cap.
    if "wc_fullosc_cv_weight" in df.columns:
        # Only the fullosc sample carries these branches, so the diagonal concat
        # leaves them null for every other filetype -- which becomes NaN in ROOT,
        # where a wc_fullosc==0 selection is always false.  Make them real zeros.
        df = df.with_columns([
            pl.col(c).fill_null(0.0)
            for c in ("wc_fullosc", "wc_fullosc_cv_weight",
                      "wc_numu_nue_xs_ratio_weight", "wc_numu_nue_xs_ratio_weight_bar")
            if c in df.columns
        ])
        weight_temp = (
            pl.when(pl.col("filetype") == "fullosc_overlay")
            .then(weight_temp * pl.col("wc_fullosc_cv_weight"))
            .otherwise(weight_temp)
        )
        # total nue/numu energy-dependent cross-section ratio: the fullosc event was
        # simulated as a nue but should carry the numu-flux normalization, so reweight
        # by sigma_nue/sigma_numu at the event energy.  The nu and nubar ratios are
        # separate branches; pick by the sign of the matched nue's truth PDG.
        if "wc_numu_nue_xs_ratio_weight" in df.columns:
            xs_ratio_temp = (
                pl.when(pl.col("wc_truth_nuPdg") > 0)
                .then(pl.col("wc_numu_nue_xs_ratio_weight"))
                .otherwise(pl.col("wc_numu_nue_xs_ratio_weight_bar"))
            )
            weight_temp = (
                pl.when(pl.col("filetype") == "fullosc_overlay")
                .then(weight_temp * xs_ratio_temp)
                .otherwise(weight_temp)
            )
    df = df.with_columns([weight_temp.alias("weight_cv_weight_spline")])

    if df["weight_cv_weight_spline"].is_null().any() or df["weight_cv_weight_spline"].is_nan().any() or df["weight_cv_weight_spline"].is_infinite().any():
        num_null = df["weight_cv_weight_spline"].is_null().sum()
        num_nan = df["weight_cv_weight_spline"].is_nan().sum()
        num_infinite = df["weight_cv_weight_spline"].is_infinite().sum()
        raise ValueError(f"weight_cv_weight_spline has {num_null} null, {num_nan} nan or {num_infinite} infinite values!")

    # ── Per-config net weights ──
    print("adding per-config net weights...")
    seen_names, seen_cols = set(), set()
    for config in weight_configs:
        if config["name"] in seen_names:
            raise ValueError(f"duplicate weight config name: {config['name']}")
        if config["weight_col"] in seen_cols:
            raise ValueError(f"duplicate weight_col: {config['weight_col']}")
        seen_names.add(config["name"])
        seen_cols.add(config["weight_col"])
        df = _add_config_weight_columns(df, pot_dic, masks, config)
        gc.collect()

    print(f"When combining different file types, went from {original_length} to {df.height} events")

    return df


ROOTINO_RUNS_1_3_PERIODS = ["1", "2", "3"]
ROOTINO_RUNS_4_5_PERIODS = ["4a", "4b", "4c", "4d", "4bcd", "5"]


def _rootino_scale_for_config(pot_dic, config):
    """Return the runs-1-5 / runs-4-5 ROOTino scale factor for one weighting config,
    or None if the config has no runs-1-3 contribution to redistribute.

    The known-bad runs-1-3 ROOTino events are zeroed; to preserve the total ROOTino
    rate, the runs-4-5 ROOTino events are scaled up by (total goal POT) /
    (runs-4-5 goal POT) in this config's normalization.  When the config has no
    runs-1-3 normalizing group (e.g. run4b_only) those two are equal -> no-op.
    """
    run_period_map = config["run_period_map"]
    _, norm_goal_pot_dic, _ = _compute_config_pot_dics(pot_dic, config)

    # classify each normalizing_run_period as runs-1-3 or runs-4-5 (must not mix)
    nrp_is_runs45 = {}
    for drp, nrp in run_period_map.items():
        is45 = drp in ROOTINO_RUNS_4_5_PERIODS
        if nrp in nrp_is_runs45 and nrp_is_runs45[nrp] != is45:
            raise ValueError(
                f"config '{config['name']}': normalizing_run_period {nrp} mixes runs 1-3 and runs 4-5 "
                f"detailed periods; cannot define a ROOTino scale"
            )
        nrp_is_runs45[nrp] = is45

    total_goal = sum(norm_goal_pot_dic.values())
    runs_4_5_goal = sum(v for nrp, v in norm_goal_pot_dic.items() if nrp_is_runs45.get(nrp))
    if runs_4_5_goal == 0 or total_goal == runs_4_5_goal:
        return None
    return total_goal / runs_4_5_goal


def apply_rootino_correction(df, pot_dic, weight_configs):
    """Correct for known-bad ROOTino (Delta(1600), glee_GTruth_ResNum == 9) events in runs 1-3 files.

    Applied once per weighting config.  For each config's weight column, the runs
    1-3 ROOTino events are zeroed and the runs 4-5 ROOTino events are scaled up by
    that config's (total goal POT) / (runs 4-5 goal POT) so the total ROOTino
    contribution is preserved in that config's normalization.  Each config's
    original weight is saved in pre_rootino_<weight_col>.  Configs with no runs-1-3
    normalizing group are left unchanged.
    """
    print("in apply_rootino_correction")

    known_periods = set(ROOTINO_RUNS_1_3_PERIODS) | set(ROOTINO_RUNS_4_5_PERIODS)
    unknown_periods = sorted({rp for (_ft, rp) in pot_dic.keys() if rp not in known_periods})
    if unknown_periods:
        raise ValueError(
            f"apply_rootino_correction: pot_dic contains unknown detailed_run_period(s) {unknown_periods}; "
            f"expected one of {sorted(known_periods)}"
        )

    is_rootino = pl.col("glee_GTruth_ResNum") == 9
    in_runs_1_3 = pl.col("detailed_run_period").is_in(ROOTINO_RUNS_1_3_PERIODS)
    in_runs_4_5 = pl.col("detailed_run_period").is_in(ROOTINO_RUNS_4_5_PERIODS)

    for config in weight_configs:
        weight_col = config["weight_col"]
        scale = _rootino_scale_for_config(pot_dic, config)
        if scale is None:
            print(f"    config '{config['name']}' ({weight_col}): no runs 1-3 normalization, skipping")
            continue
        print(f"    config '{config['name']}' ({weight_col}): runs 1-5 / runs 4-5 scale = {scale:.4f}")

        pre_col = f"pre_rootino_{weight_col}"
        df = df.with_columns(pl.col(weight_col).alias(pre_col))

        new_weight = (
            pl.when(pl.col(weight_col).is_null()).then(pl.col(weight_col)) # excluded from this config: stays null, not 0
            .when(is_rootino & in_runs_1_3).then(pl.lit(0.0))
            .when(is_rootino & in_runs_4_5).then(pl.col(weight_col) * scale)
            .otherwise(pl.col(weight_col))
        )
        df = df.with_columns(new_weight.cast(pl.Float32).alias(weight_col))

    n_zeroed = df.filter(is_rootino & in_runs_1_3).height
    n_scaled = df.filter(is_rootino & in_runs_4_5).height
    print(f"    {n_zeroed} runs 1-3 ROOTino events zeroed, {n_scaled} runs 4-5 ROOTino events scaled (per config)")

    return df


def do_wc_postprocessing(df):

    # Extra reco variables
    proton_nums_5_MeV  = []
    proton_nums_10_MeV = []
    proton_nums_15_MeV = []
    proton_nums_20_MeV = []
    proton_nums_25_MeV = []
    proton_nums_30_MeV = []
    proton_nums_35_MeV = []
    proton_nums_40_MeV = []
    proton_nums_45_MeV = []
    proton_nums_50_MeV = []
    other_track_nums_5_MeV  = []
    other_track_nums_10_MeV = []
    other_track_nums_15_MeV = []
    other_track_nums_20_MeV = []
    other_track_nums_25_MeV = []
    other_track_nums_30_MeV = []
    other_track_nums_35_MeV = []
    other_track_nums_40_MeV = []
    other_track_nums_45_MeV = []
    other_track_nums_50_MeV = []
    energy_lists = df["wc_kine_energy_particle"].to_numpy()
    pdg_lists = df["wc_kine_particle_type"].to_numpy()
    for i in tqdm(range(df.shape[0]), desc="Adding WC reco particle multiplicity", mininterval=10):
        proton_num_5_MeV = 0
        proton_num_10_MeV = 0
        proton_num_15_MeV = 0
        proton_num_20_MeV = 0
        proton_num_25_MeV = 0
        proton_num_30_MeV = 0
        proton_num_35_MeV = 0
        proton_num_40_MeV = 0
        proton_num_45_MeV = 0
        proton_num_50_MeV = 0
        other_track_num_5_MeV = 0
        other_track_num_10_MeV = 0
        other_track_num_15_MeV = 0
        other_track_num_20_MeV = 0
        other_track_num_25_MeV = 0
        other_track_num_30_MeV = 0
        other_track_num_35_MeV = 0
        other_track_num_40_MeV = 0
        other_track_num_45_MeV = 0
        other_track_num_50_MeV = 0

        energy_list = energy_lists[i]
        if isinstance(energy_list, float) and np.isnan(energy_list):
            proton_nums_5_MeV.append(np.nan)
            proton_nums_10_MeV.append(np.nan)
            proton_nums_15_MeV.append(np.nan)
            proton_nums_20_MeV.append(np.nan)
            proton_nums_25_MeV.append(np.nan)
            proton_nums_30_MeV.append(np.nan)
            proton_nums_35_MeV.append(np.nan)
            proton_nums_40_MeV.append(np.nan)
            proton_nums_45_MeV.append(np.nan)
            proton_nums_50_MeV.append(np.nan)
            other_track_nums_5_MeV.append(np.nan)
            other_track_nums_10_MeV.append(np.nan)
            other_track_nums_15_MeV.append(np.nan)
            other_track_nums_20_MeV.append(np.nan)
            other_track_nums_25_MeV.append(np.nan)
            other_track_nums_30_MeV.append(np.nan)
            other_track_nums_35_MeV.append(np.nan)
            other_track_nums_40_MeV.append(np.nan)
            other_track_nums_45_MeV.append(np.nan)
            other_track_nums_50_MeV.append(np.nan)
            continue
        pdg_list = pdg_lists[i]
        for i in range(len(energy_list)):
            if abs(pdg_list[i]) == 2212:
                if energy_list[i] > 5:
                    proton_num_5_MeV += 1
                if energy_list[i] > 10:
                    proton_num_10_MeV += 1
                if energy_list[i] > 15:
                    proton_num_15_MeV += 1
                if energy_list[i] > 20:
                    proton_num_20_MeV += 1
                if energy_list[i] > 25:
                    proton_num_25_MeV += 1
                if energy_list[i] > 30:
                    proton_num_30_MeV += 1
                if energy_list[i] > 35:
                    proton_num_35_MeV += 1
                if energy_list[i] > 40:
                    proton_num_40_MeV += 1
                if energy_list[i] > 45:
                    proton_num_45_MeV += 1
                if energy_list[i] > 50:
                    proton_num_50_MeV += 1
            if abs(pdg_list[i]) == 13 or abs(pdg_list[i]) == 211: # see N_tracks at https://github.com/BNLIF/wcp-uboone-bdt/blob/main/inc/WCPLEEANA/cuts.h
                if energy_list[i] > 5:
                    other_track_num_5_MeV += 1
                if energy_list[i] > 10:
                    other_track_num_10_MeV += 1
                if energy_list[i] > 15:
                    other_track_num_15_MeV += 1
                if energy_list[i] > 20:
                    other_track_num_20_MeV += 1
                if energy_list[i] > 25:
                    other_track_num_25_MeV += 1
                if energy_list[i] > 30:
                    other_track_num_30_MeV += 1
                if energy_list[i] > 35:
                    other_track_num_35_MeV += 1
                if energy_list[i] > 40:
                    other_track_num_40_MeV += 1
                if energy_list[i] > 45:
                    other_track_num_45_MeV += 1
                if energy_list[i] > 50:
                    other_track_num_50_MeV += 1

        proton_nums_5_MeV.append(proton_num_5_MeV)
        proton_nums_10_MeV.append(proton_num_10_MeV)
        proton_nums_15_MeV.append(proton_num_15_MeV)
        proton_nums_20_MeV.append(proton_num_20_MeV)
        proton_nums_25_MeV.append(proton_num_25_MeV)
        proton_nums_30_MeV.append(proton_num_30_MeV)
        proton_nums_35_MeV.append(proton_num_35_MeV)
        proton_nums_40_MeV.append(proton_num_40_MeV)
        proton_nums_45_MeV.append(proton_num_45_MeV)
        proton_nums_50_MeV.append(proton_num_50_MeV)
        other_track_nums_5_MeV.append(other_track_num_5_MeV)
        other_track_nums_10_MeV.append(other_track_num_10_MeV)
        other_track_nums_15_MeV.append(other_track_num_15_MeV)
        other_track_nums_20_MeV.append(other_track_num_20_MeV)
        other_track_nums_25_MeV.append(other_track_num_25_MeV)
        other_track_nums_30_MeV.append(other_track_num_30_MeV)
        other_track_nums_35_MeV.append(other_track_num_35_MeV)
        other_track_nums_40_MeV.append(other_track_num_40_MeV)
        other_track_nums_45_MeV.append(other_track_num_45_MeV)
        other_track_nums_50_MeV.append(other_track_num_50_MeV)

    df["wc_reco_num_protons_5_MeV"] = proton_nums_5_MeV
    df["wc_reco_num_protons_10_MeV"] = proton_nums_10_MeV
    df["wc_reco_num_protons_15_MeV"] = proton_nums_15_MeV
    df["wc_reco_num_protons_20_MeV"] = proton_nums_20_MeV
    df["wc_reco_num_protons_25_MeV"] = proton_nums_25_MeV
    df["wc_reco_num_protons_30_MeV"] = proton_nums_30_MeV
    df["wc_reco_num_protons_35_MeV"] = proton_nums_35_MeV
    df["wc_reco_num_protons_40_MeV"] = proton_nums_40_MeV
    df["wc_reco_num_protons_45_MeV"] = proton_nums_45_MeV
    df["wc_reco_num_protons_50_MeV"] = proton_nums_50_MeV
    df["wc_reco_num_other_tracks_5_MeV"] = other_track_nums_5_MeV
    df["wc_reco_num_other_tracks_10_MeV"] = other_track_nums_10_MeV
    df["wc_reco_num_other_tracks_15_MeV"] = other_track_nums_15_MeV
    df["wc_reco_num_other_tracks_20_MeV"] = other_track_nums_20_MeV
    df["wc_reco_num_other_tracks_25_MeV"] = other_track_nums_25_MeV
    df["wc_reco_num_other_tracks_30_MeV"] = other_track_nums_30_MeV
    df["wc_reco_num_other_tracks_35_MeV"] = other_track_nums_35_MeV
    df["wc_reco_num_other_tracks_40_MeV"] = other_track_nums_40_MeV
    df["wc_reco_num_other_tracks_45_MeV"] = other_track_nums_45_MeV
    df["wc_reco_num_other_tracks_50_MeV"] = other_track_nums_50_MeV

    if "wc_truth_id" in df.columns: # don't run this for a df that only has EXT for example

        # Extra truth variables
        has_photonuclear_absorption_flags = []
        has_pi0_dalitz_decay_flags = []
        # pi0 Dalitz reweighting variables (m_ee, cos theta*), computed inline for
        # each Dalitz decay (-1 / -2 default for non-Dalitz events).  These are the
        # variables the Geant4->EvtGen weight is looked up from in
        # apply_pi0_dalitz_reweighting, so no second loop over the truth particle
        # vectors (and no re-reading of the checkout root files) is needed there.
        # We also store the (recovered) gamma / e+ / e- lab four-vectors [E,px,py,pz]
        # MeV (zeros for non-Dalitz / unrecoverable) so apply can rebuild the
        # monitoring plots (lab-frame kinematics, rest-frame closures) without them.
        pi0_dalitz_m_ees = []
        pi0_dalitz_cos_theta_stars = []
        pi0_dalitz_gamma_p4s = []
        pi0_dalitz_ep_p4s = []
        pi0_dalitz_em_p4s = []
        max_true_prim_proton_energies = []
        max_true_prim_proton_costhetas = []
        max_true_prim_proton_phis = []
        sum_true_prim_proton_energies = []
        max_true_prim_neutron_energies = []
        max_true_prim_neutron_costhetas = []
        max_true_prim_neutron_phis = []
        sum_true_prim_neutron_energies = []
        true_leading_shower_energies = []
        true_leading_shower_costhetas = []
        true_leading_shower_phis = []
        true_subleading_shower_energies = []
        true_subleading_shower_costhetas = []
        true_subleading_shower_phis = []
        true_leading_pi0_energies = []
        true_leading_pi0_costhetas = []
        true_leading_pi0_phis = []
        true_leading_pi0_opening_angles = []
        true_leading_prim_nonpi0_photon_energies = []
        true_leading_prim_nonpi0_photon_costhetas = []
        true_leading_prim_nonpi0_photon_phis = []
        true_leading_prim_nonpi0_photon_muon_opening_angles = []
        true_outgoing_lepton_energies = []
        true_nums_prim_protons = []
        true_nums_prim_protons_35 = []
        true_nums_prim_neutrons = []
        true_nums_prim_neutrons_35 = []
        truth_ids = df["wc_truth_id"].to_numpy()
        truth_pdgs = df["wc_truth_pdg"].to_numpy()
        truth_mothers = df["wc_truth_mother"].to_numpy()
        truth_startMomentums = df["wc_truth_startMomentum"].to_numpy()
        for i in tqdm(range(df.shape[0]), desc="Adding WC truth particle variables", mininterval=10):
            max_true_prim_proton_energy = -1.
            max_true_prim_proton_costheta = -2.
            max_true_prim_proton_phi = -999.
            sum_true_prim_proton_energy = 0.
            max_true_prim_neutron_energy = -1.
            max_true_prim_neutron_costheta = -2.
            max_true_prim_neutron_phi = -999.
            sum_true_prim_neutron_energy = 0.
            max_shower_energy = -1.
            max_shower_costheta = -2.
            max_shower_phi = -999.
            second_max_shower_energy = -1.
            second_max_shower_costheta = -2.
            second_max_shower_phi = -999.
            max_pi0_energy = -1.
            max_pi0_costheta = -2.
            max_pi0_phi = -999.
            max_pi0_opening_angle = -1.
            max_prim_photon_energy = -1.
            max_prim_photon_costheta = -2.
            max_prim_photon_phi = -999.
            max_prim_photon_momentum = None
            max_prim_muon_energy = -1.
            max_prim_muon_momentum = None
            true_num_prim_protons = 0
            true_num_prim_protons_35 = 0
            true_num_prim_neutrons = 0
            true_num_prim_neutrons_35 = 0
            true_outgoing_lepton_energy = -1.
            truth_id_list = truth_ids[i]
            truth_pdg_list = truth_pdgs[i]
            truth_mother_list = truth_mothers[i]
            truth_startMomentum_list = truth_startMomentums[i]
            if isinstance(truth_id_list, float) and np.isnan(truth_id_list):
                num_particles = 0
            else:
                num_particles = len(truth_id_list)
            has_photonuclear_absorption = False
            has_pi0_dalitz_decay = False
            pi0_dalitz_m_ee = -1.
            pi0_dalitz_cos_theta_star = -2.
            pi0_dalitz_gamma_p4 = np.zeros(4)
            pi0_dalitz_ep_p4 = np.zeros(4)
            pi0_dalitz_em_p4 = np.zeros(4)
            for j in range(num_particles):
                if truth_pdg_list[j] == 22: # photon
                    truth_photon_parent_id = truth_mother_list[j]
                    parent_pdg = -1 # default value if the photon has no parent
                    for k in range(len(truth_pdg_list)):
                        if truth_id_list[k] == truth_photon_parent_id:
                            parent_pdg = truth_pdg_list[k]
                    if parent_pdg == 111: # pi0 photon
                        # now, focusing on the pi0 daughter decay products
                        photon_daughter_pdgs = []
                        for k in range(num_particles):
                            if truth_mother_list[k] == truth_id_list[j]:
                                photon_daughter_pdgs.append(truth_pdg_list[k])
                        for pdg in photon_daughter_pdgs:
                            if pdg >= 1_000_000_000: # ten digit nuclear PDG code
                                has_photonuclear_absorption = True

                if truth_pdg_list[j] == 22 or abs(truth_pdg_list[j]) == 11: # photon, electron, or positron
                    if truth_startMomentum_list[j][3] * 1000. > max_shower_energy:
                        second_max_shower_energy = max_shower_energy
                        second_max_shower_costheta = max_shower_costheta
                        second_max_shower_phi = max_shower_phi
                        max_shower_energy = truth_startMomentum_list[j][3] * 1000.
                        max_shower_costheta = truth_startMomentum_list[j][2] / truth_startMomentum_list[j][3] # should be basically z / (x**2 + y**2 + z**2)**0.5
                        max_shower_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi
                    elif truth_startMomentum_list[j][3] * 1000. > second_max_shower_energy:
                        second_max_shower_energy = truth_startMomentum_list[j][3] * 1000.
                        second_max_shower_costheta = truth_startMomentum_list[j][2] / truth_startMomentum_list[j][3] # should be basically z / (x**2 + y**2 + z**2)**0.5
                        second_max_shower_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi

                if truth_pdg_list[j] == 111: # pi0
                    curr_pi0_energy = truth_startMomentum_list[j][3] * 1000. - 134.9768
                    if curr_pi0_energy > max_pi0_energy:
                        max_pi0_energy = curr_pi0_energy
                        max_tot_momentum = np.sqrt(truth_startMomentum_list[j][0]**2 + truth_startMomentum_list[j][1]**2 + truth_startMomentum_list[j][2]**2)
                        max_z_momentum = truth_startMomentum_list[j][2]
                        max_pi0_costheta = max_z_momentum / max_tot_momentum
                        max_pi0_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi
                        max_pi0_opening_angle = -1. # reset, so a new leading pi0 without exactly two saved daughters doesn't keep the previous pi0's angle

                        pi0_daughter_indices = []
                        for k in range(num_particles):
                            if truth_mother_list[k] == truth_id_list[j]:
                                pi0_daughter_indices.append(k)
                        if len(pi0_daughter_indices) == 2: # Not a Dalitz decay, or otherwise weird Geant4 info
                            pi0_daughter_1_momentum = truth_startMomentum_list[pi0_daughter_indices[0]][:3]
                            pi0_daughter_2_momentum = truth_startMomentum_list[pi0_daughter_indices[1]][:3]
                            pi0_daughter_1_dir = pi0_daughter_1_momentum / np.linalg.norm(pi0_daughter_1_momentum)
                            pi0_daughter_2_dir = pi0_daughter_2_momentum / np.linalg.norm(pi0_daughter_2_momentum)
                            dot_product = np.dot(pi0_daughter_1_dir, pi0_daughter_2_dir)
                            dot_product = np.clip(dot_product, -1.0, 1.0) # accounting for floating point errors near 1 or -1
                            max_pi0_opening_angle = np.arccos(dot_product) * 180 / np.pi

                    # Dalitz decay: pi0 -> e+ e- gamma. Collect the pi0's direct
                    # daughters in a single pass, capturing the gamma / e+ / e-
                    # four-vectors as we see them.
                    def dalitz_p4_mev(idx):  # [px,py,pz,E] GeV -> [E,px,py,pz] MeV
                        sm = truth_startMomentum_list[idx]
                        return np.array([sm[3], sm[0], sm[1], sm[2]], dtype=float) * 1000.0

                    g_p4 = ep_p4 = em_p4 = None
                    for k in range(num_particles):
                        if truth_mother_list[k] != truth_id_list[j]:
                            continue
                        if truth_pdg_list[k] == 22 and g_p4 is None:
                            g_p4 = dalitz_p4_mev(k)
                        elif truth_pdg_list[k] == -11 and ep_p4 is None:
                            ep_p4 = dalitz_p4_mev(k)
                        elif truth_pdg_list[k] == 11 and em_p4 is None:
                            em_p4 = dalitz_p4_mev(k)

                    # Any pi0 with at least one e+/e- direct daughter is treated as Dalitz
                    # (other leptonic channels are negligible), which also flags the
                    # partially-saved decays where a soft lepton fell below the WC ~10 MeV
                    # truth-storage threshold.
                    if ep_p4 is not None or em_p4 is not None:
                        has_pi0_dalitz_decay = True
                        pi0_p4 = dalitz_p4_mev(j)
                        # if exactly one of {gamma, e+, e-} is missing, recover it from
                        # 4-momentum conservation; two missing -> can't recover.
                        present = [x for x in (g_p4, ep_p4, em_p4) if x is not None]
                        if len(present) == 2:
                            # recover the missing daughter from 4-momentum conservation
                            missing = pi0_p4 - present[0] - present[1]
                            if g_p4 is None:
                                g_p4 = missing
                            elif ep_p4 is None:
                                ep_p4 = missing
                            else:
                                em_p4 = missing
                        if g_p4 is not None and ep_p4 is not None and em_p4 is not None:
                            # m_ee and the lepton helicity angle cos(theta*), the two
                            # boost-invariant Dalitz reweighting variables.
                            _obs = get_dalitz_rest_frame_observables(g_p4[None, :], ep_p4[None, :], em_p4[None, :])
                            pi0_dalitz_m_ee = _obs["m_ee"][0]
                            pi0_dalitz_cos_theta_star = _obs["cos_theta_l"][0]
                            pi0_dalitz_gamma_p4 = g_p4
                            pi0_dalitz_ep_p4 = ep_p4
                            pi0_dalitz_em_p4 = em_p4

                if truth_mother_list[j] == 0 and truth_pdg_list[j] == 2212: # primary proton
                    true_num_prim_protons += 1
                    if truth_startMomentum_list[j][3] * 1000. - 938.272088 > 35.:
                        true_num_prim_protons_35 += 1
                    if truth_startMomentum_list[j][3] * 1000. - 938.272088 > max_true_prim_proton_energy:
                        max_true_prim_proton_energy = truth_startMomentum_list[j][3] * 1000. - 938.272088
                        tot_momentum = np.sqrt(truth_startMomentum_list[j][0]**2 + truth_startMomentum_list[j][1]**2 + truth_startMomentum_list[j][2]**2)
                        max_true_prim_proton_costheta = truth_startMomentum_list[j][2] / tot_momentum if tot_momentum > 0 else -2. # p_z / |p| ([3] is the total energy, dividing by it would squash costheta)
                        max_true_prim_proton_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi
                    sum_true_prim_proton_energy += truth_startMomentum_list[j][3] * 1000. - 938.272088

                if truth_mother_list[j] == 0 and truth_pdg_list[j] == 2112: # primary neutron
                    true_num_prim_neutrons += 1
                    if truth_startMomentum_list[j][3] * 1000. - 939.565422 > 35.:
                        true_num_prim_neutrons_35 += 1
                    if truth_startMomentum_list[j][3] * 1000. - 939.565422 > max_true_prim_neutron_energy:
                        max_true_prim_neutron_energy = truth_startMomentum_list[j][3] * 1000. - 939.565422
                        tot_momentum = np.sqrt(truth_startMomentum_list[j][0]**2 + truth_startMomentum_list[j][1]**2 + truth_startMomentum_list[j][2]**2)
                        max_true_prim_neutron_costheta = truth_startMomentum_list[j][2] / tot_momentum if tot_momentum > 0 else -2. # p_z / |p| ([3] is the total energy, dividing by it would squash costheta)
                        max_true_prim_neutron_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi
                    sum_true_prim_neutron_energy += truth_startMomentum_list[j][3] * 1000. - 939.565422

                if truth_mother_list[j] == 0 and truth_pdg_list[j] == 22: # primary photon (not from a pi0 decay, since those have the pi0 as mother), e.g. numuCC radiative corrections
                    if truth_startMomentum_list[j][3] * 1000. > max_prim_photon_energy:
                        max_prim_photon_energy = truth_startMomentum_list[j][3] * 1000.
                        max_prim_photon_momentum = np.array(truth_startMomentum_list[j][:3], dtype=float)
                        tot_momentum = np.linalg.norm(max_prim_photon_momentum)
                        max_prim_photon_costheta = truth_startMomentum_list[j][2] / tot_momentum if tot_momentum > 0 else -2.
                        max_prim_photon_phi = np.arctan2(truth_startMomentum_list[j][1], truth_startMomentum_list[j][0]) * 180. / np.pi

                if truth_mother_list[j] == 0 and abs(truth_pdg_list[j]) == 13: # primary muon
                    if truth_startMomentum_list[j][3] * 1000. > max_prim_muon_energy:
                        max_prim_muon_energy = truth_startMomentum_list[j][3] * 1000.
                        max_prim_muon_momentum = np.array(truth_startMomentum_list[j][:3], dtype=float)

                if truth_mother_list[j] == 0 and 11 <= abs(truth_pdg_list[j]) <= 16: # lepton
                    true_outgoing_lepton_energy = truth_startMomentum_list[j][3] * 1000.

            max_prim_photon_muon_opening_angle = -1. # default if there is no primary photon or no primary muon
            if max_prim_photon_momentum is not None and max_prim_muon_momentum is not None:
                photon_p = np.linalg.norm(max_prim_photon_momentum)
                muon_p = np.linalg.norm(max_prim_muon_momentum)
                if photon_p > 0 and muon_p > 0:
                    dot_product = np.clip(np.dot(max_prim_photon_momentum, max_prim_muon_momentum) / (photon_p * muon_p), -1.0, 1.0)
                    max_prim_photon_muon_opening_angle = np.arccos(dot_product) * 180 / np.pi

            max_true_prim_proton_energies.append(max_true_prim_proton_energy)
            max_true_prim_proton_costhetas.append(max_true_prim_proton_costheta)
            max_true_prim_proton_phis.append(max_true_prim_proton_phi)
            sum_true_prim_proton_energies.append(sum_true_prim_proton_energy)
            max_true_prim_neutron_energies.append(max_true_prim_neutron_energy)
            max_true_prim_neutron_costhetas.append(max_true_prim_neutron_costheta)
            max_true_prim_neutron_phis.append(max_true_prim_neutron_phi)
            sum_true_prim_neutron_energies.append(sum_true_prim_neutron_energy)
            true_outgoing_lepton_energies.append(true_outgoing_lepton_energy)
            true_nums_prim_protons.append(true_num_prim_protons)
            true_nums_prim_protons_35.append(true_num_prim_protons_35)
            true_nums_prim_neutrons.append(true_num_prim_neutrons)
            true_nums_prim_neutrons_35.append(true_num_prim_neutrons_35)
            true_leading_shower_energies.append(max_shower_energy)
            true_leading_shower_costhetas.append(max_shower_costheta)
            true_leading_shower_phis.append(max_shower_phi)
            true_subleading_shower_energies.append(second_max_shower_energy)
            true_subleading_shower_costhetas.append(second_max_shower_costheta)
            true_subleading_shower_phis.append(second_max_shower_phi)
            true_leading_pi0_energies.append(max_pi0_energy)
            true_leading_pi0_costhetas.append(max_pi0_costheta)
            true_leading_pi0_phis.append(max_pi0_phi)
            true_leading_pi0_opening_angles.append(max_pi0_opening_angle)
            true_leading_prim_nonpi0_photon_energies.append(max_prim_photon_energy)
            true_leading_prim_nonpi0_photon_costhetas.append(max_prim_photon_costheta)
            true_leading_prim_nonpi0_photon_phis.append(max_prim_photon_phi)
            true_leading_prim_nonpi0_photon_muon_opening_angles.append(max_prim_photon_muon_opening_angle)
            has_photonuclear_absorption_flags.append(has_photonuclear_absorption)
            has_pi0_dalitz_decay_flags.append(has_pi0_dalitz_decay)
            pi0_dalitz_m_ees.append(pi0_dalitz_m_ee)
            pi0_dalitz_cos_theta_stars.append(pi0_dalitz_cos_theta_star)
            pi0_dalitz_gamma_p4s.append(pi0_dalitz_gamma_p4)
            pi0_dalitz_ep_p4s.append(pi0_dalitz_ep_p4)
            pi0_dalitz_em_p4s.append(pi0_dalitz_em_p4)

        df["wc_true_max_prim_proton_energy"] = max_true_prim_proton_energies
        df["wc_true_max_prim_proton_costheta"] = max_true_prim_proton_costhetas
        df["wc_true_max_prim_proton_phi"] = max_true_prim_proton_phis
        df["wc_true_sum_prim_proton_energy"] = sum_true_prim_proton_energies
        df["wc_true_num_prim_protons"] = true_nums_prim_protons
        df["wc_true_num_prim_protons_35"] = true_nums_prim_protons_35
        df["wc_true_max_prim_neutron_energy"] = max_true_prim_neutron_energies
        df["wc_true_max_prim_neutron_costheta"] = max_true_prim_neutron_costhetas
        df["wc_true_max_prim_neutron_phi"] = max_true_prim_neutron_phis
        df["wc_true_sum_prim_neutron_energy"] = sum_true_prim_neutron_energies
        df["wc_true_num_prim_neutrons"] = true_nums_prim_neutrons
        df["wc_true_num_prim_neutrons_35"] = true_nums_prim_neutrons_35
        df["wc_true_outgoing_lepton_energy"] = true_outgoing_lepton_energies
        df["wc_true_leading_shower_energy"] = true_leading_shower_energies
        df["wc_true_leading_shower_costheta"] = true_leading_shower_costhetas
        df["wc_true_leading_shower_phi"] = true_leading_shower_phis
        df["wc_true_subleading_shower_energy"] = true_subleading_shower_energies
        df["wc_true_subleading_shower_costheta"] = true_subleading_shower_costhetas
        df["wc_true_subleading_shower_phi"] = true_subleading_shower_phis
        df["wc_true_leading_pi0_energy"] = true_leading_pi0_energies
        df["wc_true_leading_pi0_costheta"] = true_leading_pi0_costhetas
        df["wc_true_leading_pi0_phi"] = true_leading_pi0_phis
        df["wc_true_leading_pi0_opening_angle"] = true_leading_pi0_opening_angles
        df["wc_true_leading_prim_nonpi0_photon_energy"] = true_leading_prim_nonpi0_photon_energies
        df["wc_true_leading_prim_nonpi0_photon_costheta"] = true_leading_prim_nonpi0_photon_costhetas
        df["wc_true_leading_prim_nonpi0_photon_phi"] = true_leading_prim_nonpi0_photon_phis
        df["wc_true_leading_prim_nonpi0_photon_muon_opening_angle"] = true_leading_prim_nonpi0_photon_muon_opening_angles
        df["wc_true_has_photonuclear_absorption"] = pd.Series(has_photonuclear_absorption_flags, dtype=bool)
        df["wc_true_has_pi0_dalitz_decay"] = pd.Series(has_pi0_dalitz_decay_flags, dtype=bool)
        # m_ee / cos theta* (the Geant4->EvtGen reweighting variables) computed inline
        # above; -1 / -2 wherever wc_true_has_pi0_dalitz_decay is False.
        df["wc_true_pi0_dalitz_m_ee"] = pi0_dalitz_m_ees
        df["wc_true_pi0_dalitz_cos_theta_star"] = pi0_dalitz_cos_theta_stars
        # (recovered) gamma / e+ / e- lab four-vectors [E,px,py,pz] MeV, used only to
        # rebuild the monitoring plots in apply_pi0_dalitz_reweighting -- dropped there
        # right after, so they do not bloat the saved df.
        for _name, _p4s in [("gamma", pi0_dalitz_gamma_p4s),
                            ("ep", pi0_dalitz_ep_p4s), ("em", pi0_dalitz_em_p4s)]:
            _arr = np.asarray(_p4s, dtype=float)
            df[f"wc_true_pi0_dalitz_{_name}_E"] = _arr[:, 0]
            df[f"wc_true_pi0_dalitz_{_name}_px"] = _arr[:, 1]
            df[f"wc_true_pi0_dalitz_{_name}_py"] = _arr[:, 2]
            df[f"wc_true_pi0_dalitz_{_name}_pz"] = _arr[:, 3]

    # Ensure this column exists and is boolean for all filetypes (e.g., EXT)
    if "wc_true_has_photonuclear_absorption" not in df.columns:
        df["wc_true_has_photonuclear_absorption"] = False
        df["wc_true_has_pi0_dalitz_decay"] = False
        df["wc_true_pi0_dalitz_m_ee"] = -1.0
        df["wc_true_pi0_dalitz_cos_theta_star"] = -2.0
        for _name in ("gamma", "ep", "em"):
            for _c in ("E", "px", "py", "pz"):
                df[f"wc_true_pi0_dalitz_{_name}_{_c}"] = 0.0
    else:
        df["wc_true_has_photonuclear_absorption"] = df["wc_true_has_photonuclear_absorption"].fillna(False).astype(bool)
        df["wc_true_has_pi0_dalitz_decay"] = df["wc_true_has_pi0_dalitz_decay"].fillna(False).astype(bool)
        if "wc_true_pi0_dalitz_m_ee" not in df.columns:
            df["wc_true_pi0_dalitz_m_ee"] = -1.0
            df["wc_true_pi0_dalitz_cos_theta_star"] = -2.0
            for _name in ("gamma", "ep", "em"):
                for _c in ("E", "px", "py", "pz"):
                    df[f"wc_true_pi0_dalitz_{_name}_{_c}"] = 0.0

    # extra primary shower position and angle variables
    shower_thetas = []
    shower_phis = []
    distances_to_boundary = []
    nu_distances_to_boundary = []
    backwards_projected_dists = []
    reco_shower_momentum = df["wc_reco_showerMomentum"].to_numpy()
    reco_shw_vtx_x = df["wc_reco_showervtxX"].to_numpy()
    reco_shw_vtx_y = df["wc_reco_showervtxY"].to_numpy()
    reco_shw_vtx_z = df["wc_reco_showervtxZ"].to_numpy()
    reco_nu_vtx_x = df["wc_reco_nuvtxX"].to_numpy()
    reco_nu_vtx_y = df["wc_reco_nuvtxY"].to_numpy()
    reco_nu_vtx_z = df["wc_reco_nuvtxZ"].to_numpy()
    for i in tqdm(range(df.shape[0]), desc="Adding WC shower position and angle variables", mininterval=10):

        if reco_nu_vtx_x[i] == -1 and reco_nu_vtx_y[i] == -1 and reco_nu_vtx_z[i] == -1: # WC's no-vertex default, which would sit 0 cm from the x=-1 wall
            nu_distances_to_boundary.append(np.nan)
        else:
            nu_distances_to_boundary.append(np.min([
                abs(reco_nu_vtx_x[i] - (-1.)),
                abs(reco_nu_vtx_x[i] - (254.3)),
                abs(reco_nu_vtx_y[i] - (-115.)),
                abs(reco_nu_vtx_y[i] - (117.)),
                abs(reco_nu_vtx_z[i] - (0.6)),
                abs(reco_nu_vtx_z[i] - (1036.4))
            ]))

        if isinstance(reco_shower_momentum[i], float) and np.isnan(reco_shower_momentum[i]):
            shower_thetas.append(np.nan)
            shower_phis.append(np.nan)
            distances_to_boundary.append(np.nan)
            backwards_projected_dists.append(np.nan)
            continue

        reco_shower_momentum_0 = reco_shower_momentum[i][0]
        reco_shower_momentum_1 = reco_shower_momentum[i][1]
        reco_shower_momentum_2 = reco_shower_momentum[i][2]
        reco_shower_momentum_3 = reco_shower_momentum[i][3]
        if reco_shower_momentum_3 > 0 and np.all(np.isfinite(reco_shower_momentum[i][:3])): # WC's no-shower default is [-1, -1, -1, -1]
            reco_shower_momentum_perp = np.sqrt(reco_shower_momentum_0 * reco_shower_momentum_0 + reco_shower_momentum_1 * reco_shower_momentum_1)
            shower_thetas.append(np.arctan2(reco_shower_momentum_perp, reco_shower_momentum_2) * 180. / np.pi)
            shower_phis.append(np.arctan2(reco_shower_momentum_1, reco_shower_momentum_0) * 180. / np.pi)

            shower_momentum_total_3d = np.sqrt(reco_shower_momentum_0 * reco_shower_momentum_0 + 
                                                reco_shower_momentum_1 * reco_shower_momentum_1 + 
                                                reco_shower_momentum_2 * reco_shower_momentum_2)
            shower_unit_vector_3d = [reco_shower_momentum_0 / shower_momentum_total_3d, 
                                        reco_shower_momentum_1 / shower_momentum_total_3d, 
                                        reco_shower_momentum_2 / shower_momentum_total_3d]
            center_x = 130.
            center_y = 0.
            center_z = 525.    
            towards_center_length = np.sqrt((reco_shw_vtx_x[i] - center_x) * (reco_shw_vtx_x[i] - center_x) + 
                                            (reco_shw_vtx_y[i] - center_y) * (reco_shw_vtx_y[i] - center_y) + 
                                            (reco_shw_vtx_z[i] - center_z) * (reco_shw_vtx_z[i] - center_z))
            towards_center_unit_vector_3d = [(center_x - reco_shw_vtx_x[i]) / towards_center_length, 
                                                (center_y - reco_shw_vtx_y[i]) / towards_center_length, 
                                                (center_z - reco_shw_vtx_z[i]) / towards_center_length]

            shower_momentum_total_2d = np.sqrt(reco_shower_momentum_0 * reco_shower_momentum_0 + 
                                                reco_shower_momentum_1 * reco_shower_momentum_1)
            shower_unit_vector_2d = [reco_shower_momentum_0 / shower_momentum_total_3d, 
                                        reco_shower_momentum_1 / shower_momentum_total_3d]
            towards_center_length = np.sqrt((reco_shw_vtx_x[i] - center_x) * (reco_shw_vtx_x[i] - center_x) + 
                                            (reco_shw_vtx_y[i] - center_y) * (reco_shw_vtx_y[i] - center_y))
            towards_center_unit_vector_2d = [(center_x - reco_shw_vtx_x[i]) / towards_center_length, 
                                                (center_y - reco_shw_vtx_y[i]) / towards_center_length]
            
            min_backwards_projected_dist = 1e9
                    
            # projecting to x walls
            if shower_unit_vector_3d[0] > 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_x[i] - (-1)) / shower_unit_vector_3d[0])
            elif shower_unit_vector_3d[0] < 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_x[i] - (254.3)) / shower_unit_vector_3d[0])
                
            # projecting to y walls
            if shower_unit_vector_3d[1] > 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_y[i] - (-115.)) / shower_unit_vector_3d[1])
            elif shower_unit_vector_3d[1] < 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_y[i] - (117.)) / shower_unit_vector_3d[1])
                
            # projecting to z walls
            if shower_unit_vector_3d[2] > 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_z[i] - (0.6)) / shower_unit_vector_3d[2])
            elif shower_unit_vector_3d[2] < 0:
                min_backwards_projected_dist = min(min_backwards_projected_dist, (reco_shw_vtx_z[i] - (1036.4)) / shower_unit_vector_3d[2])

            backwards_projected_dists.append(min_backwards_projected_dist)

            distances_to_boundary.append(np.min([
                abs(reco_shw_vtx_x[i] - (-1.)),
                abs(reco_shw_vtx_x[i] - (254.3)),
                abs(reco_shw_vtx_y[i] - (-115.)),
                abs(reco_shw_vtx_y[i] - (117.)),
                abs(reco_shw_vtx_z[i] - (0.6)),
                abs(reco_shw_vtx_z[i] - (1036.4))
            ]))

        else: # no reco shower: its vertex is the (-1, -1, -1) default, which would give a distance of 0
            shower_thetas.append(np.nan)
            shower_phis.append(np.nan)
            backwards_projected_dists.append(np.nan)
            distances_to_boundary.append(np.nan)
    df["wc_reco_shower_theta"] = shower_thetas
    df["wc_reco_shower_phi"] = shower_phis
    df["wc_reco_distance_to_boundary"] = distances_to_boundary
    df["wc_reco_nu_distance_to_boundary"] = nu_distances_to_boundary
    df["wc_reco_backwards_projected_dist"] = backwards_projected_dists

    max_prim_proton_energies = []
    max_prim_proton_costhetas = []
    max_prim_proton_phis = []
    sum_prim_proton_energies = []
    max_prim_other_track_energies = []
    max_prim_other_track_costhetas = []
    max_prim_other_track_phis = []
    reco_pdg = df["wc_reco_pdg"].to_numpy()
    reco_mother = df["wc_reco_mother"].to_numpy()
    reco_startMomentum = df["wc_reco_startMomentum"].to_numpy()
    reco_startXYZT = df["wc_reco_startXYZT"].to_numpy()
    showervtx_x = df["wc_reco_showervtxX"].to_numpy()
    showervtx_y = df["wc_reco_showervtxY"].to_numpy()
    showervtx_z = df["wc_reco_showervtxZ"].to_numpy()
    nuvtx_x = df["wc_reco_nuvtxX"].to_numpy()
    nuvtx_y = df["wc_reco_nuvtxY"].to_numpy()
    nuvtx_z = df["wc_reco_nuvtxZ"].to_numpy()

    # -----------------------------------------
    # WC two-shower vertex: midpoint of closest approach between the two primary shower axes
    #
    # For each event with >= 2 showers (wc_reco_pdg == 11), identifies the two highest-energy
    # showers and computes the closest point of approach between their momentum-direction lines,
    # each anchored at the shower start position.  The vertex is the midpoint of the shortest
    # connecting segment (i.e. the average of the two closest points on the respective lines).
    # If lines are nearly parallel (denominator < 1e-10) or < 2 showers exist, fills NaN.
    # -----------------------------------------
    wc_2shw_vtx_xs = []
    wc_2shw_vtx_ys = []
    wc_2shw_vtx_zs = []
    wc_2shw_vtx_doca = []  # distance of closest approach between the two shower lines

    for i in tqdm(range(df.shape[0]), desc="Computing WC two-shower vertex", mininterval=10):
        pdg_arr = reco_pdg[i]
        if isinstance(pdg_arr, float) or not hasattr(pdg_arr, '__getitem__'):
            wc_2shw_vtx_xs.append(np.nan); wc_2shw_vtx_ys.append(np.nan); wc_2shw_vtx_zs.append(np.nan); wc_2shw_vtx_doca.append(np.nan)
            continue

        shower_indices = [j for j in range(len(pdg_arr)) if pdg_arr[j] == 11]
        if len(shower_indices) < 2:
            wc_2shw_vtx_xs.append(np.nan); wc_2shw_vtx_ys.append(np.nan); wc_2shw_vtx_zs.append(np.nan); wc_2shw_vtx_doca.append(np.nan)
            continue

        shower_indices.sort(key=lambda j: reco_startMomentum[i][j][3], reverse=True)
        j0, j1 = shower_indices[0], shower_indices[1]

        p1 = np.array([reco_startXYZT[i][j0][0], reco_startXYZT[i][j0][1], reco_startXYZT[i][j0][2]])
        p2 = np.array([reco_startXYZT[i][j1][0], reco_startXYZT[i][j1][1], reco_startXYZT[i][j1][2]])
        m1 = np.array([reco_startMomentum[i][j0][0], reco_startMomentum[i][j0][1], reco_startMomentum[i][j0][2]])
        m2 = np.array([reco_startMomentum[i][j1][0], reco_startMomentum[i][j1][1], reco_startMomentum[i][j1][2]])

        mag1 = np.linalg.norm(m1); mag2 = np.linalg.norm(m2)
        if mag1 < 1e-10 or mag2 < 1e-10:
            wc_2shw_vtx_xs.append(np.nan); wc_2shw_vtx_ys.append(np.nan); wc_2shw_vtx_zs.append(np.nan); wc_2shw_vtx_doca.append(np.nan)
            continue
        d1 = m1 / mag1; d2 = m2 / mag2

        # Closest approach between line (p1, d1) and line (p2, d2)
        w0 = p1 - p2
        b = np.dot(d1, d2)
        d = np.dot(d1, w0)
        e = np.dot(d2, w0)
        denom = 1.0 - b * b   # = sin²θ, zero when lines are parallel

        if abs(denom) < 1e-10: # parallel lines, no intersection
            wc_2shw_vtx_xs.append(np.nan); wc_2shw_vtx_ys.append(np.nan); wc_2shw_vtx_zs.append(np.nan); wc_2shw_vtx_doca.append(np.nan)
            continue

        t = (b * e - d) / denom
        s = (e - b * d) / denom

        closest1 = p1 + t * d1
        closest2 = p2 + s * d2
        midpoint = 0.5 * (closest1 + closest2)

        wc_2shw_vtx_xs.append(float(midpoint[0]))
        wc_2shw_vtx_ys.append(float(midpoint[1]))
        wc_2shw_vtx_zs.append(float(midpoint[2]))
        wc_2shw_vtx_doca.append(float(np.linalg.norm(closest2 - closest1)))

    df["wc_2shw_vtx_x"]    = wc_2shw_vtx_xs
    df["wc_2shw_vtx_y"]    = wc_2shw_vtx_ys
    df["wc_2shw_vtx_z"]    = wc_2shw_vtx_zs
    df["wc_2shw_vtx_doca"] = wc_2shw_vtx_doca

    # -----------------------------------------
    # WC two-shower PCA vertex: intersection of PCA primary axes from spacepoints
    #
    # For each of the two highest-energy showers (ordered by total energy, shower 0
    # being the highest), PCA is run on the associated spacepoints (matched via
    # wc_Trecchargeblob_spacepoints_real_cluster_id == wc_reco_id).
    #
    # Saved per shower (k = 0 or 1):
    #   wc_2shw_pca_shwk_cx/cy/cz  — spacepoint centroid (cm)
    #   wc_2shw_pca_shwk_dx/dy/dz  — primary PCA axis unit vector (sign arbitrary)
    #   wc_2shw_pca_shwk_t_min     — min projection of spacepoints onto the axis (cm)
    #   wc_2shw_pca_shwk_t_max     — max projection of spacepoints onto the axis (cm)
    #     (endpoints along axis: centroid ± t * direction)
    #
    # wc_2shw_pca_vtx_x/y/z — midpoint of closest approach between the two axes.
    #
    # Fills NaN when < 2 showers exist or a shower has < 3 spacepoints.  Raises if the
    # spacepoint columns are missing (they used to be silently skipped, which left
    # every wc_2shw_pca_* value NaN because the cluster-id branch was never loaded).
    # -----------------------------------------
    _missing_sp = [c for c in ("wc_Trecchargeblob_spacepoints_real_cluster_id", "wc_Trecchargeblob_spacepoints_x",
                               "wc_Trecchargeblob_spacepoints_y", "wc_Trecchargeblob_spacepoints_z")
                   if c not in df.columns]
    if _missing_sp:
        raise ValueError(f"WC two-shower PCA needs the spacepoint columns {_missing_sp} "
                         "(see wc_T_spacepoints_vars)")

    _pca_cols = {}
    for k in (0, 1):
        for coord in ("cx", "cy", "cz", "dx", "dy", "dz", "t_min", "t_max"):
            _pca_cols[f"wc_2shw_pca_shw{k}_{coord}"] = []
    wc_2shw_pca_vtx_xs = []
    wc_2shw_pca_vtx_ys = []
    wc_2shw_pca_vtx_zs = []

    _sp_cid  = df["wc_Trecchargeblob_spacepoints_real_cluster_id"].to_numpy()
    _sp_x    = df["wc_Trecchargeblob_spacepoints_x"].to_numpy()
    _sp_y    = df["wc_Trecchargeblob_spacepoints_y"].to_numpy()
    _sp_z    = df["wc_Trecchargeblob_spacepoints_z"].to_numpy()
    _reco_id = df["wc_reco_id"].to_numpy()

    def _pca_primary_axis(pts):
        centroid = pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
        return centroid, Vt[0]

    def _append_pca_nan():
        wc_2shw_pca_vtx_xs.append(np.nan)
        wc_2shw_pca_vtx_ys.append(np.nan)
        wc_2shw_pca_vtx_zs.append(np.nan)
        for lst in _pca_cols.values():
            lst.append(np.nan)

    for i in tqdm(range(df.shape[0]), desc="Computing WC two-shower PCA vertex", mininterval=10):
        pdg_arr = reco_pdg[i]
        if isinstance(pdg_arr, float) or not hasattr(pdg_arr, '__getitem__'):
            _append_pca_nan(); continue
        sh_idx = [j for j in range(len(pdg_arr)) if pdg_arr[j] == 11]
        if len(sh_idx) < 2:
            _append_pca_nan(); continue
        sh_idx.sort(key=lambda j: reco_startMomentum[i][j][3], reverse=True)
        j0, j1 = sh_idx[0], sh_idx[1]
        rid0 = float(_reco_id[i][j0])
        rid1 = float(_reco_id[i][j1])
        cids = np.asarray(_sp_cid[i], dtype=float)
        spx  = np.asarray(_sp_x[i], dtype=float)
        spy  = np.asarray(_sp_y[i], dtype=float)
        spz  = np.asarray(_sp_z[i], dtype=float)
        # A few spacepoints are NaN (e.g. one in run 4d nue LYAtt DetVar hist_5); they would make the SVD fail
        finite = np.isfinite(spx) & np.isfinite(spy) & np.isfinite(spz)
        m0 = (cids == rid0) & finite; m1 = (cids == rid1) & finite
        if m0.sum() < 3 or m1.sum() < 3:
            _append_pca_nan(); continue
        pts0 = np.column_stack([spx[m0], spy[m0], spz[m0]])
        pts1 = np.column_stack([spx[m1], spy[m1], spz[m1]])
        c0, d0 = _pca_primary_axis(pts0)
        c1, d1 = _pca_primary_axis(pts1)

        # Compute the PCA vertex (closest-approach midpoint) first so we can
        # use it to orient the directions away from the vertex.
        w0_vec = c0 - c1
        b_dot  = np.dot(d0, d1)
        dd     = np.dot(d0, w0_vec)
        e      = np.dot(d1, w0_vec)
        denom  = 1.0 - b_dot * b_dot
        if abs(denom) < 1e-10:
            # Parallel axes: use midpoint of centroids as orientation reference
            vtx_ref = 0.5 * (c0 + c1)
            mid = None
        else:
            t   = (b_dot * e - dd) / denom
            s   = (e - b_dot * dd) / denom
            mid = 0.5 * ((c0 + t * d0) + (c1 + s * d1))
            vtx_ref = mid

        # Orient each direction to point away from the vertex reference
        if np.dot(c0 - vtx_ref, d0) < 0:
            d0 = -d0
        if np.dot(c1 - vtx_ref, d1) < 0:
            d1 = -d1

        # Per-shower centroid, direction, and extent along the PCA axis
        for k, (c, d, pts) in enumerate([(c0, d0, pts0), (c1, d1, pts1)]):
            projs = (pts - c) @ d  # signed distances from centroid along axis
            _pca_cols[f"wc_2shw_pca_shw{k}_cx"].append(float(c[0]))
            _pca_cols[f"wc_2shw_pca_shw{k}_cy"].append(float(c[1]))
            _pca_cols[f"wc_2shw_pca_shw{k}_cz"].append(float(c[2]))
            _pca_cols[f"wc_2shw_pca_shw{k}_dx"].append(float(d[0]))
            _pca_cols[f"wc_2shw_pca_shw{k}_dy"].append(float(d[1]))
            _pca_cols[f"wc_2shw_pca_shw{k}_dz"].append(float(d[2]))
            _pca_cols[f"wc_2shw_pca_shw{k}_t_min"].append(float(projs.min()))
            _pca_cols[f"wc_2shw_pca_shw{k}_t_max"].append(float(projs.max()))

        if mid is None:
            wc_2shw_pca_vtx_xs.append(np.nan)
            wc_2shw_pca_vtx_ys.append(np.nan)
            wc_2shw_pca_vtx_zs.append(np.nan)
            continue
        wc_2shw_pca_vtx_xs.append(float(mid[0]))
        wc_2shw_pca_vtx_ys.append(float(mid[1]))
        wc_2shw_pca_vtx_zs.append(float(mid[2]))

    df["wc_2shw_pca_vtx_x"] = wc_2shw_pca_vtx_xs
    df["wc_2shw_pca_vtx_y"] = wc_2shw_pca_vtx_ys
    df["wc_2shw_pca_vtx_z"] = wc_2shw_pca_vtx_zs
    for col, lst in _pca_cols.items():
        df[col] = lst

    proton_vtx_defs = {
        "wcvtx":     (nuvtx_x,     nuvtx_y,     nuvtx_z),
        "wcshwrvtx":   (showervtx_x, showervtx_y, showervtx_z),
        "wc2shwvtx":   (df["wc_2shw_vtx_x"].to_numpy(), df["wc_2shw_vtx_y"].to_numpy(), df["wc_2shw_vtx_z"].to_numpy()),
        "lanternvtx":  (df["lantern_vtxX"].to_numpy(), df["lantern_vtxY"].to_numpy(), df["lantern_vtxZ"].to_numpy()),
        "gleevtx":     (df["glee_reco_vertex_x"].to_numpy(), df["glee_reco_vertex_y"].to_numpy(), df["glee_reco_vertex_z"].to_numpy()),
        "pandoravtx":  (df["pandora_reco_nu_vtx_sce_x"].to_numpy(), df["pandora_reco_nu_vtx_sce_y"].to_numpy(), df["pandora_reco_nu_vtx_sce_z"].to_numpy()),
    }
    num_protons_35_MeV_75cm_lists = {k: [] for k in proton_vtx_defs}
    reco_shower_E_for_vtx = df["wc_reco_showerMomentum"].to_numpy()

    def proton_vtx_is_valid(k, i):
        """False for NaN vertices and each vertex's no-vertex default: WC nu vtx (-1, -1, -1),
        WC shower vtx when there is no reco shower (showerMomentum[3] <= 0; vtx (-1, -1, -1)),
        lantern -999, gLEE -99999, Pandora -3.4e38 (no neutrino slice)."""
        vx, vy, vz = proton_vtx_defs[k]
        x, y, z = float(vx[i]), float(vy[i]), float(vz[i])
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            return False
        if x <= -900 or y <= -900 or z <= -900:
            return False
        if k == "wcvtx" and x == -1 and y == -1 and z == -1:
            return False
        if k == "wcshwrvtx":
            shower_mom = reco_shower_E_for_vtx[i]
            if (isinstance(shower_mom, float) and np.isnan(shower_mom)) or not (shower_mom[3] > 0):
                return False
        return True

    for i in tqdm(range(df.shape[0]), desc="Adding WC reco prim proton and other track variables", mininterval=10):
        if isinstance(reco_pdg[i], float) and np.isnan(reco_pdg[i]):
            max_prim_proton_energies.append(np.nan)
            max_prim_proton_costhetas.append(np.nan)
            max_prim_proton_phis.append(np.nan)
            sum_prim_proton_energies.append(np.nan)
            max_prim_other_track_energies.append(np.nan)
            max_prim_other_track_costhetas.append(np.nan)
            max_prim_other_track_phis.append(np.nan)
            for k in proton_vtx_defs:
                num_protons_35_MeV_75cm_lists[k].append(np.nan)
            continue

        num_particles = len(reco_pdg[i])
        max_prim_proton_energy = -1.
        max_prim_proton_costheta = -2.
        max_prim_proton_phi = -999.
        sum_prim_proton_energy = 0.
        max_prim_other_track_energy = -1.
        max_prim_other_track_costheta = -2.
        max_prim_other_track_phi = -999.
        num_protons_35_MeV_75cm = {k: 0 for k in proton_vtx_defs}
        vtx_valid = {k: proton_vtx_is_valid(k, i) for k in proton_vtx_defs}
        for j in range(num_particles):
            if reco_pdg[i][j] == 2212 and reco_startMomentum[i][j][3] * 1000. - 938.272088 > 35.: # proton (any, not just primary); [3] is the total energy in GeV, so cut on KE in MeV like the truth version above
                for k, (vx, vy, vz) in proton_vtx_defs.items():
                    if vtx_valid[k]:
                        dist = np.sqrt((reco_startXYZT[i][j][0] - vx[i])**2 +
                                       (reco_startXYZT[i][j][1] - vy[i])**2 +
                                       (reco_startXYZT[i][j][2] - vz[i])**2)
                        if dist < 75:
                            num_protons_35_MeV_75cm[k] += 1
            if reco_mother[i][j] == 0: # primary
                if reco_pdg[i][j] == 2212: # proton
                    ke = reco_startMomentum[i][j][3] * 1000. - 938.272088 # [3] is the total energy in GeV, store KE in MeV like the truth version
                    if ke > 0.:
                        sum_prim_proton_energy += ke # summed primary proton KE in MeV, mirroring wc_true_sum_prim_proton_energy
                    if ke > max_prim_proton_energy:
                        tot_momentum = np.sqrt(reco_startMomentum[i][j][0]**2 + reco_startMomentum[i][j][1]**2 + reco_startMomentum[i][j][2]**2)
                        max_prim_proton_energy = ke
                        max_prim_proton_costheta = reco_startMomentum[i][j][2] / tot_momentum if tot_momentum > 0 else -2. # p_z / |p| (dividing by [3] would squash costheta)
                        max_prim_proton_phi = np.arctan2(reco_startMomentum[i][j][1], reco_startMomentum[i][j][0]) * 180. / np.pi
                elif abs(reco_pdg[i][j]) in (13, 211): # other track: WC reco labels non-proton tracks 13 or 211 (same as the multiplicity counters above)
                    ke = reco_startMomentum[i][j][3] * 1000. - 105.6583755 # [3] is the total energy in GeV, store KE in MeV under the muon hypothesis
                    if ke > max_prim_other_track_energy:
                        tot_momentum = np.sqrt(reco_startMomentum[i][j][0]**2 + reco_startMomentum[i][j][1]**2 + reco_startMomentum[i][j][2]**2)
                        max_prim_other_track_energy = ke
                        max_prim_other_track_costheta = reco_startMomentum[i][j][2] / tot_momentum if tot_momentum > 0 else -2. # p_z / |p| (dividing by [3] would squash costheta)
                        max_prim_other_track_phi = np.arctan2(reco_startMomentum[i][j][1], reco_startMomentum[i][j][0]) * 180. / np.pi

        max_prim_proton_energies.append(max_prim_proton_energy)
        max_prim_proton_costhetas.append(max_prim_proton_costheta)
        max_prim_proton_phis.append(max_prim_proton_phi)
        sum_prim_proton_energies.append(sum_prim_proton_energy)
        max_prim_other_track_energies.append(max_prim_other_track_energy)
        max_prim_other_track_costhetas.append(max_prim_other_track_costheta)
        max_prim_other_track_phis.append(max_prim_other_track_phi)
        for k in proton_vtx_defs:
            num_protons_35_MeV_75cm_lists[k].append(num_protons_35_MeV_75cm[k] if vtx_valid[k] else np.nan) # NaN, not 0, when that vertex doesn't exist

    # add all new columns in one concat to avoid DataFrame fragmentation
    # (many individual df[col] = ... inserts trigger pandas PerformanceWarnings)
    new_cols = {
        "wc_reco_max_prim_proton_energy": max_prim_proton_energies,
        "wc_reco_max_prim_proton_costheta": max_prim_proton_costhetas,
        "wc_reco_max_prim_proton_phi": max_prim_proton_phis,
        "wc_reco_sum_prim_proton_energy": sum_prim_proton_energies,
        "wc_reco_max_prim_other_track_energy": max_prim_other_track_energies,
        "wc_reco_max_prim_other_track_costheta": max_prim_other_track_costhetas,
        "wc_reco_max_prim_other_track_phi": max_prim_other_track_phis,
    }
    for k in proton_vtx_defs:
        new_cols[f"wc_reco_num_protons_35_MeV_75cm_from_{k}"] = num_protons_35_MeV_75cm_lists[k]
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df


def add_extra_true_photon_variables(df):

    if not "wc_truth_pdg" in df.columns: # don't add these variables if the whole df is EXT, for example
        return df

    true_num_gamma = []
    true_gamma_energies = []
    true_gamma_pairconversion_xs = []
    true_gamma_pairconversion_ys = []
    true_gamma_pairconversion_zs = []
    true_num_gamma_pairconvert = []
    true_num_gamma_pairconvert_in_FV = []
    true_num_gamma_pairconvert_in_FV_20_MeV = []
    true_num_prim_gamma = []

    truth_pdg_arr = df["wc_truth_pdg"].to_numpy()
    truth_id_arr = df["wc_truth_id"].to_numpy()
    truth_mother_arr = df["wc_truth_mother"].to_numpy()
    truth_startMomentum_arr = df["wc_truth_startMomentum"].to_numpy()
    truth_startXYZT_arr = df["wc_truth_startXYZT"].to_numpy()


    for event_i in tqdm(range(df.shape[0]), desc="Adding true photon variables", mininterval=10):

        if isinstance(truth_id_arr[event_i], float) and np.isnan(truth_id_arr[event_i]):
            true_num_gamma.append(np.nan)
            true_gamma_energies.append(np.nan)
            true_gamma_pairconversion_xs.append(np.nan)
            true_gamma_pairconversion_ys.append(np.nan)
            true_gamma_pairconversion_zs.append(np.nan)
            true_num_gamma_pairconvert.append(np.nan)
            true_num_gamma_pairconvert_in_FV.append(np.nan)
            true_num_gamma_pairconvert_in_FV_20_MeV.append(np.nan)
            true_num_prim_gamma.append(np.nan)
            continue

        num_particles = len(truth_id_arr[event_i])
        
        curr_true_num_gamma = 0
        curr_true_gamma_energies = []
        curr_true_gamma_pairconversion_xs = []
        curr_true_gamma_pairconversion_ys = []
        curr_true_gamma_pairconversion_zs = []
        curr_true_num_gamma_pairconvert = 0
        curr_true_num_gamma_pairconvert_in_FV = 0
        curr_true_num_gamma_pairconvert_in_FV_20_MeV = 0
        curr_true_num_prim_gamma = 0

        pi0_ids = []
        for i in range(num_particles):
            if truth_pdg_arr[event_i][i] == 111:
                pi0_ids.append(truth_id_arr[event_i][i])

        primary_or_pi0_gamma_ids = []
        for i in range(num_particles):

            if truth_mother_arr[event_i][i] in pi0_ids or truth_mother_arr[event_i][i] == 0: # this is a daughter of a pi0 or a primary particle
                if truth_pdg_arr[event_i][i] == 22: # this is a photon from a pi0 or a primary photon (most likely from an eta or Delta radiative)

                    curr_true_num_gamma += 1
                    curr_true_gamma_energies.append(truth_startMomentum_arr[event_i][i][3])
                    primary_or_pi0_gamma_ids.append(truth_id_arr[event_i][i])

                    if truth_mother_arr[event_i][i] == 0:
                        curr_true_num_prim_gamma += 1


        # looking for the first point where the photon transfers more than half its energy to daughter charged particles
        # should be 100% for pair production, but compton scatters can also effectively cause the start of a shower
        # daughter particles could disappear from the geant tree even if it pair converts, that type of photon won't be included here

        # Create a mapping from photon ID to its position in the energy list
        photon_id_to_position = {photon_id: pos for pos, photon_id in enumerate(primary_or_pi0_gamma_ids)}
        
        # Initialize conversion point lists with None values
        curr_true_gamma_pairconversion_xs = [None] * len(primary_or_pi0_gamma_ids)
        curr_true_gamma_pairconversion_ys = [None] * len(primary_or_pi0_gamma_ids)
        curr_true_gamma_pairconversion_zs = [None] * len(primary_or_pi0_gamma_ids)
        
        # looking for pair conversion points, allowing for the possibility of Compton scattering
        for i in range(num_particles):
            if truth_id_arr[event_i][i] in primary_or_pi0_gamma_ids: # pi0/primary -> gamma, this won't include the manually deleted photon

                original_gamma_energy = truth_startMomentum_arr[event_i][i][3]

                # the photon plus any photons descended from it through photons only. Geant4 usually keeps the photon's
                # track ID through a Compton scatter, so this is normally just the original photon
                photon_chain_ids = {truth_id_arr[event_i][i]}
                added_photon = True
                while added_photon:
                    added_photon = False
                    for j in range(num_particles):
                        if (truth_pdg_arr[event_i][j] == 22 and truth_mother_arr[event_i][j] in photon_chain_ids
                                and truth_id_arr[event_i][j] not in photon_chain_ids):
                            photon_chain_ids.add(truth_id_arr[event_i][j])
                            added_photon = True

                # electrons/positrons created directly by those photons (Compton electrons and the pair), in order of creation time
                charged_daughter_indices = [j for j in range(num_particles)
                                            if abs(truth_pdg_arr[event_i][j]) == 11 and truth_mother_arr[event_i][j] in photon_chain_ids]
                charged_daughter_indices.sort(key=lambda j: truth_startXYZT_arr[event_i][j][3])

                # the conversion point is the start of the e+- that brings the cumulative energy transferred to charged
                # particles above half the photon energy
                conversion_index = None
                cumulative_deposited_energy = 0
                for j in charged_daughter_indices:
                    cumulative_deposited_energy += truth_startMomentum_arr[event_i][j][3]
                    if cumulative_deposited_energy > original_gamma_energy / 2:
                        conversion_index = j
                        break

                if conversion_index is None: # never passed half: photoelectric absorption, left the detector, or daughters missing from the Geant tree
                    continue

                # Store conversion point in the correct position based on photon ID
                position = photon_id_to_position[truth_id_arr[event_i][i]]

                curr_true_gamma_pairconversion_xs[position] = truth_startXYZT_arr[event_i][conversion_index][0]
                curr_true_gamma_pairconversion_ys[position] = truth_startXYZT_arr[event_i][conversion_index][1]
                curr_true_gamma_pairconversion_zs[position] = truth_startXYZT_arr[event_i][conversion_index][2]
                curr_true_num_gamma_pairconvert += 1

                if -1 < curr_true_gamma_pairconversion_xs[position] <= 254.3 and -115.0 < curr_true_gamma_pairconversion_ys[position] <= 117.0 and 0.6 < curr_true_gamma_pairconversion_zs[position] <= 1036.4:
                    curr_true_num_gamma_pairconvert_in_FV += 1

                    if original_gamma_energy > 0.02:
                        curr_true_num_gamma_pairconvert_in_FV_20_MeV += 1

        # Filter out None values from conversion point lists
        curr_true_gamma_pairconversion_xs = [x for x in curr_true_gamma_pairconversion_xs if x is not None]
        curr_true_gamma_pairconversion_ys = [y for y in curr_true_gamma_pairconversion_ys if y is not None]
        curr_true_gamma_pairconversion_zs = [z for z in curr_true_gamma_pairconversion_zs if z is not None]
        
        true_num_gamma.append(curr_true_num_gamma)
        true_gamma_energies.append(curr_true_gamma_energies)
        true_gamma_pairconversion_xs.append(curr_true_gamma_pairconversion_xs)
        true_gamma_pairconversion_ys.append(curr_true_gamma_pairconversion_ys)
        true_gamma_pairconversion_zs.append(curr_true_gamma_pairconversion_zs)
        true_num_gamma_pairconvert.append(curr_true_num_gamma_pairconvert)
        true_num_gamma_pairconvert_in_FV.append(curr_true_num_gamma_pairconvert_in_FV)
        true_num_gamma_pairconvert_in_FV_20_MeV.append(curr_true_num_gamma_pairconvert_in_FV_20_MeV)
        true_num_prim_gamma.append(curr_true_num_prim_gamma)


    new_cols = {
        "true_num_gamma": true_num_gamma,
        "true_gamma_energies": true_gamma_energies,
        "true_gamma_pairconversion_xs": true_gamma_pairconversion_xs,
        "true_gamma_pairconversion_ys": true_gamma_pairconversion_ys,
        "true_gamma_pairconversion_zs": true_gamma_pairconversion_zs,
        "true_num_gamma_pairconvert": true_num_gamma_pairconvert,
        "true_num_gamma_pairconvert_in_FV": true_num_gamma_pairconvert_in_FV,
        "true_num_gamma_pairconvert_in_FV_20_MeV": true_num_gamma_pairconvert_in_FV_20_MeV,
        "true_one_pairconvert_in_FV_20_MeV": [x == 1 for x in true_num_gamma_pairconvert_in_FV_20_MeV],
        "true_num_prim_gamma": true_num_prim_gamma,
    }
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df

def do_spacepoint_postprocessing(df):

    if not "wc_truth_pdg" in df.columns: # don't add these variables if the whole df is EXT, for example
        return df

    # min distance from true pair conversion vertex to any WC reco spacepoint
    true_gamma_pairconversion_xs_events = df["true_gamma_pairconversion_xs"].to_numpy()
    true_gamma_pairconversion_ys_events = df["true_gamma_pairconversion_ys"].to_numpy()
    true_gamma_pairconversion_zs_events = df["true_gamma_pairconversion_zs"].to_numpy()
    spacepoint_xs_events = df["wc_Trecchargeblob_spacepoints_x"].to_numpy()
    spacepoint_ys_events = df["wc_Trecchargeblob_spacepoints_y"].to_numpy()
    spacepoint_zs_events = df["wc_Trecchargeblob_spacepoints_z"].to_numpy()
    min_distances_events = []
    for event_i in tqdm(range(len(true_gamma_pairconversion_xs_events)), desc="Adding spacepoint postprocessing variables", mininterval=10):
        true_gamma_pairconversion_xs = true_gamma_pairconversion_xs_events[event_i]
        true_gamma_pairconversion_ys = true_gamma_pairconversion_ys_events[event_i]
        true_gamma_pairconversion_zs = true_gamma_pairconversion_zs_events[event_i]
        spacepoint_xs = spacepoint_xs_events[event_i]
        spacepoint_ys = spacepoint_ys_events[event_i]
        spacepoint_zs = spacepoint_zs_events[event_i]
        min_distances = []
        # Handle events with no true pair conversion points recorded
        if isinstance(true_gamma_pairconversion_xs, float) or len(true_gamma_pairconversion_xs) == 0:
            min_distances_events.append(np.nan)
            continue
        if isinstance(spacepoint_xs, float) or len(spacepoint_xs) == 0:
            min_distances_events.append(np.nan)
            continue
        for true_photon_i in range(len(true_gamma_pairconversion_xs)):
            min_distance = 999999
            pairconvert_x = true_gamma_pairconversion_xs[true_photon_i]
            pairconvert_y = true_gamma_pairconversion_ys[true_photon_i]
            pairconvert_z = true_gamma_pairconversion_zs[true_photon_i]
            for spacepoint_i in range(len(spacepoint_xs)):
                spacepoint_x = spacepoint_xs[spacepoint_i]
                spacepoint_y = spacepoint_ys[spacepoint_i]
                spacepoint_z = spacepoint_zs[spacepoint_i]
                distance = np.sqrt((pairconvert_x - spacepoint_x)**2 + (pairconvert_y - spacepoint_y)**2 + (pairconvert_z - spacepoint_z)**2)
                if distance < min_distance:
                    min_distance = distance
            min_distances.append(min_distance)
        min_distances_events.append(min_distances)
    new_cols = {
        "wc_true_gamma_pairconversion_spacepoint_min_distances": min_distances_events,
        "wc_true_gamma_pairconversion_spacepoint_max_min_distance": [np.max(x) if isinstance(x, list) and len(x) > 0 else np.nan for x in min_distances_events],
    }
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df


def _add_signal_category(all_df, name, queries, labels, debug_columns=None, verify=True):
    """Assign a `<name>_signal_category` integer column and (when ``verify``) confirm
    the categories are exhaustive and mutually exclusive.

    The `pl.when(...).then(...)...otherwise(-1)` chain alone collapses any
    overlap onto whichever condition appears first, so a separate independent
    check (summing condition matches per event) is required to catch overlap.

    With ``verify=False`` only the column is assigned (no printing, no exhaustive/
    exclusive check) -- used when the df is one chunk of a batched build and the
    diagnostics are run once globally afterward by ``verify_signal_categories``.
    """
    col_name = f"{name}_signal_category"
    print(f"Adding {name} signal categories...")

    conditions = [eval(q, {'pl': pl, '__builtins__': {}}) for q in queries]

    expr = None
    for i, cond in enumerate(conditions):
        expr = pl.when(cond).then(pl.lit(i)) if expr is None else expr.when(cond).then(pl.lit(i))
    expr = expr.otherwise(pl.lit(-1))
    all_df = all_df.with_columns(expr.alias(col_name))

    if not verify:
        return all_df

    # diagnostic per-category weighted yield: use whichever net-weight column is
    # present (the open-data weighting on the main df, or the detvar df's
    # wc_net_weight), falling back to the raw count if none exists.
    weight_col = next((c for c in ("wc_net_weight_open_data", "wc_net_weight")
                       if c in all_df.columns), None)
    print(f"\n{name} signal categories (weighted by {weight_col or 'unweighted count'}):")
    for i, label in enumerate(labels):
        in_cat = pl.col(col_name) == i
        n_cat, wsum = all_df.select(
            in_cat.sum(),
            pl.col(weight_col).filter(in_cat).sum() if weight_col is not None else pl.lit(None),
        ).row(0)
        wsum = 0.0 if wsum is None else wsum
        print(f"    {label}: {wsum:.2f} ({n_cat})")

    # Coalesce nulls so a null condition counts as not-matched (otherwise the
    # cast-to-Int8 sum would be null and slip past the count check).
    match_count = pl.sum_horizontal([
        pl.coalesce(cond, pl.lit(False)).cast(pl.Int8) for cond in conditions
    ])
    n_no_match, n_multi_match = all_df.select([
        (match_count == 0).sum().alias("n_no"),
        (match_count > 1).sum().alias("n_multi"),
    ]).row(0)

    available_debug_cols = [c for c in (debug_columns or []) if c in all_df.columns]

    if n_multi_match > 0:
        print(f"Error: {n_multi_match} events match multiple {name} categories")
        match_df = all_df.with_columns(
            [pl.coalesce(cond, pl.lit(False)).alias(f"_match_{i}") for i, cond in enumerate(conditions)]
            + [match_count.alias("_n_match")]
        )
        overlap_df = match_df.filter(pl.col("_n_match") > 1)
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                pair_n = overlap_df.filter(pl.col(f"_match_{i}") & pl.col(f"_match_{j}")).height
                if pair_n:
                    print(f"  {labels[i]} & {labels[j]}: {pair_n} events")
        if available_debug_cols:
            for row in overlap_df.select(available_debug_cols + ["_n_match"]).head(5).iter_rows(named=True):
                print(f"  Multi-match example: {row}")
        raise AssertionError

    if n_no_match > 0:
        print(f"Uncategorized {name} signal categories ({n_no_match} events)!")
        no_match_df = all_df.filter(match_count == 0)
        unique_filetypes = no_match_df["filetype"].unique().to_list()
        print(f"Unique filetypes in uncategorized events: {unique_filetypes}")
        for ft in unique_filetypes:
            print(f"  {ft}: {no_match_df.filter(pl.col('filetype') == ft).height} events")
        if available_debug_cols:
            for row in no_match_df.select(available_debug_cols).head(5).iter_rows(named=True):
                print(f"  No-match example: {row}")
        raise AssertionError

    return all_df


# ── Signal-category specs (module-level so add_signal_categories and the global
# verify_signal_categories below both drive off one definition) ──
_topological_debug_cols = [
    "filename", "filetype", "run", "subrun", "event",
    "normal_overlay", "del1g_overlay", "iso1g_overlay",
    "wc_truth_inFV", "wc_truth_0e", "wc_truth_1e",
    "wc_truth_0g", "wc_truth_1g", "wc_truth_2g", "wc_truth_3plusg",
    "wc_truth_0mu", "wc_truth_1mu", "wc_truth_Np", "wc_truth_0p",
    "wc_truth_nuPdg", "wc_truth_isCC",
]
_del1g_truth_debug_cols = [
    "filename", "filetype", "run", "subrun", "event",
    "normal_overlay", "del1g_overlay", "iso1g_overlay",
    "wc_truth_inFV", "wc_truth_Np", "wc_truth_0p", "wc_truth_0mu",
    "wc_truth_isNC", "wc_truth_nueCC", "wc_truth_numuCC",
    "wc_truth_NCDelta", "wc_truth_NCDeltaRad", "wc_truth_numuCCDeltaRad",
    "wc_truth_0pi0", "wc_truth_1pi0", "wc_truth_multi_pi0",
    "wc_true_has_pi0_dalitz_decay",
    "true_num_prim_gamma",
    "wc_true_has_photonuclear_absorption",
    "true_num_gamma_pairconvert_in_FV",
    "true_num_gamma_pairconvert_in_FV_20_MeV",
    "wc_true_gamma_pairconversion_spacepoint_max_min_distance",
]
_filetype_debug_cols = [
    "filename", "filetype", "run", "subrun", "event",
    "wc_truth_inFV", "wc_truth_Np", "wc_truth_0mu",
]

_SIGNAL_CATEGORY_SPECS = [
    ("topological", topological_category_queries, topological_category_labels, _topological_debug_cols),
    ("del1g_detailed", del1g_detailed_category_queries, del1g_detailed_category_labels, _del1g_truth_debug_cols),
    ("del1g_simple", del1g_simple_category_queries, del1g_simple_category_labels, _del1g_truth_debug_cols),
    ("filetype", filetype_category_queries, filetype_category_labels, _filetype_debug_cols),
    ("erin", erin_category_queries, erin_category_labels, _filetype_debug_cols),
]


def _collect_scalar_aggs_verified(lf, agg, max_tries=4, rtol=1e-6):
    """Collect a wide scalar-aggregation select, running it TWICE and requiring the two
    passes to agree before trusting the numbers.

    polars 1.34's streaming engine has a race that can silently return wrong values for
    selects with many aggregation expressions under concurrent machine load (observed in
    save_PROfit_rootfiles._spline_list_lengths: a 144-aggregation select returned a
    chunk's flattened element count instead of a per-row list length).  The corruption
    is nondeterministic garbage tied to racing chunk sizes, so two independent passes
    agreeing on every value is decisive.  Integers must match exactly; floats within
    rtol, since streaming summation order can legitimately differ between passes."""
    prev = None
    for attempt in range(max_tries):
        res = lf.select(agg).collect(engine="streaming").row(0, named=True)
        if prev is not None:
            ok = True
            for k, v in res.items():
                p = prev[k]
                if isinstance(v, float) and isinstance(p, float):
                    if v != p and abs(v - p) > rtol * max(abs(v), abs(p), 1.0):
                        ok = False
                        break
                elif v != p:
                    ok = False
                    break
            if ok:
                return res
            print(f"  WARNING: streaming aggregation gave inconsistent results on pass {attempt + 1} "
                  f"(polars wide-multi-agg race); retrying...", flush=True)
        prev = res
    raise RuntimeError(
        f"streaming aggregation results did not stabilize in {max_tries} passes; "
        "machine may be under extreme load -- rerun, or see the polars wide-multi-agg race note above")


def verify_signal_categories(lf):
    """Print per-category weighted yields and verify every signal category is
    exhaustive (no uncategorized events) and mutually exclusive (no event matching
    multiple categories) over the WHOLE dataset at once.

    Accepts an eager DataFrame or a LazyFrame.  All counts come from a single
    streaming aggregation pass (scalar sums only), so a LazyFrame scan over the
    per-batch parquets verifies globally without ever materializing the full df.
    (The pass is run twice via _collect_scalar_aggs_verified to guard against the
    polars streaming wide-multi-agg race.)  Raises AssertionError on any overlap or
    uncategorized events -- the same check _add_signal_category does per-df, but
    applied once across all batches.
    """
    lf = lf.lazy() if isinstance(lf, pl.DataFrame) else lf
    names = lf.collect_schema().names()
    weight_col = next((c for c in ("wc_net_weight_open_data", "wc_net_weight") if c in names), None)

    # One scalar aggregation covering every category: per-category no-match / multi-match
    # counts (recomputed from the raw conditions, since the assigned column collapses
    # overlap), plus per-(category, label) weighted yield + raw count.
    conds_by_name = {}
    agg = []
    for name, queries, labels, _dbg in _SIGNAL_CATEGORY_SPECS:
        conds = [eval(q, {'pl': pl, '__builtins__': {}}) for q in queries]
        conds_by_name[name] = conds
        mc = pl.sum_horizontal([pl.coalesce(c, pl.lit(False)).cast(pl.Int8) for c in conds])
        agg.append((mc == 0).sum().alias(f"{name}__n_no"))
        agg.append((mc > 1).sum().alias(f"{name}__n_multi"))
        col = pl.col(f"{name}_signal_category")
        for i in range(len(labels)):
            agg.append((col == i).sum().alias(f"{name}__n_{i}"))
            if weight_col is not None:
                agg.append(
                    pl.when(col == i).then(pl.col(weight_col)).otherwise(0.0).sum().alias(f"{name}__w_{i}")
                )
    res = _collect_scalar_aggs_verified(lf, agg)

    failures = []
    for name, queries, labels, _dbg in _SIGNAL_CATEGORY_SPECS:
        print(f"\n{name} signal categories (weighted by {weight_col or 'unweighted count'}):")
        for i, label in enumerate(labels):
            w = res[f"{name}__w_{i}"] if weight_col is not None else 0.0
            print(f"    {label}: {w:.2f} ({res[f'{name}__n_{i}']})")
        if res[f"{name}__n_multi"] > 0 or res[f"{name}__n_no"] > 0:
            failures.append(name)

    # Failure path only (rare + fatal): collect bounded diagnostics lazily, mirroring
    # _add_signal_category's reporting without materializing the full offending set.
    for name, queries, labels, dbg in _SIGNAL_CATEGORY_SPECS:
        if name not in failures:
            continue
        conds = conds_by_name[name]
        mc = pl.sum_horizontal([pl.coalesce(c, pl.lit(False)).cast(pl.Int8) for c in conds])
        available_debug_cols = [c for c in dbg if c in names]
        if res[f"{name}__n_multi"] > 0:
            print(f"Error: {res[f'{name}__n_multi']} events match multiple {name} categories")
            pair_aggs = [
                (pl.coalesce(conds[i], pl.lit(False)) & pl.coalesce(conds[j], pl.lit(False))).sum().alias(f"_p_{i}_{j}")
                for i in range(len(labels)) for j in range(i + 1, len(labels))
            ]
            if pair_aggs:
                pr = _collect_scalar_aggs_verified(lf, pair_aggs)
                for i in range(len(labels)):
                    for j in range(i + 1, len(labels)):
                        if pr[f"_p_{i}_{j}"]:
                            print(f"  {labels[i]} & {labels[j]}: {pr[f'_p_{i}_{j}']} events")
            if available_debug_cols:
                ex = lf.filter(mc > 1).select(available_debug_cols).head(5).collect(engine="streaming")
                for row in ex.iter_rows(named=True):
                    print(f"  Multi-match example: {row}")
        if res[f"{name}__n_no"] > 0:
            print(f"Uncategorized {name} signal categories ({res[f'{name}__n_no']} events)!")
            ftc = lf.filter(mc == 0).group_by("filetype").agg(pl.len().alias("n")).collect(engine="streaming")
            for r in ftc.iter_rows(named=True):
                print(f"  {r['filetype']}: {r['n']} events")
            if available_debug_cols:
                ex = lf.filter(mc == 0).select(available_debug_cols).head(5).collect(engine="streaming")
                for row in ex.iter_rows(named=True):
                    print(f"  No-match example: {row}")
        raise AssertionError

    print("\nsignal category verification passed (exhaustive + mutually exclusive across all events)")


def add_signal_categories(all_df, verify=True):

    print("Adding extra columns for truth categories...")

    # Add overlay type columns using Polars expressions
    all_df = all_df.with_columns([
        (
            (pl.col("filetype") == "nu_overlay") | 
            (pl.col("filetype") == "nue_overlay") | 
            (pl.col("filetype") == "nc_pi0_overlay") | 
            (pl.col("filetype") == "ncdeltarad_overlay") | 
            (pl.col("filetype") == "numucc_pi0_overlay")
        ).alias("normal_overlay"),
        (pl.col("filetype") == "delete_one_gamma_overlay").alias("del1g_overlay"),
        (pl.col("filetype") == "isotropic_one_gamma_overlay").alias("iso1g_overlay"),
        
        # Truth variables
        pl.col("wc_truth_vtxInside").cast(pl.Boolean).alias("wc_truth_inFV"),
        
        # Gamma counts
        (pl.col("true_num_gamma_pairconvert_in_FV") == 0).alias("wc_truth_0g"),
        (pl.col("true_num_gamma_pairconvert_in_FV") == 1).alias("wc_truth_1g"),
        (pl.col("true_num_gamma_pairconvert_in_FV") == 2).alias("wc_truth_2g"),
        (pl.col("true_num_gamma_pairconvert_in_FV") >= 3).alias("wc_truth_3plusg"),
        
        # Proton energy
        (pl.col("wc_true_max_prim_proton_energy") >= 35).alias("wc_truth_Np"),
        (pl.col("wc_true_max_prim_proton_energy") < 35).alias("wc_truth_0p"),

        # neutron energy
        (pl.col("wc_true_max_prim_neutron_energy") >= 35).alias("wc_truth_Nn"),
        (pl.col("wc_true_max_prim_neutron_energy") < 35).alias("wc_truth_0n"),
        
        # CC/NC types
        (pl.col("wc_truth_isCC").cast(pl.Boolean) & (pl.col("wc_truth_nuPdg").abs() == 14)).alias("wc_truth_numuCC"),
        (pl.col("wc_truth_isCC").cast(pl.Boolean) & (pl.col("wc_truth_nuPdg").abs() == 12)).alias("wc_truth_nueCC"),
        pl.col("wc_truth_isCC").cast(pl.Boolean).alias("wc_truth_isCC"),
        
        # Pi0 counts
        (pl.col("wc_truth_NprimPio") == 0).alias("wc_truth_0pi0"),
        (pl.col("wc_truth_NprimPio") == 1).alias("wc_truth_1pi0"),
        (pl.col("wc_truth_NprimPio") > 1).alias("wc_truth_multi_pi0"),
    ])
    
    # Add derived boolean columns
    all_df = all_df.with_columns([
        (~pl.col("wc_truth_numuCC")).alias("wc_truth_notnumuCC"),
        (~pl.col("wc_truth_nueCC")).alias("wc_truth_notnueCC"),
        (~pl.col("wc_truth_isCC")).alias("wc_truth_isNC"),
        (pl.col("wc_truth_numuCC") & pl.col("wc_truth_inFV")).alias("wc_truth_1mu"),
        (~(pl.col("wc_truth_numuCC") & pl.col("wc_truth_inFV"))).alias("wc_truth_0mu"),
        (pl.col("wc_truth_nueCC") & pl.col("wc_truth_inFV")).alias("wc_truth_1e"),
        (~(pl.col("wc_truth_nueCC") & pl.col("wc_truth_inFV"))).alias("wc_truth_0e"),
    ])
    
    # wc_truth_NCDelta actually means true NC Delta radiative or true CC Delta radiative
    # see https://microboone.slack.com/archives/C08LHGZSXC4/p1757450436839739
    all_df = all_df.with_columns([
        ((~pl.col("wc_truth_isCC")) & pl.col("wc_truth_NCDelta").cast(pl.Boolean)).alias("wc_truth_NCDeltaRad"),
        (pl.col("wc_truth_numuCC") & pl.col("wc_truth_NCDelta").cast(pl.Boolean)).alias("wc_truth_numuCCDeltaRad"),
        (pl.col("wc_truth_nueCC") & pl.col("wc_truth_NCDelta").cast(pl.Boolean)).alias("wc_truth_nueCCDeltaRad"),
    ])

    all_df = all_df.with_columns([
        (
            (pl.col("wc_truth_single_photon") == 1) &
            (
                (pl.col("wc_truth_isCC") == 0) |
                ((pl.col("wc_truth_isCC") == 1) & (pl.col("wc_truth_nuPdg").abs() == 14) & ((pl.col("wc_truth_muonMomentum_3") - 0.105658).abs() < 0.1))
            )
        ).cast(pl.Int32).alias("erin_inclusive_1g_true_sig")
    ])

    # For each vertex type and radius, build combined proton + blip counts.
    # Two proton cut variants: with 75cm distance cut (vtx-specific), and without.
    _vtx_keys = ["wcvtx", "wcshwrvtx", "wc2shwvtx", "lanternvtx", "gleevtx", "pandoravtx"]
    _blip_2shwr_radii = [1, 3, 10]
    _combined_exprs = [
        (pl.col("blip_backtrack_cones_n") + pl.col("wc_reco_num_protons_35_MeV"))
        .alias("wc_reco_num_protons_35_MeV_plus_backtrack_blips"),
    ]
    for _vtx in _vtx_keys:
        _combined_exprs.append(
            (pl.col("blip_backtrack_cones_n") + pl.col(f"wc_reco_num_protons_35_MeV_75cm_from_{_vtx}"))
            .alias(f"wc_reco_num_protons_35_MeV_75cm_from_{_vtx}_plus_backtrack_blips")
        )
        for _R in _blip_2shwr_radii:
            _combined_exprs.append(
                (pl.col(f"blip_2shwr_{_vtx}_nWithin_{_R}cm") + pl.col("wc_reco_num_protons_35_MeV"))
                .alias(f"wc_reco_num_protons_35_MeV_plus_{_vtx}_{_R}cm_vertex_blips")
            )
            _combined_exprs.append(
                (pl.col(f"blip_2shwr_{_vtx}_nWithin_{_R}cm") + pl.col(f"wc_reco_num_protons_35_MeV_75cm_from_{_vtx}"))
                .alias(f"wc_reco_num_protons_35_MeV_75cm_from_{_vtx}_plus_{_vtx}_{_R}cm_vertex_blips")
            )
    all_df = all_df.with_columns(_combined_exprs)

    for _name, _queries, _labels, _dbg in _SIGNAL_CATEGORY_SPECS:
        all_df = _add_signal_category(
            all_df, _name, _queries, _labels, debug_columns=_dbg, verify=verify,
        )

    print("finished adding signal categories")

    return all_df


def do_pandora_postprocessing(df):

    vector_var_dic = {}
    for var in pandora_vector_vars_with_prefix:
        vector_var_dic[var] = df[var].to_numpy()
    
    processed_var_dic = defaultdict(list)

    num_events = len(vector_var_dic[pandora_vector_vars_with_prefix[0]])
    for event_i in tqdm(range(num_events), desc="Analyzing pandora pfps", mininterval=10):
        curr_event_vector_var_dic = {}
        for var in pandora_vector_vars_with_prefix:
            curr_event_vector_var_dic[var] = vector_var_dic[var][event_i]

        curr_event_processed_var_dic = {}

        # the PFPs with the three largest trk_len, longest first; NaN when there are fewer.  PFPs without a track
        # fit (trk_len = -3.4e38 sentinel) or with non-positive length are skipped
        # (before 2026-11-23 a bug never updated the running maxima, so these slots held the *last* three PFPs
        # with trk_len > 0 in vector order instead, "max" being the last one)
        trk_lens = np.asarray(curr_event_vector_var_dic["pandora_trk_len_v"], dtype=float)
        finite_idx = np.flatnonzero(np.isfinite(trk_lens) & (trk_lens > 0))
        longest = finite_idx[np.argsort(-trk_lens[finite_idx], kind="stable")][:3]
        for slot_i, slot in enumerate(["max", "max2", "max3"]):
            for var in pandora_vector_vars:
                curr_event_processed_var_dic[f"pandora_{slot}_len_trk_{var}"] = (
                    curr_event_vector_var_dic[f"pandora_{var}"][longest[slot_i]] if slot_i < len(longest) else np.nan
                )

        for processed_var in curr_event_processed_var_dic.keys():
            processed_var_dic[processed_var].append(curr_event_processed_var_dic[processed_var])

    return pd.concat([df, pd.DataFrame(processed_var_dic)], axis=1)


def add_afro_1mu1p_sel(df):
    """Append the Afro 1mu1p columns: afro_1mu1p_sel (Pandora reference selection + the WC generic, FC and
    numu-score cuts; the z-expansion selection, which the STVs are filled for), afro_1mu1p_pandora_sel (the
    Pandora reference selection alone), and the truth columns."""
    missing_columns = [col for col in REQUIRED_RECO_SELECTION_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns needed for add_afro_1mu1p_sel: {missing_columns}")

    column_arrays = {col: df[col].to_numpy() for col in REQUIRED_RECO_SELECTION_COLUMNS}
    has_truth_columns = all(col in df.columns for col in REQUIRED_TRUE_1MU1P_COLUMNS)
    truth_column_arrays = (
        {col: df[col].to_numpy() for col in REQUIRED_TRUE_1MU1P_COLUMNS}
        if has_truth_columns else {}
    )

    n_events = len(df)
    pandora_selected = np.zeros(n_events, dtype=bool)
    passes_wc = np.asarray(passes_afro_1mu1p_wc_cuts(column_arrays), dtype=bool)
    true_1mu1p = np.zeros(n_events, dtype=np.int64)
    reco_muon_vectors = np.full((n_events, 3), np.nan)
    reco_proton_vectors = np.full((n_events, 3), np.nan)
    true_muon_vectors = np.full((n_events, 3), np.nan)
    true_proton_vectors = np.full((n_events, 3), np.nan)
    for event_idx in tqdm(range(n_events), desc="Adding one muon one proton selection", mininterval=10):
        event_data = {col: values[event_idx] for col, values in column_arrays.items()}
        passes_selection, muon_vector, proton_vector = evaluate_afro_1mu1p_reco_event(event_data, apply_wc_cuts=False)
        pandora_selected[event_idx] = passes_selection
        if passes_selection and passes_wc[event_idx]:
            reco_muon_vectors[event_idx] = muon_vector
            reco_proton_vectors[event_idx] = proton_vector
        if has_truth_columns:
            truth_event_data = {col: values[event_idx] for col, values in truth_column_arrays.items()}
            is_signal, muon_vector, proton_vector = evaluate_afro_true_1mu1p_kinematics(truth_event_data)
            if is_signal:
                true_1mu1p[event_idx] = 1
                true_muon_vectors[event_idx] = muon_vector
                true_proton_vectors[event_idx] = proton_vector

    selected = pandora_selected & passes_wc
    stv_columns = stv_columns_from_vectors(reco_muon_vectors, reco_proton_vectors, selected, STV_COLUMN_NAMES)
    stv_columns.update(stv_columns_from_vectors(true_muon_vectors, true_proton_vectors, true_1mu1p == 1, TRUE_STV_COLUMN_NAMES))

    if isinstance(df, pl.DataFrame):
        return df.with_columns(
            [pl.Series("afro_1mu1p_sel", selected), pl.Series("afro_1mu1p_pandora_sel", pandora_selected),
             pl.Series("afro_1mu1p_true", true_1mu1p)]
            + [pl.Series(column_name, values) for column_name, values in stv_columns.items()]
        )

    df["afro_1mu1p_sel"] = selected
    df["afro_1mu1p_pandora_sel"] = pandora_selected
    df["afro_1mu1p_true"] = true_1mu1p
    for column_name, values in stv_columns.items():
        df[column_name] = values
    return df


def do_glee_postprocessing(df):

    isolation_min_dist_trk_unassoc = df["glee_isolation_min_dist_trk_unassoc"].to_numpy()
    isolation_min_dist_trk_shr = df["glee_isolation_min_dist_trk_shr"].to_numpy()
    isolation_nearest_shr_hit_to_trk_time = df["glee_isolation_nearest_shr_hit_to_trk_time"].to_numpy()
    isolation_nearest_shr_hit_to_trk_wire = df["glee_isolation_nearest_shr_hit_to_trk_wire"].to_numpy()
    isolation_nearest_unassoc_hit_to_trk_time = df["glee_isolation_nearest_unassoc_hit_to_trk_time"].to_numpy()
    isolation_nearest_unassoc_hit_to_trk_wire = df["glee_isolation_nearest_unassoc_hit_to_trk_wire"].to_numpy()
    isolation_num_shr_hits_win_10cm_trk = df["glee_isolation_num_shr_hits_win_10cm_trk"].to_numpy()
    isolation_num_shr_hits_win_1cm_trk = df["glee_isolation_num_shr_hits_win_1cm_trk"].to_numpy()
    isolation_num_shr_hits_win_2cm_trk = df["glee_isolation_num_shr_hits_win_2cm_trk"].to_numpy()
    isolation_num_shr_hits_win_5cm_trk = df["glee_isolation_num_shr_hits_win_5cm_trk"].to_numpy()
    isolation_num_unassoc_hits_win_10cm_trk = df["glee_isolation_num_unassoc_hits_win_10cm_trk"].to_numpy()
    isolation_num_unassoc_hits_win_1cm_trk = df["glee_isolation_num_unassoc_hits_win_1cm_trk"].to_numpy()
    isolation_num_unassoc_hits_win_2cm_trk = df["glee_isolation_num_unassoc_hits_win_2cm_trk"].to_numpy()
    isolation_num_unassoc_hits_win_5cm_trk = df["glee_isolation_num_unassoc_hits_win_5cm_trk"].to_numpy()
    min_isolation_min_dist_trk_unassoc = []
    min_isolation_min_dist_trk_shr = []
    min_isolation_nearest_shr_hit_to_trk_time = []
    min_isolation_nearest_shr_hit_to_trk_wire = []
    min_isolation_nearest_unassoc_hit_to_trk_time = []
    min_isolation_nearest_unassoc_hit_to_trk_wire = []
    sum_isolation_num_shr_hits_win_10cm_trk = []
    sum_isolation_num_shr_hits_win_1cm_trk = []
    sum_isolation_num_shr_hits_win_2cm_trk = []
    sum_isolation_num_shr_hits_win_5cm_trk = []
    sum_isolation_num_unassoc_hits_win_10cm_trk = []
    sum_isolation_num_unassoc_hits_win_1cm_trk = []
    sum_isolation_num_unassoc_hits_win_2cm_trk = []
    sum_isolation_num_unassoc_hits_win_5cm_trk = []
    for event_i in tqdm(range(len(isolation_min_dist_trk_shr)), desc="Analyzing gLEE isolation variables", mininterval=10):
        min_dist = 1e9
        curr_min_isolation_min_dist_trk_unassoc = np.nan
        curr_min_isolation_min_dist_trk_shr = np.nan
        curr_min_isolation_nearest_shr_hit_to_trk_time = np.nan
        curr_min_isolation_nearest_shr_hit_to_trk_wire = np.nan
        curr_min_isolation_nearest_unassoc_hit_to_trk_time = np.nan
        curr_min_isolation_nearest_unassoc_hit_to_trk_wire = np.nan
        curr_sum_isolation_num_shr_hits_win_10cm_trk = np.nan
        curr_sum_isolation_num_shr_hits_win_1cm_trk = np.nan
        curr_sum_isolation_num_shr_hits_win_2cm_trk = np.nan
        curr_sum_isolation_num_shr_hits_win_5cm_trk = np.nan
        curr_sum_isolation_num_unassoc_hits_win_10cm_trk = np.nan
        curr_sum_isolation_num_unassoc_hits_win_1cm_trk = np.nan
        curr_sum_isolation_num_unassoc_hits_win_2cm_trk = np.nan
        curr_sum_isolation_num_unassoc_hits_win_5cm_trk = np.nan
        # ensuring we have a non-empty list of unassoc hits that we can loop over
        temp_list = isolation_min_dist_trk_unassoc[event_i]
        if not (isinstance(temp_list, (float, np.floating)) or not hasattr(temp_list, '__len__') or len(temp_list) == 0): 
            # looping over all unassoc hits
            for unassoc_hit_j in range(len(temp_list)):
                # saving values for the closest unassoc hit to the track; planes without unassociated
                # hits carry the -999 default, which would otherwise always win the minimum
                if 0 <= isolation_min_dist_trk_unassoc[event_i][unassoc_hit_j] < min_dist:
                    min_dist = isolation_min_dist_trk_unassoc[event_i][unassoc_hit_j]
                    curr_min_isolation_min_dist_trk_unassoc = isolation_min_dist_trk_unassoc[event_i][unassoc_hit_j]
                    curr_min_isolation_min_dist_trk_shr = isolation_min_dist_trk_shr[event_i][unassoc_hit_j]
                    curr_min_isolation_nearest_shr_hit_to_trk_time = isolation_nearest_shr_hit_to_trk_time[event_i][unassoc_hit_j]
                    curr_min_isolation_nearest_shr_hit_to_trk_wire = isolation_nearest_shr_hit_to_trk_wire[event_i][unassoc_hit_j]
                    curr_min_isolation_nearest_unassoc_hit_to_trk_time = isolation_nearest_unassoc_hit_to_trk_time[event_i][unassoc_hit_j]
                    curr_min_isolation_nearest_unassoc_hit_to_trk_wire = isolation_nearest_unassoc_hit_to_trk_wire[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_shr_hits_win_10cm_trk = isolation_num_shr_hits_win_10cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_shr_hits_win_1cm_trk = isolation_num_shr_hits_win_1cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_shr_hits_win_2cm_trk = isolation_num_shr_hits_win_2cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_shr_hits_win_5cm_trk = isolation_num_shr_hits_win_5cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_unassoc_hits_win_10cm_trk = isolation_num_unassoc_hits_win_10cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_unassoc_hits_win_1cm_trk = isolation_num_unassoc_hits_win_1cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_unassoc_hits_win_2cm_trk = isolation_num_unassoc_hits_win_2cm_trk[event_i][unassoc_hit_j]
                    curr_sum_isolation_num_unassoc_hits_win_5cm_trk = isolation_num_unassoc_hits_win_5cm_trk[event_i][unassoc_hit_j]
        min_isolation_min_dist_trk_unassoc.append(curr_min_isolation_min_dist_trk_unassoc)
        min_isolation_min_dist_trk_shr.append(curr_min_isolation_min_dist_trk_shr)
        min_isolation_nearest_shr_hit_to_trk_time.append(curr_min_isolation_nearest_shr_hit_to_trk_time)
        min_isolation_nearest_shr_hit_to_trk_wire.append(curr_min_isolation_nearest_shr_hit_to_trk_wire)
        min_isolation_nearest_unassoc_hit_to_trk_time.append(curr_min_isolation_nearest_unassoc_hit_to_trk_time)
        min_isolation_nearest_unassoc_hit_to_trk_wire.append(curr_min_isolation_nearest_unassoc_hit_to_trk_wire)
        sum_isolation_num_shr_hits_win_10cm_trk.append(curr_sum_isolation_num_shr_hits_win_10cm_trk)
        sum_isolation_num_shr_hits_win_1cm_trk.append(curr_sum_isolation_num_shr_hits_win_1cm_trk)
        sum_isolation_num_shr_hits_win_2cm_trk.append(curr_sum_isolation_num_shr_hits_win_2cm_trk)
        sum_isolation_num_shr_hits_win_5cm_trk.append(curr_sum_isolation_num_shr_hits_win_5cm_trk)
        sum_isolation_num_unassoc_hits_win_10cm_trk.append(curr_sum_isolation_num_unassoc_hits_win_10cm_trk)
        sum_isolation_num_unassoc_hits_win_1cm_trk.append(curr_sum_isolation_num_unassoc_hits_win_1cm_trk)
        sum_isolation_num_unassoc_hits_win_2cm_trk.append(curr_sum_isolation_num_unassoc_hits_win_2cm_trk)
        sum_isolation_num_unassoc_hits_win_5cm_trk.append(curr_sum_isolation_num_unassoc_hits_win_5cm_trk)
    glee_isolation_df = pd.DataFrame({
        "glee_dist_ranked_isolation_min_dist_trk_unassoc": min_isolation_min_dist_trk_unassoc,
        "glee_dist_ranked_isolation_min_dist_trk_shr": min_isolation_min_dist_trk_shr,
        "glee_dist_ranked_isolation_nearest_shr_hit_to_trk_time": min_isolation_nearest_shr_hit_to_trk_time,
        "glee_dist_ranked_isolation_nearest_shr_hit_to_trk_wire": min_isolation_nearest_shr_hit_to_trk_wire,
        "glee_dist_ranked_isolation_nearest_unassoc_hit_to_trk_time": min_isolation_nearest_unassoc_hit_to_trk_time,
        "glee_dist_ranked_isolation_nearest_unassoc_hit_to_trk_wire": min_isolation_nearest_unassoc_hit_to_trk_wire,
        "glee_dist_ranked_isolation_num_shr_hits_win_10cm_trk": sum_isolation_num_shr_hits_win_10cm_trk,
        "glee_dist_ranked_isolation_num_shr_hits_win_1cm_trk": sum_isolation_num_shr_hits_win_1cm_trk,
        "glee_dist_ranked_isolation_num_shr_hits_win_2cm_trk": sum_isolation_num_shr_hits_win_2cm_trk,
        "glee_dist_ranked_isolation_num_shr_hits_win_5cm_trk": sum_isolation_num_shr_hits_win_5cm_trk,
        "glee_dist_ranked_isolation_num_unassoc_hits_win_10cm_trk": sum_isolation_num_unassoc_hits_win_10cm_trk,
        "glee_dist_ranked_isolation_num_unassoc_hits_win_1cm_trk": sum_isolation_num_unassoc_hits_win_1cm_trk,
        "glee_dist_ranked_isolation_num_unassoc_hits_win_2cm_trk": sum_isolation_num_unassoc_hits_win_2cm_trk,
        "glee_dist_ranked_isolation_num_unassoc_hits_win_5cm_trk": sum_isolation_num_unassoc_hits_win_5cm_trk,
    }, index=df.index)

    trackstub_candidate_in_nu_slice = df["glee_trackstub_candidate_in_nu_slice"].to_numpy()
    trackstub_candidate_num_hits = df["glee_trackstub_candidate_num_hits"].to_numpy()
    trackstub_candidate_num_wires = df["glee_trackstub_candidate_num_wires"].to_numpy()
    trackstub_candidate_num_ticks = df["glee_trackstub_candidate_num_ticks"].to_numpy()
    trackstub_candidate_plane = df["glee_trackstub_candidate_plane"].to_numpy()
    trackstub_candidate_PCA = df["glee_trackstub_candidate_PCA"].to_numpy()
    trackstub_candidate_mean_ADC = df["glee_trackstub_candidate_mean_ADC"].to_numpy()
    trackstub_candidate_ADC_RMS = df["glee_trackstub_candidate_ADC_RMS"].to_numpy()
    trackstub_candidate_min_dist = df["glee_trackstub_candidate_min_dist"].to_numpy()
    trackstub_candidate_min_impact_parameter_to_shower = df["glee_trackstub_candidate_min_impact_parameter_to_shower"].to_numpy()
    trackstub_candidate_min_conversion_dist_to_shower_start = df["glee_trackstub_candidate_min_conversion_dist_to_shower_start"].to_numpy()
    trackstub_candidate_min_ioc_to_shower_start = df["glee_trackstub_candidate_min_ioc_to_shower_start"].to_numpy()
    trackstub_candidate_ioc_based_length = df["glee_trackstub_candidate_ioc_based_length"].to_numpy()
    trackstub_candidate_wire_tick_based_length = df["glee_trackstub_candidate_wire_tick_based_length"].to_numpy()
    trackstub_candidate_mean_ADC_first_half = df["glee_trackstub_candidate_mean_ADC_first_half"].to_numpy()
    trackstub_candidate_mean_ADC_second_half = df["glee_trackstub_candidate_mean_ADC_second_half"].to_numpy()
    trackstub_candidate_mean_ADC_first_to_second_ratio = df["glee_trackstub_candidate_mean_ADC_first_to_second_ratio"].to_numpy()
    trackstub_candidate_track_angle_wrt_shower_direction = df["glee_trackstub_candidate_track_angle_wrt_shower_direction"].to_numpy()
    trackstub_candidate_linear_fit_chi2 = df["glee_trackstub_candidate_linear_fit_chi2"].to_numpy()
    trackstub_candidate_energy = df["glee_trackstub_candidate_energy"].to_numpy()

    dist_ranked_trackstub_candidate_in_nu_slice = []
    dist_ranked_trackstub_candidate_num_hits = []
    dist_ranked_trackstub_candidate_num_wires = []
    dist_ranked_trackstub_candidate_num_ticks = []
    dist_ranked_trackstub_candidate_plane = []
    dist_ranked_trackstub_candidate_PCA = []
    dist_ranked_trackstub_candidate_mean_ADC = []
    dist_ranked_trackstub_candidate_ADC_RMS = []
    dist_ranked_trackstub_candidate_min_dist = []
    dist_ranked_trackstub_candidate_min_impact_parameter_to_shower = []
    dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = []
    dist_ranked_trackstub_candidate_min_ioc_to_shower_start = []
    dist_ranked_trackstub_candidate_ioc_based_length = []
    dist_ranked_trackstub_candidate_wire_tick_based_length = []
    dist_ranked_trackstub_candidate_mean_ADC_first_half = []
    dist_ranked_trackstub_candidate_mean_ADC_second_half = []
    dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = []
    dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction = []
    dist_ranked_trackstub_candidate_linear_fit_chi2 = []
    dist_ranked_trackstub_candidate_energy = []
    energy_ranked_trackstub_candidate_in_nu_slice = []
    energy_ranked_trackstub_candidate_num_hits = []
    energy_ranked_trackstub_candidate_num_wires = []
    energy_ranked_trackstub_candidate_num_ticks = []
    energy_ranked_trackstub_candidate_plane = []
    energy_ranked_trackstub_candidate_PCA = []
    energy_ranked_trackstub_candidate_mean_ADC = []
    energy_ranked_trackstub_candidate_ADC_RMS = []
    energy_ranked_trackstub_candidate_min_dist = []
    energy_ranked_trackstub_candidate_min_impact_parameter_to_shower = []
    energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = []
    energy_ranked_trackstub_candidate_min_ioc_to_shower_start = []
    energy_ranked_trackstub_candidate_ioc_based_length = []
    energy_ranked_trackstub_candidate_wire_tick_based_length = []
    energy_ranked_trackstub_candidate_mean_ADC_first_half = []
    energy_ranked_trackstub_candidate_mean_ADC_second_half = []
    energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = []
    energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction = []
    energy_ranked_trackstub_candidate_linear_fit_chi2 = []
    energy_ranked_trackstub_candidate_energy = []
    conv_ranked_trackstub_candidate_in_nu_slice = []
    conv_ranked_trackstub_candidate_num_hits = []
    conv_ranked_trackstub_candidate_num_wires = []
    conv_ranked_trackstub_candidate_num_ticks = []
    conv_ranked_trackstub_candidate_plane = []
    conv_ranked_trackstub_candidate_PCA = []
    conv_ranked_trackstub_candidate_mean_ADC = []
    conv_ranked_trackstub_candidate_ADC_RMS = []
    conv_ranked_trackstub_candidate_min_dist = []
    conv_ranked_trackstub_candidate_min_impact_parameter_to_shower = []
    conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = []
    conv_ranked_trackstub_candidate_min_ioc_to_shower_start = []
    conv_ranked_trackstub_candidate_ioc_based_length = []
    conv_ranked_trackstub_candidate_wire_tick_based_length = []
    conv_ranked_trackstub_candidate_mean_ADC_first_half = []
    conv_ranked_trackstub_candidate_mean_ADC_second_half = []
    conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = []
    conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction = []
    conv_ranked_trackstub_candidate_linear_fit_chi2 = []
    conv_ranked_trackstub_candidate_energy = []
    impact_param_ranked_trackstub_candidate_in_nu_slice = []
    impact_param_ranked_trackstub_candidate_num_hits = []
    impact_param_ranked_trackstub_candidate_num_wires = []
    impact_param_ranked_trackstub_candidate_num_ticks = []
    impact_param_ranked_trackstub_candidate_plane = []
    impact_param_ranked_trackstub_candidate_PCA = []
    impact_param_ranked_trackstub_candidate_mean_ADC = []
    impact_param_ranked_trackstub_candidate_ADC_RMS = []
    impact_param_ranked_trackstub_candidate_min_dist = []
    impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower = []
    impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = []
    impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start = []
    impact_param_ranked_trackstub_candidate_ioc_based_length = []
    impact_param_ranked_trackstub_candidate_wire_tick_based_length = []
    impact_param_ranked_trackstub_candidate_mean_ADC_first_half = []
    impact_param_ranked_trackstub_candidate_mean_ADC_second_half = []
    impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = []
    impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction = []
    impact_param_ranked_trackstub_candidate_linear_fit_chi2 = []
    impact_param_ranked_trackstub_candidate_energy = []
    for event_i in tqdm(range(len(trackstub_candidate_in_nu_slice)), desc="Analyzing gLEE trackstub variables", mininterval=10):
        min_dist = 1e9
        max_energy = 0
        min_conv = 1e9
        min_impact_param = 1e9
        curr_dist_ranked_trackstub_candidate_in_nu_slice = np.nan
        curr_dist_ranked_trackstub_candidate_num_hits = np.nan
        curr_dist_ranked_trackstub_candidate_num_wires = np.nan
        curr_dist_ranked_trackstub_candidate_num_ticks = np.nan
        curr_dist_ranked_trackstub_candidate_plane = np.nan
        curr_dist_ranked_trackstub_candidate_PCA = np.nan
        curr_dist_ranked_trackstub_candidate_mean_ADC = np.nan
        curr_dist_ranked_trackstub_candidate_ADC_RMS = np.nan
        curr_dist_ranked_trackstub_candidate_min_dist = np.nan
        curr_dist_ranked_trackstub_candidate_min_impact_parameter_to_shower = np.nan
        curr_dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = np.nan
        curr_dist_ranked_trackstub_candidate_min_ioc_to_shower_start = np.nan
        curr_dist_ranked_trackstub_candidate_ioc_based_length = np.nan
        curr_dist_ranked_trackstub_candidate_wire_tick_based_length = np.nan
        curr_dist_ranked_trackstub_candidate_mean_ADC_first_half = np.nan
        curr_dist_ranked_trackstub_candidate_mean_ADC_second_half = np.nan
        curr_dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = np.nan
        curr_dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction = np.nan
        curr_dist_ranked_trackstub_candidate_linear_fit_chi2 = np.nan
        curr_dist_ranked_trackstub_candidate_energy = np.nan
        curr_energy_ranked_trackstub_candidate_in_nu_slice = np.nan
        curr_energy_ranked_trackstub_candidate_num_hits = np.nan
        curr_energy_ranked_trackstub_candidate_num_wires = np.nan
        curr_energy_ranked_trackstub_candidate_num_ticks = np.nan
        curr_energy_ranked_trackstub_candidate_plane = np.nan
        curr_energy_ranked_trackstub_candidate_PCA = np.nan
        curr_energy_ranked_trackstub_candidate_mean_ADC = np.nan
        curr_energy_ranked_trackstub_candidate_ADC_RMS = np.nan
        curr_energy_ranked_trackstub_candidate_min_dist = np.nan
        curr_energy_ranked_trackstub_candidate_min_impact_parameter_to_shower = np.nan
        curr_energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = np.nan
        curr_energy_ranked_trackstub_candidate_min_ioc_to_shower_start = np.nan
        curr_energy_ranked_trackstub_candidate_ioc_based_length = np.nan
        curr_energy_ranked_trackstub_candidate_wire_tick_based_length = np.nan
        curr_energy_ranked_trackstub_candidate_mean_ADC_first_half = np.nan
        curr_energy_ranked_trackstub_candidate_mean_ADC_second_half = np.nan
        curr_energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = np.nan
        curr_energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction = np.nan
        curr_energy_ranked_trackstub_candidate_linear_fit_chi2 = np.nan
        curr_energy_ranked_trackstub_candidate_energy = np.nan
        curr_conv_ranked_trackstub_candidate_in_nu_slice = np.nan
        curr_conv_ranked_trackstub_candidate_num_hits = np.nan
        curr_conv_ranked_trackstub_candidate_num_wires = np.nan
        curr_conv_ranked_trackstub_candidate_num_ticks = np.nan
        curr_conv_ranked_trackstub_candidate_plane = np.nan
        curr_conv_ranked_trackstub_candidate_PCA = np.nan
        curr_conv_ranked_trackstub_candidate_mean_ADC = np.nan
        curr_conv_ranked_trackstub_candidate_ADC_RMS = np.nan
        curr_conv_ranked_trackstub_candidate_min_dist = np.nan
        curr_conv_ranked_trackstub_candidate_min_impact_parameter_to_shower = np.nan
        curr_conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = np.nan
        curr_conv_ranked_trackstub_candidate_min_ioc_to_shower_start = np.nan
        curr_conv_ranked_trackstub_candidate_ioc_based_length = np.nan
        curr_conv_ranked_trackstub_candidate_wire_tick_based_length = np.nan
        curr_conv_ranked_trackstub_candidate_mean_ADC_first_half = np.nan
        curr_conv_ranked_trackstub_candidate_mean_ADC_second_half = np.nan
        curr_conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = np.nan
        curr_conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction = np.nan
        curr_conv_ranked_trackstub_candidate_linear_fit_chi2 = np.nan
        curr_conv_ranked_trackstub_candidate_energy = np.nan
        curr_impact_param_ranked_trackstub_candidate_in_nu_slice = np.nan
        curr_impact_param_ranked_trackstub_candidate_num_hits = np.nan
        curr_impact_param_ranked_trackstub_candidate_num_wires = np.nan
        curr_impact_param_ranked_trackstub_candidate_num_ticks = np.nan
        curr_impact_param_ranked_trackstub_candidate_plane = np.nan
        curr_impact_param_ranked_trackstub_candidate_PCA = np.nan
        curr_impact_param_ranked_trackstub_candidate_mean_ADC = np.nan
        curr_impact_param_ranked_trackstub_candidate_ADC_RMS = np.nan
        curr_impact_param_ranked_trackstub_candidate_min_dist = np.nan
        curr_impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower = np.nan
        curr_impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = np.nan
        curr_impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start = np.nan
        curr_impact_param_ranked_trackstub_candidate_ioc_based_length = np.nan
        curr_impact_param_ranked_trackstub_candidate_wire_tick_based_length = np.nan
        curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_half = np.nan
        curr_impact_param_ranked_trackstub_candidate_mean_ADC_second_half = np.nan
        curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = np.nan
        curr_impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction = np.nan
        curr_impact_param_ranked_trackstub_candidate_linear_fit_chi2 = np.nan
        curr_impact_param_ranked_trackstub_candidate_energy = np.nan
        # ensuring we have a non-empty list of unassoc hits that we can loop over
        temp_list = trackstub_candidate_in_nu_slice[event_i]
        if not (isinstance(temp_list, (float, np.floating)) or not hasattr(temp_list, '__len__') or len(temp_list) == 0): 
            # looping over all unassoc hits
            for unassoc_hit_j in range(len(temp_list)):
                # saving values for the closest candidate
                if trackstub_candidate_min_dist[event_i][unassoc_hit_j] < min_dist:
                    min_dist = trackstub_candidate_min_dist[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_in_nu_slice = trackstub_candidate_in_nu_slice[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_num_hits = trackstub_candidate_num_hits[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_num_wires = trackstub_candidate_num_wires[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_num_ticks = trackstub_candidate_num_ticks[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_plane = trackstub_candidate_plane[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_PCA = trackstub_candidate_PCA[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_mean_ADC = trackstub_candidate_mean_ADC[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_ADC_RMS = trackstub_candidate_ADC_RMS[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_min_dist = trackstub_candidate_min_dist[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_min_impact_parameter_to_shower = trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_min_ioc_to_shower_start = trackstub_candidate_min_ioc_to_shower_start[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_ioc_based_length = trackstub_candidate_ioc_based_length[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_wire_tick_based_length = trackstub_candidate_wire_tick_based_length[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_mean_ADC_first_half = trackstub_candidate_mean_ADC_first_half[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_mean_ADC_second_half = trackstub_candidate_mean_ADC_second_half[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = trackstub_candidate_mean_ADC_first_to_second_ratio[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction = trackstub_candidate_track_angle_wrt_shower_direction[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_linear_fit_chi2 = trackstub_candidate_linear_fit_chi2[event_i][unassoc_hit_j]
                    curr_dist_ranked_trackstub_candidate_energy = trackstub_candidate_energy[event_i][unassoc_hit_j]
                # saving values for the highest energy candidate
                if trackstub_candidate_energy[event_i][unassoc_hit_j] > max_energy:
                    max_energy = trackstub_candidate_energy[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_in_nu_slice = trackstub_candidate_in_nu_slice[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_num_hits = trackstub_candidate_num_hits[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_num_wires = trackstub_candidate_num_wires[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_num_ticks = trackstub_candidate_num_ticks[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_plane = trackstub_candidate_plane[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_PCA = trackstub_candidate_PCA[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_mean_ADC = trackstub_candidate_mean_ADC[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_ADC_RMS = trackstub_candidate_ADC_RMS[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_min_dist = trackstub_candidate_min_dist[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_min_impact_parameter_to_shower = trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_min_ioc_to_shower_start = trackstub_candidate_min_ioc_to_shower_start[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_ioc_based_length = trackstub_candidate_ioc_based_length[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_wire_tick_based_length = trackstub_candidate_wire_tick_based_length[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_mean_ADC_first_half = trackstub_candidate_mean_ADC_first_half[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_mean_ADC_second_half = trackstub_candidate_mean_ADC_second_half[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = trackstub_candidate_mean_ADC_first_to_second_ratio[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction = trackstub_candidate_track_angle_wrt_shower_direction[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_linear_fit_chi2 = trackstub_candidate_linear_fit_chi2[event_i][unassoc_hit_j]
                    curr_energy_ranked_trackstub_candidate_energy = trackstub_candidate_energy[event_i][unassoc_hit_j]
                # saving values for the min conversion distance candidate
                if trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j] < min_conv:
                    min_conv = trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_in_nu_slice = trackstub_candidate_in_nu_slice[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_num_hits = trackstub_candidate_num_hits[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_num_wires = trackstub_candidate_num_wires[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_num_ticks = trackstub_candidate_num_ticks[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_plane = trackstub_candidate_plane[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_PCA = trackstub_candidate_PCA[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_mean_ADC = trackstub_candidate_mean_ADC[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_ADC_RMS = trackstub_candidate_ADC_RMS[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_min_dist = trackstub_candidate_min_dist[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_min_impact_parameter_to_shower = trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_min_ioc_to_shower_start = trackstub_candidate_min_ioc_to_shower_start[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_ioc_based_length = trackstub_candidate_ioc_based_length[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_wire_tick_based_length = trackstub_candidate_wire_tick_based_length[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_mean_ADC_first_half = trackstub_candidate_mean_ADC_first_half[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_mean_ADC_second_half = trackstub_candidate_mean_ADC_second_half[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = trackstub_candidate_mean_ADC_first_to_second_ratio[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction = trackstub_candidate_track_angle_wrt_shower_direction[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_linear_fit_chi2 = trackstub_candidate_linear_fit_chi2[event_i][unassoc_hit_j]
                    curr_conv_ranked_trackstub_candidate_energy = trackstub_candidate_energy[event_i][unassoc_hit_j]
                # saving values for the min impact parameter candidate
                if trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j] < min_impact_param:
                    min_impact_param = trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_in_nu_slice = trackstub_candidate_in_nu_slice[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_num_hits = trackstub_candidate_num_hits[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_num_wires = trackstub_candidate_num_wires[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_num_ticks = trackstub_candidate_num_ticks[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_plane = trackstub_candidate_plane[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_PCA = trackstub_candidate_PCA[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_mean_ADC = trackstub_candidate_mean_ADC[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_ADC_RMS = trackstub_candidate_ADC_RMS[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_min_dist = trackstub_candidate_min_dist[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower = trackstub_candidate_min_impact_parameter_to_shower[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start = trackstub_candidate_min_conversion_dist_to_shower_start[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start = trackstub_candidate_min_ioc_to_shower_start[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_ioc_based_length = trackstub_candidate_ioc_based_length[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_wire_tick_based_length = trackstub_candidate_wire_tick_based_length[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_half = trackstub_candidate_mean_ADC_first_half[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_mean_ADC_second_half = trackstub_candidate_mean_ADC_second_half[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio = trackstub_candidate_mean_ADC_first_to_second_ratio[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction = trackstub_candidate_track_angle_wrt_shower_direction[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_linear_fit_chi2 = trackstub_candidate_linear_fit_chi2[event_i][unassoc_hit_j]
                    curr_impact_param_ranked_trackstub_candidate_energy = trackstub_candidate_energy[event_i][unassoc_hit_j]

        dist_ranked_trackstub_candidate_in_nu_slice.append(curr_dist_ranked_trackstub_candidate_in_nu_slice)
        dist_ranked_trackstub_candidate_num_hits.append(curr_dist_ranked_trackstub_candidate_num_hits)
        dist_ranked_trackstub_candidate_num_wires.append(curr_dist_ranked_trackstub_candidate_num_wires)
        dist_ranked_trackstub_candidate_num_ticks.append(curr_dist_ranked_trackstub_candidate_num_ticks)
        dist_ranked_trackstub_candidate_plane.append(curr_dist_ranked_trackstub_candidate_plane)
        dist_ranked_trackstub_candidate_PCA.append(curr_dist_ranked_trackstub_candidate_PCA)
        dist_ranked_trackstub_candidate_mean_ADC.append(curr_dist_ranked_trackstub_candidate_mean_ADC)
        dist_ranked_trackstub_candidate_ADC_RMS.append(curr_dist_ranked_trackstub_candidate_ADC_RMS)
        dist_ranked_trackstub_candidate_min_dist.append(curr_dist_ranked_trackstub_candidate_min_dist)
        dist_ranked_trackstub_candidate_min_impact_parameter_to_shower.append(curr_dist_ranked_trackstub_candidate_min_impact_parameter_to_shower)
        dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start.append(curr_dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start)
        dist_ranked_trackstub_candidate_min_ioc_to_shower_start.append(curr_dist_ranked_trackstub_candidate_min_ioc_to_shower_start)
        dist_ranked_trackstub_candidate_ioc_based_length.append(curr_dist_ranked_trackstub_candidate_ioc_based_length)
        dist_ranked_trackstub_candidate_wire_tick_based_length.append(curr_dist_ranked_trackstub_candidate_wire_tick_based_length)
        dist_ranked_trackstub_candidate_mean_ADC_first_half.append(curr_dist_ranked_trackstub_candidate_mean_ADC_first_half)
        dist_ranked_trackstub_candidate_mean_ADC_second_half.append(curr_dist_ranked_trackstub_candidate_mean_ADC_second_half)
        dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio.append(curr_dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio)
        dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction.append(curr_dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction)
        dist_ranked_trackstub_candidate_linear_fit_chi2.append(curr_dist_ranked_trackstub_candidate_linear_fit_chi2)
        dist_ranked_trackstub_candidate_energy.append(curr_dist_ranked_trackstub_candidate_energy)
        energy_ranked_trackstub_candidate_in_nu_slice.append(curr_energy_ranked_trackstub_candidate_in_nu_slice)
        energy_ranked_trackstub_candidate_num_hits.append(curr_energy_ranked_trackstub_candidate_num_hits)
        energy_ranked_trackstub_candidate_num_wires.append(curr_energy_ranked_trackstub_candidate_num_wires)
        energy_ranked_trackstub_candidate_num_ticks.append(curr_energy_ranked_trackstub_candidate_num_ticks)
        energy_ranked_trackstub_candidate_plane.append(curr_energy_ranked_trackstub_candidate_plane)
        energy_ranked_trackstub_candidate_PCA.append(curr_energy_ranked_trackstub_candidate_PCA)
        energy_ranked_trackstub_candidate_mean_ADC.append(curr_energy_ranked_trackstub_candidate_mean_ADC)
        energy_ranked_trackstub_candidate_ADC_RMS.append(curr_energy_ranked_trackstub_candidate_ADC_RMS)
        energy_ranked_trackstub_candidate_min_dist.append(curr_energy_ranked_trackstub_candidate_min_dist)
        energy_ranked_trackstub_candidate_min_impact_parameter_to_shower.append(curr_energy_ranked_trackstub_candidate_min_impact_parameter_to_shower)
        energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start.append(curr_energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start)
        energy_ranked_trackstub_candidate_min_ioc_to_shower_start.append(curr_energy_ranked_trackstub_candidate_min_ioc_to_shower_start)
        energy_ranked_trackstub_candidate_ioc_based_length.append(curr_energy_ranked_trackstub_candidate_ioc_based_length)
        energy_ranked_trackstub_candidate_wire_tick_based_length.append(curr_energy_ranked_trackstub_candidate_wire_tick_based_length)
        energy_ranked_trackstub_candidate_mean_ADC_first_half.append(curr_energy_ranked_trackstub_candidate_mean_ADC_first_half)
        energy_ranked_trackstub_candidate_mean_ADC_second_half.append(curr_energy_ranked_trackstub_candidate_mean_ADC_second_half)
        energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio.append(curr_energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio)
        energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction.append(curr_energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction)
        energy_ranked_trackstub_candidate_linear_fit_chi2.append(curr_energy_ranked_trackstub_candidate_linear_fit_chi2)
        energy_ranked_trackstub_candidate_energy.append(curr_energy_ranked_trackstub_candidate_energy)
        conv_ranked_trackstub_candidate_in_nu_slice.append(curr_conv_ranked_trackstub_candidate_in_nu_slice)
        conv_ranked_trackstub_candidate_num_hits.append(curr_conv_ranked_trackstub_candidate_num_hits)
        conv_ranked_trackstub_candidate_num_wires.append(curr_conv_ranked_trackstub_candidate_num_wires)
        conv_ranked_trackstub_candidate_num_ticks.append(curr_conv_ranked_trackstub_candidate_num_ticks)
        conv_ranked_trackstub_candidate_plane.append(curr_conv_ranked_trackstub_candidate_plane)
        conv_ranked_trackstub_candidate_PCA.append(curr_conv_ranked_trackstub_candidate_PCA)
        conv_ranked_trackstub_candidate_mean_ADC.append(curr_conv_ranked_trackstub_candidate_mean_ADC)
        conv_ranked_trackstub_candidate_ADC_RMS.append(curr_conv_ranked_trackstub_candidate_ADC_RMS)
        conv_ranked_trackstub_candidate_min_dist.append(curr_conv_ranked_trackstub_candidate_min_dist)
        conv_ranked_trackstub_candidate_min_impact_parameter_to_shower.append(curr_conv_ranked_trackstub_candidate_min_impact_parameter_to_shower)
        conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start.append(curr_conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start)
        conv_ranked_trackstub_candidate_min_ioc_to_shower_start.append(curr_conv_ranked_trackstub_candidate_min_ioc_to_shower_start)
        conv_ranked_trackstub_candidate_ioc_based_length.append(curr_conv_ranked_trackstub_candidate_ioc_based_length)
        conv_ranked_trackstub_candidate_wire_tick_based_length.append(curr_conv_ranked_trackstub_candidate_wire_tick_based_length)
        conv_ranked_trackstub_candidate_mean_ADC_first_half.append(curr_conv_ranked_trackstub_candidate_mean_ADC_first_half)
        conv_ranked_trackstub_candidate_mean_ADC_second_half.append(curr_conv_ranked_trackstub_candidate_mean_ADC_second_half)
        conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio.append(curr_conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio)
        conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction.append(curr_conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction)
        conv_ranked_trackstub_candidate_linear_fit_chi2.append(curr_conv_ranked_trackstub_candidate_linear_fit_chi2)
        conv_ranked_trackstub_candidate_energy.append(curr_conv_ranked_trackstub_candidate_energy)
        impact_param_ranked_trackstub_candidate_in_nu_slice.append(curr_impact_param_ranked_trackstub_candidate_in_nu_slice)
        impact_param_ranked_trackstub_candidate_num_hits.append(curr_impact_param_ranked_trackstub_candidate_num_hits)
        impact_param_ranked_trackstub_candidate_num_wires.append(curr_impact_param_ranked_trackstub_candidate_num_wires)
        impact_param_ranked_trackstub_candidate_num_ticks.append(curr_impact_param_ranked_trackstub_candidate_num_ticks)
        impact_param_ranked_trackstub_candidate_plane.append(curr_impact_param_ranked_trackstub_candidate_plane)
        impact_param_ranked_trackstub_candidate_PCA.append(curr_impact_param_ranked_trackstub_candidate_PCA)
        impact_param_ranked_trackstub_candidate_mean_ADC.append(curr_impact_param_ranked_trackstub_candidate_mean_ADC)
        impact_param_ranked_trackstub_candidate_ADC_RMS.append(curr_impact_param_ranked_trackstub_candidate_ADC_RMS)
        impact_param_ranked_trackstub_candidate_min_dist.append(curr_impact_param_ranked_trackstub_candidate_min_dist)
        impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower.append(curr_impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower)
        impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start.append(curr_impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start)
        impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start.append(curr_impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start)
        impact_param_ranked_trackstub_candidate_ioc_based_length.append(curr_impact_param_ranked_trackstub_candidate_ioc_based_length)
        impact_param_ranked_trackstub_candidate_wire_tick_based_length.append(curr_impact_param_ranked_trackstub_candidate_wire_tick_based_length)
        impact_param_ranked_trackstub_candidate_mean_ADC_first_half.append(curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_half)
        impact_param_ranked_trackstub_candidate_mean_ADC_second_half.append(curr_impact_param_ranked_trackstub_candidate_mean_ADC_second_half)
        impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio.append(curr_impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio)
        impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction.append(curr_impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction)
        impact_param_ranked_trackstub_candidate_linear_fit_chi2.append(curr_impact_param_ranked_trackstub_candidate_linear_fit_chi2)
        impact_param_ranked_trackstub_candidate_energy.append(curr_impact_param_ranked_trackstub_candidate_energy)

    glee_trackstub_candidate_df = pd.DataFrame({
        "glee_dist_ranked_trackstub_candidate_in_nu_slice": dist_ranked_trackstub_candidate_in_nu_slice,
        "glee_dist_ranked_trackstub_candidate_num_hits": dist_ranked_trackstub_candidate_num_hits,
        "glee_dist_ranked_trackstub_candidate_num_wires": dist_ranked_trackstub_candidate_num_wires,
        "glee_dist_ranked_trackstub_candidate_num_ticks": dist_ranked_trackstub_candidate_num_ticks,
        "glee_dist_ranked_trackstub_candidate_plane": dist_ranked_trackstub_candidate_plane,
        "glee_dist_ranked_trackstub_candidate_PCA": dist_ranked_trackstub_candidate_PCA,
        "glee_dist_ranked_trackstub_candidate_mean_ADC": dist_ranked_trackstub_candidate_mean_ADC,
        "glee_dist_ranked_trackstub_candidate_ADC_RMS": dist_ranked_trackstub_candidate_ADC_RMS,
        "glee_dist_ranked_trackstub_candidate_min_dist": dist_ranked_trackstub_candidate_min_dist,
        "glee_dist_ranked_trackstub_candidate_min_impact_parameter_to_shower": dist_ranked_trackstub_candidate_min_impact_parameter_to_shower,
        "glee_dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start": dist_ranked_trackstub_candidate_min_conversion_dist_to_shower_start,
        "glee_dist_ranked_trackstub_candidate_min_ioc_to_shower_start": dist_ranked_trackstub_candidate_min_ioc_to_shower_start,
        "glee_dist_ranked_trackstub_candidate_ioc_based_length": dist_ranked_trackstub_candidate_ioc_based_length,
        "glee_dist_ranked_trackstub_candidate_wire_tick_based_length": dist_ranked_trackstub_candidate_wire_tick_based_length,
        "glee_dist_ranked_trackstub_candidate_mean_ADC_first_half": dist_ranked_trackstub_candidate_mean_ADC_first_half,
        "glee_dist_ranked_trackstub_candidate_mean_ADC_second_half": dist_ranked_trackstub_candidate_mean_ADC_second_half,
        "glee_dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio": dist_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio,
        "glee_dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction": dist_ranked_trackstub_candidate_track_angle_wrt_shower_direction,
        "glee_dist_ranked_trackstub_candidate_linear_fit_chi2": dist_ranked_trackstub_candidate_linear_fit_chi2,
        "glee_dist_ranked_trackstub_candidate_energy": dist_ranked_trackstub_candidate_energy,
        "glee_energy_ranked_trackstub_candidate_in_nu_slice": energy_ranked_trackstub_candidate_in_nu_slice,
        "glee_energy_ranked_trackstub_candidate_num_hits": energy_ranked_trackstub_candidate_num_hits,
        "glee_energy_ranked_trackstub_candidate_num_wires": energy_ranked_trackstub_candidate_num_wires,
        "glee_energy_ranked_trackstub_candidate_num_ticks": energy_ranked_trackstub_candidate_num_ticks,
        "glee_energy_ranked_trackstub_candidate_plane": energy_ranked_trackstub_candidate_plane,
        "glee_energy_ranked_trackstub_candidate_PCA": energy_ranked_trackstub_candidate_PCA,
        "glee_energy_ranked_trackstub_candidate_mean_ADC": energy_ranked_trackstub_candidate_mean_ADC,
        "glee_energy_ranked_trackstub_candidate_ADC_RMS": energy_ranked_trackstub_candidate_ADC_RMS,
        "glee_energy_ranked_trackstub_candidate_min_dist": energy_ranked_trackstub_candidate_min_dist,
        "glee_energy_ranked_trackstub_candidate_min_impact_parameter_to_shower": energy_ranked_trackstub_candidate_min_impact_parameter_to_shower,
        "glee_energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start": energy_ranked_trackstub_candidate_min_conversion_dist_to_shower_start,
        "glee_energy_ranked_trackstub_candidate_min_ioc_to_shower_start": energy_ranked_trackstub_candidate_min_ioc_to_shower_start,
        "glee_energy_ranked_trackstub_candidate_ioc_based_length": energy_ranked_trackstub_candidate_ioc_based_length,
        "glee_energy_ranked_trackstub_candidate_wire_tick_based_length": energy_ranked_trackstub_candidate_wire_tick_based_length,
        "glee_energy_ranked_trackstub_candidate_mean_ADC_first_half": energy_ranked_trackstub_candidate_mean_ADC_first_half,
        "glee_energy_ranked_trackstub_candidate_mean_ADC_second_half": energy_ranked_trackstub_candidate_mean_ADC_second_half,
        "glee_energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio": energy_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio,
        "glee_energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction": energy_ranked_trackstub_candidate_track_angle_wrt_shower_direction,
        "glee_energy_ranked_trackstub_candidate_linear_fit_chi2": energy_ranked_trackstub_candidate_linear_fit_chi2,
        "glee_energy_ranked_trackstub_candidate_energy": energy_ranked_trackstub_candidate_energy,
        "glee_conv_ranked_trackstub_candidate_in_nu_slice": conv_ranked_trackstub_candidate_in_nu_slice,
        "glee_conv_ranked_trackstub_candidate_num_hits": conv_ranked_trackstub_candidate_num_hits,
        "glee_conv_ranked_trackstub_candidate_num_wires": conv_ranked_trackstub_candidate_num_wires,
        "glee_conv_ranked_trackstub_candidate_num_ticks": conv_ranked_trackstub_candidate_num_ticks,
        "glee_conv_ranked_trackstub_candidate_plane": conv_ranked_trackstub_candidate_plane,
        "glee_conv_ranked_trackstub_candidate_PCA": conv_ranked_trackstub_candidate_PCA,
        "glee_conv_ranked_trackstub_candidate_mean_ADC": conv_ranked_trackstub_candidate_mean_ADC,
        "glee_conv_ranked_trackstub_candidate_ADC_RMS": conv_ranked_trackstub_candidate_ADC_RMS,
        "glee_conv_ranked_trackstub_candidate_min_dist": conv_ranked_trackstub_candidate_min_dist,
        "glee_conv_ranked_trackstub_candidate_min_impact_parameter_to_shower": conv_ranked_trackstub_candidate_min_impact_parameter_to_shower,
        "glee_conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start": conv_ranked_trackstub_candidate_min_conversion_dist_to_shower_start,
        "glee_conv_ranked_trackstub_candidate_min_ioc_to_shower_start": conv_ranked_trackstub_candidate_min_ioc_to_shower_start,
        "glee_conv_ranked_trackstub_candidate_ioc_based_length": conv_ranked_trackstub_candidate_ioc_based_length,
        "glee_conv_ranked_trackstub_candidate_wire_tick_based_length": conv_ranked_trackstub_candidate_wire_tick_based_length,
        "glee_conv_ranked_trackstub_candidate_mean_ADC_first_half": conv_ranked_trackstub_candidate_mean_ADC_first_half,
        "glee_conv_ranked_trackstub_candidate_mean_ADC_second_half": conv_ranked_trackstub_candidate_mean_ADC_second_half,
        "glee_conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio": conv_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio,
        "glee_conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction": conv_ranked_trackstub_candidate_track_angle_wrt_shower_direction,
        "glee_conv_ranked_trackstub_candidate_linear_fit_chi2": conv_ranked_trackstub_candidate_linear_fit_chi2,
        "glee_conv_ranked_trackstub_candidate_energy": conv_ranked_trackstub_candidate_energy,
        "glee_impact_param_ranked_trackstub_candidate_in_nu_slice": impact_param_ranked_trackstub_candidate_in_nu_slice,
        "glee_impact_param_ranked_trackstub_candidate_num_hits": impact_param_ranked_trackstub_candidate_num_hits,
        "glee_impact_param_ranked_trackstub_candidate_num_wires": impact_param_ranked_trackstub_candidate_num_wires,
        "glee_impact_param_ranked_trackstub_candidate_num_ticks": impact_param_ranked_trackstub_candidate_num_ticks,
        "glee_impact_param_ranked_trackstub_candidate_plane": impact_param_ranked_trackstub_candidate_plane,
        "glee_impact_param_ranked_trackstub_candidate_PCA": impact_param_ranked_trackstub_candidate_PCA,
        "glee_impact_param_ranked_trackstub_candidate_mean_ADC": impact_param_ranked_trackstub_candidate_mean_ADC,
        "glee_impact_param_ranked_trackstub_candidate_ADC_RMS": impact_param_ranked_trackstub_candidate_ADC_RMS,
        "glee_impact_param_ranked_trackstub_candidate_min_dist": impact_param_ranked_trackstub_candidate_min_dist,
        "glee_impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower": impact_param_ranked_trackstub_candidate_min_impact_parameter_to_shower,
        "glee_impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start": impact_param_ranked_trackstub_candidate_min_conversion_dist_to_shower_start,
        "glee_impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start": impact_param_ranked_trackstub_candidate_min_ioc_to_shower_start,
        "glee_impact_param_ranked_trackstub_candidate_ioc_based_length": impact_param_ranked_trackstub_candidate_ioc_based_length,
        "glee_impact_param_ranked_trackstub_candidate_wire_tick_based_length": impact_param_ranked_trackstub_candidate_wire_tick_based_length,
        "glee_impact_param_ranked_trackstub_candidate_mean_ADC_first_half": impact_param_ranked_trackstub_candidate_mean_ADC_first_half,
        "glee_impact_param_ranked_trackstub_candidate_mean_ADC_second_half": impact_param_ranked_trackstub_candidate_mean_ADC_second_half,
        "glee_impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio": impact_param_ranked_trackstub_candidate_mean_ADC_first_to_second_ratio,
        "glee_impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction": impact_param_ranked_trackstub_candidate_track_angle_wrt_shower_direction,
        "glee_impact_param_ranked_trackstub_candidate_linear_fit_chi2": impact_param_ranked_trackstub_candidate_linear_fit_chi2,
        "glee_impact_param_ranked_trackstub_candidate_energy": impact_param_ranked_trackstub_candidate_energy,
    }, index=df.index)

    df = pd.concat([df, glee_isolation_df, glee_trackstub_candidate_df], axis=1)

    return df


def do_lantern_postprocessing(df):

    # References of variables that the LANTERN team has found useful:
    # LANTERN 1e selection reco variables, from https://github.com/NuTufts/lantern_ana/blob/main/studies/nue_cc_inclusive/plot_mmr_nue_selection_vars_run4b.py
    """
    vars = [('eventweight_weight',200,0,10,'event weight',0), # don't include event weight as a training variable
            ('recoElectron_emax_econfidence', 40, 0, 20,'electron confidence score',0),
            ('recoElectron_emax_primary_score',40,0,1.0,'primary score',0),
            ('recoElectron_emax_fromneutral_score',40,0,1.0,'from neutral parent score',0),
            ('recoElectron_emax_fromcharged_score',40,0,1.0,'from charged parent score',0),
            ('recoElectron_emax_el_normedscore',40,0,1.0,'electron-like score (normalized)',0),
            ('recoMuonTrack_nMuTracks',20,0,20,'num of muon-like tracks',0),
            ('recoMuonTrack_max_muscore',50,-20,0.5,'max mu-like score',0),
            ('vertex_properties_score',60,0.4,1.0,'keypoint score',0),
            ('vertex_properties_cosmicfrac',50,0,1.01,'fraction of cosmic pixel near vertex',0),
            ('visible_energy',15,0,3000,'visible energy; MeV',0)
    """
    # LANTERN 1g selection reco variables, from https://github.com/NuTufts/lantern_ana/blob/main/studies/1gXp_nc/plot_1gX_vars.py
    """
    selection_cut = "vertex_properties_found==1"
    selection_cut += " && nphotons==1"
    selection_cut += " && nProtons==0"
    selection_cut += " && nPions==0"
    selection_cut += " && nElectrons==0"
    selection_cut += " && nMuons==0"
    selection_cut += " && TMath::IsNaN(vertex_properties_score)==0"
    """

    # see function here: https://github.com/NuTufts/lantern_ana/blob/94f31b83e8a170230ca7b948c701671ab3099bbd/lantern_ana/utils/get_primary_electron_candidates.py
    # this code is similar, but adds information about up to two electrons and two photons, and extra pi0-relevant information for the two photon case, and counts all particles

    max_shower_RecoEs = []

    max_electron_shower_RecoEs = []
    max_electron_shower_PhScores = []
    max_electron_shower_ElScores = []
    max_electron_shower_MuScores = []
    max_electron_shower_PiScores = []
    max_electron_shower_PrScores = []
    max_electron_shower_el_normedscores = []
    max_electron_shower_ph_normedscores = []
    max_electron_shower_electron_confidences = []
    max_electron_shower_PrimaryScores = []
    max_electron_shower_FromNeutralScores = []
    max_electron_shower_FromChargedScores = []
    max_electron_shower_CosThetas = []
    max_electron_shower_CosThetaYs = []
    max_electron_shower_DistToVtxs = []

    second_max_electron_shower_RecoEs = []
    second_max_electron_shower_PhScores = []
    second_max_electron_shower_ElScores = []
    second_max_electron_shower_MuScores = []
    second_max_electron_shower_PiScores = []
    second_max_electron_shower_PrScores = []
    second_max_electron_shower_el_normedscores = []
    second_max_electron_shower_ph_normedscores = []
    second_max_electron_shower_electron_confidences = []
    second_max_electron_shower_PrimaryScores = []
    second_max_electron_shower_FromNeutralScores = []
    second_max_electron_shower_FromChargedScores = []
    second_max_electron_shower_CosThetas = []
    second_max_electron_shower_CosThetaYs = []
    second_max_electron_shower_DistToVtxs = []
    
    max_photon_shower_RecoEs = []
    max_photon_shower_PhScores = []
    max_photon_shower_ElScores = []
    max_photon_shower_MuScores = []
    max_photon_shower_PiScores = []
    max_photon_shower_PrScores = []
    max_photon_shower_el_normedscores = []
    max_photon_shower_ph_normedscores = []
    max_photon_shower_electron_confidences = []
    max_photon_shower_PrimaryScores = []
    max_photon_shower_FromNeutralScores = []
    max_photon_shower_FromChargedScores = []
    max_photon_shower_CosThetas = []
    max_photon_shower_CosThetaYs = []
    max_photon_shower_DistToVtxs = []

    second_max_photon_shower_RecoEs = []
    second_max_photon_shower_PhScores = []
    second_max_photon_shower_ElScores = []
    second_max_photon_shower_MuScores = []
    second_max_photon_shower_PiScores = []
    second_max_photon_shower_PrScores = []
    second_max_photon_shower_el_normedscores = []
    second_max_photon_shower_ph_normedscores = []
    second_max_photon_shower_electron_confidences = []
    second_max_photon_shower_PrimaryScores = []
    second_max_photon_shower_FromNeutralScores = []
    second_max_photon_shower_FromChargedScores = []
    second_max_photon_shower_CosThetas = []
    second_max_photon_shower_CosThetaYs = []
    second_max_photon_shower_DistToVtxs = []

    max_nonprimary_shower_RecoEs = []
    max_nonprimary_shower_PhScores = []
    max_nonprimary_shower_ElScores = []
    max_nonprimary_shower_MuScores = []
    max_nonprimary_shower_PiScores = []
    max_nonprimary_shower_PrScores = []
    max_nonprimary_shower_electron_confidences = []
    max_nonprimary_shower_ph_normedscores = []
    max_nonprimary_shower_el_normedscores = []
    max_nonprimary_shower_PrimaryScores = []
    max_nonprimary_shower_FromNeutralScores = []
    max_nonprimary_shower_FromChargedScores = []
    max_nonprimary_shower_CosThetas = []
    max_nonprimary_shower_CosThetaYs = []
    max_nonprimary_shower_DistToVtxs = []
    second_max_nonprimary_shower_RecoEs = []
    second_max_nonprimary_shower_PhScores = []
    second_max_nonprimary_shower_ElScores = []
    second_max_nonprimary_shower_MuScores = []
    second_max_nonprimary_shower_PiScores = []
    second_max_nonprimary_shower_PrScores = []
    second_max_nonprimary_shower_electron_confidences = []
    second_max_nonprimary_shower_ph_normedscores = []
    second_max_nonprimary_shower_el_normedscores = []
    second_max_nonprimary_shower_PrimaryScores = []
    second_max_nonprimary_shower_FromNeutralScores = []
    second_max_nonprimary_shower_FromChargedScores = []
    second_max_nonprimary_shower_CosThetas = []
    second_max_nonprimary_shower_CosThetaYs = []
    second_max_nonprimary_shower_DistToVtxs = []
    
    diphoton_opening_angles = []
    diphoton_energies = []
    diphoton_costhetas = []
    diphoton_masses = []

    prim_shower_photon_nums = []
    prim_shower_electron_nums = []
    prim_shower_muon_nums = []
    prim_shower_charged_pion_nums = []
    prim_shower_proton_nums = []

    nShowers = df["lantern_nShowers"].to_numpy()
    showerIsSecondary = df["lantern_showerIsSecondary"].to_numpy()
    showerPID = df["lantern_showerPID"].to_numpy()
    showerPhScore = df["lantern_showerPhScore"].to_numpy()
    showerElScore = df["lantern_showerElScore"].to_numpy()
    showerMuScore = df["lantern_showerMuScore"].to_numpy()
    showerPiScore = df["lantern_showerPiScore"].to_numpy()
    showerPrScore = df["lantern_showerPrScore"].to_numpy()
    shower_charge = df["lantern_showerCharge"].to_numpy()
    showerRecoE = df["lantern_showerRecoE"].to_numpy()
    showerPurity = df["lantern_showerPurity"].to_numpy()
    showerComp = df["lantern_showerComp"].to_numpy()
    showerPrimaryScore = df["lantern_showerPrimaryScore"].to_numpy()
    showerFromNeutralScore = df["lantern_showerFromNeutralScore"].to_numpy()
    showerFromChargedScore = df["lantern_showerFromChargedScore"].to_numpy()
    showerCosTheta = df["lantern_showerCosTheta"].to_numpy()
    showerCosThetaY = df["lantern_showerCosThetaY"].to_numpy()
    showerDistToVtx = df["lantern_showerDistToVtx"].to_numpy()
    showerStartDirX = df["lantern_showerStartDirX"].to_numpy()
    showerStartDirY = df["lantern_showerStartDirY"].to_numpy()
    showerStartDirZ = df["lantern_showerStartDirZ"].to_numpy()
    for event_i in tqdm(range(len(df)), desc="Analyzing LANTERN showers", mininterval=10):
        curr_nShowers_val = nShowers[event_i]
        if np.isnan(curr_nShowers_val):
            curr_nShowers = 0
        else:
            curr_nShowers = int(curr_nShowers_val)
        curr_showerIsSecondary = showerIsSecondary[event_i]
        curr_showerPID = showerPID[event_i]
        curr_showerPhScore = showerPhScore[event_i]
        curr_showerElScore = showerElScore[event_i]
        curr_showerMuScore = showerMuScore[event_i]
        curr_showerPiScore = showerPiScore[event_i]
        curr_showerPrScore = showerPrScore[event_i]
        curr_showerRecoE = showerRecoE[event_i]
        curr_shower_charge = shower_charge[event_i]
        curr_showerPurity = showerPurity[event_i]
        curr_showerComp = showerComp[event_i]
        curr_showerPrimaryScore = showerPrimaryScore[event_i]
        curr_showerFromNeutralScore = showerFromNeutralScore[event_i]
        curr_showerFromChargedScore = showerFromChargedScore[event_i]
        curr_showerCosTheta = showerCosTheta[event_i]
        curr_showerCosThetaY = showerCosThetaY[event_i]
        curr_showerDistToVtx = showerDistToVtx[event_i]
        curr_showerStartDirX = showerStartDirX[event_i]
        curr_showerStartDirY = showerStartDirY[event_i]
        curr_showerStartDirZ = showerStartDirZ[event_i]

        max_shower_RecoE = 0

        max_photon_shower_RecoE = 0.
        max_photon_shower_PhScore = np.nan
        max_photon_shower_ElScore = np.nan
        max_photon_shower_MuScore = np.nan
        max_photon_shower_PiScore = np.nan
        max_photon_shower_PrScore = np.nan
        max_photon_shower_electron_confidence = np.nan
        max_photon_shower_ph_normedscore = np.nan
        max_photon_shower_el_normedscore = np.nan
        max_photon_shower_PrimaryScore = np.nan
        max_photon_shower_FromNeutralScore = np.nan
        max_photon_shower_FromChargedScore = np.nan
        max_photon_shower_CosTheta = np.nan
        max_photon_shower_CosThetaY = np.nan
        max_photon_shower_DistToVtx = np.nan
        max_photon_shower_StartDirX = np.nan
        max_photon_shower_StartDirY = np.nan
        max_photon_shower_StartDirZ = np.nan
        second_max_photon_shower_RecoE = -1e-6
        second_max_photon_shower_PhScore = np.nan
        second_max_photon_shower_ElScore = np.nan
        second_max_photon_shower_MuScore = np.nan
        second_max_photon_shower_PiScore = np.nan
        second_max_photon_shower_PrScore = np.nan
        second_max_photon_shower_electron_confidence = np.nan
        second_max_photon_shower_ph_normedscore = np.nan
        second_max_photon_shower_el_normedscore = np.nan
        second_max_photon_shower_PrimaryScore = np.nan
        second_max_photon_shower_FromNeutralScore = np.nan
        second_max_photon_shower_FromChargedScore = np.nan
        second_max_photon_shower_CosTheta = np.nan
        second_max_photon_shower_CosThetaY = np.nan
        second_max_photon_shower_DistToVtx = np.nan
        second_max_photon_shower_StartDirX = np.nan
        second_max_photon_shower_StartDirY = np.nan
        second_max_photon_shower_StartDirZ = np.nan

        max_electron_shower_RecoE = 0.
        max_electron_shower_PhScore = np.nan
        max_electron_shower_ElScore = np.nan
        max_electron_shower_MuScore = np.nan
        max_electron_shower_PiScore = np.nan
        max_electron_shower_PrScore = np.nan
        max_electron_shower_electron_confidence = np.nan
        max_electron_shower_ph_normedscore = np.nan
        max_electron_shower_el_normedscore = np.nan
        max_electron_shower_PrimaryScore = np.nan
        max_electron_shower_FromNeutralScore = np.nan
        max_electron_shower_FromChargedScore = np.nan
        max_electron_shower_CosTheta = np.nan
        max_electron_shower_CosThetaY = np.nan
        max_electron_shower_DistToVtx = np.nan
        second_max_electron_shower_RecoE = -1e-6
        second_max_electron_shower_PhScore = np.nan
        second_max_electron_shower_ElScore = np.nan
        second_max_electron_shower_MuScore = np.nan
        second_max_electron_shower_PiScore = np.nan
        second_max_electron_shower_PrScore = np.nan
        second_max_electron_shower_electron_confidence = np.nan
        second_max_electron_shower_ph_normedscore = np.nan
        second_max_electron_shower_el_normedscore = np.nan
        second_max_electron_shower_PrimaryScore = np.nan
        second_max_electron_shower_FromNeutralScore = np.nan
        second_max_electron_shower_FromChargedScore = np.nan
        second_max_electron_shower_CosTheta = np.nan
        second_max_electron_shower_CosThetaY = np.nan
        second_max_electron_shower_DistToVtx = np.nan

        max_nonprimary_shower_RecoE = 0.
        max_nonprimary_shower_PhScore = np.nan
        max_nonprimary_shower_ElScore = np.nan
        max_nonprimary_shower_MuScore = np.nan
        max_nonprimary_shower_PiScore = np.nan
        max_nonprimary_shower_PrScore = np.nan
        max_nonprimary_shower_electron_confidence = np.nan
        max_nonprimary_shower_ph_normedscore = np.nan
        max_nonprimary_shower_el_normedscore = np.nan
        max_nonprimary_shower_PrimaryScore = np.nan
        max_nonprimary_shower_FromNeutralScore = np.nan
        max_nonprimary_shower_FromChargedScore = np.nan
        max_nonprimary_shower_CosTheta = np.nan
        max_nonprimary_shower_CosThetaY = np.nan
        max_nonprimary_shower_DistToVtx = np.nan
        second_max_nonprimary_shower_RecoE = -1e-6
        second_max_nonprimary_shower_PhScore = np.nan
        second_max_nonprimary_shower_ElScore = np.nan
        second_max_nonprimary_shower_MuScore = np.nan
        second_max_nonprimary_shower_PiScore = np.nan
        second_max_nonprimary_shower_PrScore = np.nan
        second_max_nonprimary_shower_electron_confidence = np.nan
        second_max_nonprimary_shower_ph_normedscore = np.nan
        second_max_nonprimary_shower_el_normedscore = np.nan
        second_max_nonprimary_shower_PrimaryScore = np.nan
        second_max_nonprimary_shower_FromNeutralScore = np.nan
        second_max_nonprimary_shower_FromChargedScore = np.nan
        second_max_nonprimary_shower_CosTheta = np.nan
        second_max_nonprimary_shower_CosThetaY = np.nan
        second_max_nonprimary_shower_DistToVtx = np.nan

        diphoton_opening_angle = np.nan
        diphoton_energy = np.nan
        diphoton_costheta = np.nan
        diphoton_mass = np.nan

        curr_num_photons = 0
        curr_num_electrons = 0
        curr_num_muons = 0
        curr_num_charged_pions = 0
        curr_num_protons = 0

        for shower_i in range(curr_nShowers):

            min_charge, min_completeness, min_purity = 0, 0, 0
            if curr_shower_charge[shower_i] < min_charge or curr_showerComp[shower_i] < min_completeness or curr_showerPurity[shower_i] < min_purity:
                continue

            is_electron = curr_showerElScore[shower_i] > curr_showerPhScore[shower_i]
            electron_confidence = curr_showerElScore[shower_i] - (curr_showerPhScore[shower_i] + curr_showerPiScore[shower_i]) / 2
            el_normedscore = np.exp(curr_showerElScore[shower_i]) / (np.exp(curr_showerPhScore[shower_i])
                                                                   + np.exp(curr_showerElScore[shower_i])
                                                                   + np.exp(curr_showerMuScore[shower_i])
                                                                   + np.exp(curr_showerPiScore[shower_i])
                                                                   + np.exp(curr_showerPrScore[shower_i]))
            ph_normedscore = np.exp(curr_showerPhScore[shower_i]) / (np.exp(curr_showerElScore[shower_i])
                                                                   + np.exp(curr_showerPhScore[shower_i])
                                                                   + np.exp(curr_showerMuScore[shower_i])
                                                                   + np.exp(curr_showerPiScore[shower_i])
                                                                   + np.exp(curr_showerPrScore[shower_i]))

            if curr_showerIsSecondary[shower_i] != 0: # predicted secondary shower, so we're not using for most variables, but are filling some
                if curr_showerRecoE[shower_i] > max_nonprimary_shower_RecoE: # new largest nonprimary shower
                    second_max_nonprimary_shower_RecoE = max_nonprimary_shower_RecoE
                    second_max_nonprimary_shower_PhScore = max_nonprimary_shower_PhScore
                    second_max_nonprimary_shower_ElScore = max_nonprimary_shower_ElScore
                    second_max_nonprimary_shower_MuScore = max_nonprimary_shower_MuScore
                    second_max_nonprimary_shower_PiScore = max_nonprimary_shower_PiScore
                    second_max_nonprimary_shower_PrScore = max_nonprimary_shower_PrScore
                    second_max_nonprimary_shower_electron_confidence = max_nonprimary_shower_electron_confidence
                    second_max_nonprimary_shower_ph_normedscore = max_nonprimary_shower_ph_normedscore
                    second_max_nonprimary_shower_el_normedscore = max_nonprimary_shower_el_normedscore
                    second_max_nonprimary_shower_PrimaryScore = max_nonprimary_shower_PrimaryScore
                    second_max_nonprimary_shower_FromNeutralScore = max_nonprimary_shower_FromNeutralScore
                    second_max_nonprimary_shower_FromChargedScore = max_nonprimary_shower_FromChargedScore
                    second_max_nonprimary_shower_CosTheta = max_nonprimary_shower_CosTheta
                    second_max_nonprimary_shower_CosThetaY = max_nonprimary_shower_CosThetaY
                    second_max_nonprimary_shower_DistToVtx = max_nonprimary_shower_DistToVtx
                    max_nonprimary_shower_RecoE = curr_showerRecoE[shower_i]
                    max_nonprimary_shower_PhScore = curr_showerPhScore[shower_i]
                    max_nonprimary_shower_ElScore = curr_showerElScore[shower_i]
                    max_nonprimary_shower_MuScore = curr_showerMuScore[shower_i]
                    max_nonprimary_shower_PiScore = curr_showerPiScore[shower_i]
                    max_nonprimary_shower_PrScore = curr_showerPrScore[shower_i]
                    max_nonprimary_shower_electron_confidence = electron_confidence
                    max_nonprimary_shower_ph_normedscore = ph_normedscore
                    max_nonprimary_shower_el_normedscore = el_normedscore
                    max_nonprimary_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    max_nonprimary_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    max_nonprimary_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    max_nonprimary_shower_CosTheta = curr_showerCosTheta[shower_i]
                    max_nonprimary_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    max_nonprimary_shower_DistToVtx = curr_showerDistToVtx[shower_i]
                elif curr_showerRecoE[shower_i] > second_max_nonprimary_shower_RecoE: # new second largest nonprimary shower
                    second_max_nonprimary_shower_RecoE = curr_showerRecoE[shower_i]
                    second_max_nonprimary_shower_PhScore = curr_showerPhScore[shower_i]
                    second_max_nonprimary_shower_ElScore = curr_showerElScore[shower_i]
                    second_max_nonprimary_shower_MuScore = curr_showerMuScore[shower_i]
                    second_max_nonprimary_shower_PiScore = curr_showerPiScore[shower_i]
                    second_max_nonprimary_shower_PrScore = curr_showerPrScore[shower_i]
                    second_max_nonprimary_shower_electron_confidence = electron_confidence
                    second_max_nonprimary_shower_ph_normedscore = ph_normedscore
                    second_max_nonprimary_shower_el_normedscore = el_normedscore
                    second_max_nonprimary_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    second_max_nonprimary_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    second_max_nonprimary_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    second_max_nonprimary_shower_CosTheta = curr_showerCosTheta[shower_i]
                    second_max_nonprimary_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    second_max_nonprimary_shower_DistToVtx = curr_showerDistToVtx[shower_i]
                continue # secondary showers only fill the nonprimary variables above, not the primary-shower ones below

            if curr_showerPID[shower_i] == 22:
                curr_num_photons += 1
            elif curr_showerPID[shower_i] == 11:
                curr_num_electrons += 1
            elif curr_showerPID[shower_i] == 13:
                curr_num_muons += 1
            elif curr_showerPID[shower_i] == 211:
                curr_num_charged_pions += 1
            elif curr_showerPID[shower_i] == 2212:
                curr_num_protons += 1
            else:
                assert False, "Invalid shower PID"
            
            if curr_showerRecoE[shower_i] > max_shower_RecoE:
                max_shower_RecoE = curr_showerRecoE[shower_i]

            if is_electron:
                if curr_showerRecoE[shower_i] > max_electron_shower_RecoE: # new largest electron shower

                    second_max_electron_shower_RecoE = max_electron_shower_RecoE
                    second_max_electron_shower_PhScore = max_electron_shower_PhScore
                    second_max_electron_shower_ElScore = max_electron_shower_ElScore
                    second_max_electron_shower_MuScore = max_electron_shower_MuScore
                    second_max_electron_shower_PiScore = max_electron_shower_PiScore
                    second_max_electron_shower_PrScore = max_electron_shower_PrScore
                    second_max_electron_shower_ph_normedscore = max_electron_shower_ph_normedscore
                    second_max_electron_shower_el_normedscore = max_electron_shower_el_normedscore
                    second_max_electron_shower_electron_confidence = max_electron_shower_electron_confidence
                    second_max_electron_shower_PrimaryScore = max_electron_shower_PrimaryScore
                    second_max_electron_shower_FromNeutralScore = max_electron_shower_FromNeutralScore
                    second_max_electron_shower_FromChargedScore = max_electron_shower_FromChargedScore
                    second_max_electron_shower_CosTheta = max_electron_shower_CosTheta
                    second_max_electron_shower_CosThetaY = max_electron_shower_CosThetaY
                    second_max_electron_shower_DistToVtx = max_electron_shower_DistToVtx
                    max_electron_shower_RecoE = curr_showerRecoE[shower_i]
                    max_electron_shower_PhScore = curr_showerPhScore[shower_i]
                    max_electron_shower_ElScore = curr_showerElScore[shower_i]
                    max_electron_shower_MuScore = curr_showerMuScore[shower_i]
                    max_electron_shower_PiScore = curr_showerPiScore[shower_i]
                    max_electron_shower_PrScore = curr_showerPrScore[shower_i]
                    max_electron_shower_ph_normedscore = ph_normedscore
                    max_electron_shower_el_normedscore = el_normedscore
                    max_electron_shower_electron_confidence = electron_confidence
                    max_electron_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    max_electron_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    max_electron_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    max_electron_shower_CosTheta = curr_showerCosTheta[shower_i]
                    max_electron_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    max_electron_shower_DistToVtx = curr_showerDistToVtx[shower_i]
                elif curr_showerRecoE[shower_i] > second_max_electron_shower_RecoE: # new second largest electron shower
                    second_max_electron_shower_RecoE = curr_showerRecoE[shower_i]
                    second_max_electron_shower_PhScore = curr_showerPhScore[shower_i]
                    second_max_electron_shower_ElScore = curr_showerElScore[shower_i]
                    second_max_electron_shower_MuScore = curr_showerMuScore[shower_i]
                    second_max_electron_shower_PiScore = curr_showerPiScore[shower_i]
                    second_max_electron_shower_PrScore = curr_showerPrScore[shower_i]
                    second_max_electron_shower_ph_normedscore = ph_normedscore
                    second_max_electron_shower_el_normedscore = el_normedscore
                    second_max_electron_shower_electron_confidence = electron_confidence
                    second_max_electron_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    second_max_electron_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    second_max_electron_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    second_max_electron_shower_CosTheta = curr_showerCosTheta[shower_i]
                    second_max_electron_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    second_max_electron_shower_DistToVtx = curr_showerDistToVtx[shower_i]

            else: # photon shower
                if curr_showerRecoE[shower_i] > max_photon_shower_RecoE: # new largest photon shower
                    second_max_photon_shower_RecoE = max_photon_shower_RecoE
                    second_max_photon_shower_PhScore = max_photon_shower_PhScore
                    second_max_photon_shower_ElScore = max_photon_shower_ElScore
                    second_max_photon_shower_MuScore = max_photon_shower_MuScore
                    second_max_photon_shower_PiScore = max_photon_shower_PiScore
                    second_max_photon_shower_PrScore = max_photon_shower_PrScore
                    second_max_photon_shower_ph_normedscore = max_photon_shower_ph_normedscore
                    second_max_photon_shower_el_normedscore = max_photon_shower_el_normedscore
                    second_max_photon_shower_electron_confidence = max_photon_shower_electron_confidence
                    second_max_photon_shower_PrimaryScore = max_photon_shower_PrimaryScore
                    second_max_photon_shower_FromNeutralScore = max_photon_shower_FromNeutralScore
                    second_max_photon_shower_FromChargedScore = max_photon_shower_FromChargedScore
                    second_max_photon_shower_CosTheta = max_photon_shower_CosTheta
                    second_max_photon_shower_CosThetaY = max_photon_shower_CosThetaY
                    second_max_photon_shower_DistToVtx = max_photon_shower_DistToVtx
                    second_max_photon_shower_StartDirX = max_photon_shower_StartDirX
                    second_max_photon_shower_StartDirY = max_photon_shower_StartDirY
                    second_max_photon_shower_StartDirZ = max_photon_shower_StartDirZ

                    max_photon_shower_RecoE = curr_showerRecoE[shower_i]
                    max_photon_shower_PhScore = curr_showerPhScore[shower_i]
                    max_photon_shower_ElScore = curr_showerElScore[shower_i]
                    max_photon_shower_MuScore = curr_showerMuScore[shower_i]
                    max_photon_shower_PiScore = curr_showerPiScore[shower_i]
                    max_photon_shower_PrScore = curr_showerPrScore[shower_i]
                    max_photon_shower_ph_normedscore = ph_normedscore
                    max_photon_shower_el_normedscore = el_normedscore
                    max_photon_shower_electron_confidence = electron_confidence
                    max_photon_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    max_photon_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    max_photon_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    max_photon_shower_CosTheta = curr_showerCosTheta[shower_i]
                    max_photon_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    max_photon_shower_DistToVtx = curr_showerDistToVtx[shower_i]
                    max_photon_shower_StartDirX = curr_showerStartDirX[shower_i]
                    max_photon_shower_StartDirY = curr_showerStartDirY[shower_i]
                    max_photon_shower_StartDirZ = curr_showerStartDirZ[shower_i]

                elif curr_showerRecoE[shower_i] > second_max_photon_shower_RecoE: # new second largest photon shower
                    second_max_photon_shower_RecoE = curr_showerRecoE[shower_i]
                    second_max_photon_shower_PhScore = curr_showerPhScore[shower_i]
                    second_max_photon_shower_ElScore = curr_showerElScore[shower_i]
                    second_max_photon_shower_MuScore = curr_showerMuScore[shower_i]
                    second_max_photon_shower_PiScore = curr_showerPiScore[shower_i]
                    second_max_photon_shower_PrScore = curr_showerPrScore[shower_i]
                    second_max_photon_shower_ph_normedscore = ph_normedscore
                    second_max_photon_shower_el_normedscore = el_normedscore
                    second_max_photon_shower_electron_confidence = electron_confidence
                    second_max_photon_shower_PrimaryScore = curr_showerPrimaryScore[shower_i]
                    second_max_photon_shower_FromNeutralScore = curr_showerFromNeutralScore[shower_i]
                    second_max_photon_shower_FromChargedScore = curr_showerFromChargedScore[shower_i]
                    second_max_photon_shower_CosTheta = curr_showerCosTheta[shower_i]
                    second_max_photon_shower_CosThetaY = curr_showerCosThetaY[shower_i]
                    second_max_photon_shower_DistToVtx = curr_showerDistToVtx[shower_i]
                    second_max_photon_shower_StartDirX = curr_showerStartDirX[shower_i]
                    second_max_photon_shower_StartDirY = curr_showerStartDirY[shower_i]
                    second_max_photon_shower_StartDirZ = curr_showerStartDirZ[shower_i]

        if max_photon_shower_RecoE > 0 and second_max_photon_shower_RecoE > 0: # LANTERN sees two photons

            photon_1_energy = max_photon_shower_RecoE
            photon_2_energy = second_max_photon_shower_RecoE

            photon_1_dir = np.array([max_photon_shower_StartDirX, max_photon_shower_StartDirY, max_photon_shower_StartDirZ])
            photon_2_dir = np.array([second_max_photon_shower_StartDirX, second_max_photon_shower_StartDirY, second_max_photon_shower_StartDirZ])
            photon_1_dir = photon_1_dir / np.linalg.norm(photon_1_dir)
            photon_2_dir = photon_2_dir / np.linalg.norm(photon_2_dir)

            diphoton_energy = photon_1_energy + photon_2_energy
            diphoton_momentum = photon_1_energy * photon_1_dir + photon_2_energy * photon_2_dir

            dot_product = np.dot(photon_1_dir, photon_2_dir)
            dot_product = np.clip(dot_product, -1.0, 1.0) # accounting for floating point errors near 1 or -1
            diphoton_opening_angle = np.arccos(dot_product) * 180 / np.pi
            diphoton_momentum_mag = np.linalg.norm(diphoton_momentum)
            diphoton_costheta = diphoton_momentum[2] / diphoton_momentum_mag if diphoton_momentum_mag > 0 else np.nan
            diphoton_mass_squared = diphoton_energy**2 - diphoton_momentum[0]**2 - diphoton_momentum[1]**2 - diphoton_momentum[2]**2
            diphoton_mass_squared = np.clip(diphoton_mass_squared, 0.0, None) # accounting for floating point errors near 0
            diphoton_mass = np.sqrt(diphoton_mass_squared)

        max_shower_RecoEs.append(max_shower_RecoE)
        max_electron_shower_RecoEs.append(max_electron_shower_RecoE)
        max_electron_shower_PhScores.append(max_electron_shower_PhScore)
        max_electron_shower_ElScores.append(max_electron_shower_ElScore)
        max_electron_shower_MuScores.append(max_electron_shower_MuScore)
        max_electron_shower_PiScores.append(max_electron_shower_PiScore)
        max_electron_shower_PrScores.append(max_electron_shower_PrScore)
        max_electron_shower_electron_confidences.append(max_electron_shower_electron_confidence)
        max_electron_shower_ph_normedscores.append(max_electron_shower_ph_normedscore)
        max_electron_shower_el_normedscores.append(max_electron_shower_el_normedscore)
        max_electron_shower_PrimaryScores.append(max_electron_shower_PrimaryScore)
        max_electron_shower_FromNeutralScores.append(max_electron_shower_FromNeutralScore)
        max_electron_shower_FromChargedScores.append(max_electron_shower_FromChargedScore)
        max_electron_shower_CosThetas.append(max_electron_shower_CosTheta)
        max_electron_shower_CosThetaYs.append(max_electron_shower_CosThetaY)
        max_electron_shower_DistToVtxs.append(max_electron_shower_DistToVtx)
        second_max_electron_shower_RecoEs.append(second_max_electron_shower_RecoE)
        second_max_electron_shower_PhScores.append(second_max_electron_shower_PhScore)
        second_max_electron_shower_ElScores.append(second_max_electron_shower_ElScore)
        second_max_electron_shower_MuScores.append(second_max_electron_shower_MuScore)
        second_max_electron_shower_PiScores.append(second_max_electron_shower_PiScore)
        second_max_electron_shower_PrScores.append(second_max_electron_shower_PrScore)
        second_max_electron_shower_electron_confidences.append(second_max_electron_shower_electron_confidence)
        second_max_electron_shower_ph_normedscores.append(second_max_electron_shower_ph_normedscore)
        second_max_electron_shower_el_normedscores.append(second_max_electron_shower_el_normedscore)
        second_max_electron_shower_PrimaryScores.append(second_max_electron_shower_PrimaryScore)
        second_max_electron_shower_FromNeutralScores.append(second_max_electron_shower_FromNeutralScore)
        second_max_electron_shower_FromChargedScores.append(second_max_electron_shower_FromChargedScore)
        second_max_electron_shower_CosThetas.append(second_max_electron_shower_CosTheta)
        second_max_electron_shower_CosThetaYs.append(second_max_electron_shower_CosThetaY)
        second_max_electron_shower_DistToVtxs.append(second_max_electron_shower_DistToVtx)
        max_photon_shower_RecoEs.append(max_photon_shower_RecoE)
        max_photon_shower_PhScores.append(max_photon_shower_PhScore)
        max_photon_shower_ElScores.append(max_photon_shower_ElScore)
        max_photon_shower_MuScores.append(max_photon_shower_MuScore)
        max_photon_shower_PiScores.append(max_photon_shower_PiScore)
        max_photon_shower_PrScores.append(max_photon_shower_PrScore)
        max_photon_shower_electron_confidences.append(max_photon_shower_electron_confidence)
        max_photon_shower_ph_normedscores.append(max_photon_shower_ph_normedscore)
        max_photon_shower_el_normedscores.append(max_photon_shower_el_normedscore)
        max_photon_shower_PrimaryScores.append(max_photon_shower_PrimaryScore)
        max_photon_shower_FromNeutralScores.append(max_photon_shower_FromNeutralScore)
        max_photon_shower_FromChargedScores.append(max_photon_shower_FromChargedScore)
        max_photon_shower_CosThetas.append(max_photon_shower_CosTheta)
        max_photon_shower_CosThetaYs.append(max_photon_shower_CosThetaY)
        max_photon_shower_DistToVtxs.append(max_photon_shower_DistToVtx)
        second_max_photon_shower_RecoEs.append(second_max_photon_shower_RecoE)
        second_max_photon_shower_PhScores.append(second_max_photon_shower_PhScore)
        second_max_photon_shower_ElScores.append(second_max_photon_shower_ElScore)
        second_max_photon_shower_MuScores.append(second_max_photon_shower_MuScore)
        second_max_photon_shower_PiScores.append(second_max_photon_shower_PiScore)
        second_max_photon_shower_PrScores.append(second_max_photon_shower_PrScore)
        second_max_photon_shower_electron_confidences.append(second_max_photon_shower_electron_confidence)
        second_max_photon_shower_ph_normedscores.append(second_max_photon_shower_ph_normedscore)
        second_max_photon_shower_el_normedscores.append(second_max_photon_shower_el_normedscore)
        second_max_photon_shower_PrimaryScores.append(second_max_photon_shower_PrimaryScore)
        second_max_photon_shower_FromNeutralScores.append(second_max_photon_shower_FromNeutralScore)
        second_max_photon_shower_FromChargedScores.append(second_max_photon_shower_FromChargedScore)
        second_max_photon_shower_CosThetas.append(second_max_photon_shower_CosTheta)
        second_max_photon_shower_CosThetaYs.append(second_max_photon_shower_CosThetaY)
        second_max_photon_shower_DistToVtxs.append(second_max_photon_shower_DistToVtx)
        max_nonprimary_shower_RecoEs.append(max_nonprimary_shower_RecoE)
        max_nonprimary_shower_PhScores.append(max_nonprimary_shower_PhScore)
        max_nonprimary_shower_ElScores.append(max_nonprimary_shower_ElScore)
        max_nonprimary_shower_MuScores.append(max_nonprimary_shower_MuScore)
        max_nonprimary_shower_PiScores.append(max_nonprimary_shower_PiScore)
        max_nonprimary_shower_PrScores.append(max_nonprimary_shower_PrScore)
        max_nonprimary_shower_electron_confidences.append(max_nonprimary_shower_electron_confidence)
        max_nonprimary_shower_ph_normedscores.append(max_nonprimary_shower_ph_normedscore)
        max_nonprimary_shower_el_normedscores.append(max_nonprimary_shower_el_normedscore)
        max_nonprimary_shower_PrimaryScores.append(max_nonprimary_shower_PrimaryScore)
        max_nonprimary_shower_FromNeutralScores.append(max_nonprimary_shower_FromNeutralScore)
        max_nonprimary_shower_FromChargedScores.append(max_nonprimary_shower_FromChargedScore)
        max_nonprimary_shower_CosThetas.append(max_nonprimary_shower_CosTheta)
        max_nonprimary_shower_CosThetaYs.append(max_nonprimary_shower_CosThetaY)
        max_nonprimary_shower_DistToVtxs.append(max_nonprimary_shower_DistToVtx)
        second_max_nonprimary_shower_RecoEs.append(second_max_nonprimary_shower_RecoE)
        second_max_nonprimary_shower_PhScores.append(second_max_nonprimary_shower_PhScore)
        second_max_nonprimary_shower_ElScores.append(second_max_nonprimary_shower_ElScore)
        second_max_nonprimary_shower_MuScores.append(second_max_nonprimary_shower_MuScore)
        second_max_nonprimary_shower_PiScores.append(second_max_nonprimary_shower_PiScore)
        second_max_nonprimary_shower_PrScores.append(second_max_nonprimary_shower_PrScore)
        second_max_nonprimary_shower_electron_confidences.append(second_max_nonprimary_shower_electron_confidence)
        second_max_nonprimary_shower_ph_normedscores.append(second_max_nonprimary_shower_ph_normedscore)
        second_max_nonprimary_shower_el_normedscores.append(second_max_nonprimary_shower_el_normedscore)
        second_max_nonprimary_shower_PrimaryScores.append(second_max_nonprimary_shower_PrimaryScore)
        second_max_nonprimary_shower_FromNeutralScores.append(second_max_nonprimary_shower_FromNeutralScore)
        second_max_nonprimary_shower_FromChargedScores.append(second_max_nonprimary_shower_FromChargedScore)
        second_max_nonprimary_shower_CosThetas.append(second_max_nonprimary_shower_CosTheta)
        second_max_nonprimary_shower_CosThetaYs.append(second_max_nonprimary_shower_CosThetaY)
        second_max_nonprimary_shower_DistToVtxs.append(second_max_nonprimary_shower_DistToVtx)
        diphoton_opening_angles.append(diphoton_opening_angle)
        diphoton_energies.append(diphoton_energy)
        diphoton_costhetas.append(diphoton_costheta)
        diphoton_masses.append(diphoton_mass)
        prim_shower_photon_nums.append(curr_num_photons)
        prim_shower_electron_nums.append(curr_num_electrons)
        prim_shower_muon_nums.append(curr_num_muons)
        prim_shower_charged_pion_nums.append(curr_num_charged_pions)
        prim_shower_proton_nums.append(curr_num_protons)

    new_lantern_cols_dic = {}

    new_lantern_cols_dic.update({
        "lantern_max_shower_RecoE": max_shower_RecoEs,

        "lantern_max_electron_shower_RecoE": max_electron_shower_RecoEs,
        "lantern_max_electron_shower_ElScore": max_electron_shower_ElScores,
        "lantern_max_electron_shower_PhScore": max_electron_shower_PhScores,
        "lantern_max_electron_shower_MuScore": max_electron_shower_MuScores,
        "lantern_max_electron_shower_PiScore": max_electron_shower_PiScores,
        "lantern_max_electron_shower_PrScore": max_electron_shower_PrScores,
        "lantern_max_electron_shower_electron_confidence": max_electron_shower_electron_confidences,
        "lantern_max_electron_shower_ph_normedscore": max_electron_shower_ph_normedscores,
        "lantern_max_electron_shower_el_normedscore": max_electron_shower_el_normedscores,
        "lantern_max_electron_shower_PrimaryScore": max_electron_shower_PrimaryScores,
        "lantern_max_electron_shower_FromNeutralScore": max_electron_shower_FromNeutralScores,
        "lantern_max_electron_shower_FromChargedScore": max_electron_shower_FromChargedScores,
        "lantern_max_electron_shower_CosTheta": max_electron_shower_CosThetas,
        "lantern_max_electron_shower_CosThetaY": max_electron_shower_CosThetaYs,
        "lantern_max_electron_shower_DistToVtx": max_electron_shower_DistToVtxs,
        "lantern_second_max_electron_shower_RecoE": second_max_electron_shower_RecoEs,
        "lantern_second_max_electron_shower_PhScore": second_max_electron_shower_PhScores,
        "lantern_second_max_electron_shower_ElScore": second_max_electron_shower_ElScores,
        "lantern_second_max_electron_shower_MuScore": second_max_electron_shower_MuScores,
        "lantern_second_max_electron_shower_PiScore": second_max_electron_shower_PiScores,
        "lantern_second_max_electron_shower_PrScore": second_max_electron_shower_PrScores,
        "lantern_second_max_electron_shower_electron_confidence": second_max_electron_shower_electron_confidences,
        "lantern_second_max_electron_shower_ph_normedscore": second_max_electron_shower_ph_normedscores,
        "lantern_second_max_electron_shower_el_normedscore": second_max_electron_shower_el_normedscores,
        "lantern_second_max_electron_shower_PrimaryScore": second_max_electron_shower_PrimaryScores,
        "lantern_second_max_electron_shower_FromNeutralScore": second_max_electron_shower_FromNeutralScores,
        "lantern_second_max_electron_shower_FromChargedScore": second_max_electron_shower_FromChargedScores,
        "lantern_second_max_electron_shower_CosTheta": second_max_electron_shower_CosThetas,
        "lantern_second_max_electron_shower_CosThetaY": second_max_electron_shower_CosThetaYs,
        "lantern_second_max_electron_shower_DistToVtx": second_max_electron_shower_DistToVtxs,

        "lantern_max_photon_shower_RecoE": max_photon_shower_RecoEs,
        "lantern_max_photon_shower_PhScore": max_photon_shower_PhScores,
        "lantern_max_photon_shower_ElScore": max_photon_shower_ElScores,
        "lantern_max_photon_shower_MuScore": max_photon_shower_MuScores,
        "lantern_max_photon_shower_PiScore": max_photon_shower_PiScores,
        "lantern_max_photon_shower_PrScore": max_photon_shower_PrScores,
        "lantern_max_photon_shower_electron_confidence": max_photon_shower_electron_confidences,
        "lantern_max_photon_shower_ph_normedscore": max_photon_shower_ph_normedscores,
        "lantern_max_photon_shower_el_normedscore": max_photon_shower_el_normedscores,
        "lantern_max_photon_shower_PrimaryScore": max_photon_shower_PrimaryScores,
        "lantern_max_photon_shower_FromNeutralScore": max_photon_shower_FromNeutralScores,
        "lantern_max_photon_shower_FromChargedScore": max_photon_shower_FromChargedScores,
        "lantern_max_photon_shower_CosTheta": max_photon_shower_CosThetas,
        "lantern_max_photon_shower_CosThetaY": max_photon_shower_CosThetaYs,
        "lantern_max_photon_shower_DistToVtx": max_photon_shower_DistToVtxs,
        "lantern_second_max_photon_shower_RecoE": second_max_photon_shower_RecoEs,
        "lantern_second_max_photon_shower_PhScore": second_max_photon_shower_PhScores,
        "lantern_second_max_photon_shower_ElScore": second_max_photon_shower_ElScores,
        "lantern_second_max_photon_shower_MuScore": second_max_photon_shower_MuScores,
        "lantern_second_max_photon_shower_PiScore": second_max_photon_shower_PiScores,
        "lantern_second_max_photon_shower_PrScore": second_max_photon_shower_PrScores,
        "lantern_second_max_photon_shower_electron_confidence": second_max_photon_shower_electron_confidences,
        "lantern_second_max_photon_shower_ph_normedscore": second_max_photon_shower_ph_normedscores,
        "lantern_second_max_photon_shower_el_normedscore": second_max_photon_shower_el_normedscores,
        "lantern_second_max_photon_shower_PrimaryScore": second_max_photon_shower_PrimaryScores,
        "lantern_second_max_photon_shower_FromNeutralScore": second_max_photon_shower_FromNeutralScores,
        "lantern_second_max_photon_shower_FromChargedScore": second_max_photon_shower_FromChargedScores,
        "lantern_second_max_photon_shower_CosTheta": second_max_photon_shower_CosThetas,
        "lantern_second_max_photon_shower_CosThetaY": second_max_photon_shower_CosThetaYs,
        "lantern_second_max_photon_shower_DistToVtx": second_max_photon_shower_DistToVtxs,

        "lantern_max_nonprimary_shower_RecoE": max_nonprimary_shower_RecoEs,
        "lantern_max_nonprimary_shower_PhScore": max_nonprimary_shower_PhScores,
        "lantern_max_nonprimary_shower_ElScore": max_nonprimary_shower_ElScores,
        "lantern_max_nonprimary_shower_MuScore": max_nonprimary_shower_MuScores,
        "lantern_max_nonprimary_shower_PiScore": max_nonprimary_shower_PiScores,
        "lantern_max_nonprimary_shower_PrScore": max_nonprimary_shower_PrScores,
        "lantern_max_nonprimary_shower_electron_confidence": max_nonprimary_shower_electron_confidences,
        "lantern_max_nonprimary_shower_ph_normedscore": max_nonprimary_shower_ph_normedscores,
        "lantern_max_nonprimary_shower_el_normedscore": max_nonprimary_shower_el_normedscores,
        "lantern_max_nonprimary_shower_PrimaryScore": max_nonprimary_shower_PrimaryScores,
        "lantern_max_nonprimary_shower_FromNeutralScore": max_nonprimary_shower_FromNeutralScores,
        "lantern_max_nonprimary_shower_FromChargedScore": max_nonprimary_shower_FromChargedScores,
        "lantern_max_nonprimary_shower_CosTheta": max_nonprimary_shower_CosThetas,
        "lantern_max_nonprimary_shower_CosThetaY": max_nonprimary_shower_CosThetaYs,
        "lantern_max_nonprimary_shower_DistToVtx": max_nonprimary_shower_DistToVtxs,
        "lantern_second_max_nonprimary_shower_RecoE": second_max_nonprimary_shower_RecoEs,
        "lantern_second_max_nonprimary_shower_PhScore": second_max_nonprimary_shower_PhScores,
        "lantern_second_max_nonprimary_shower_ElScore": second_max_nonprimary_shower_ElScores,
        "lantern_second_max_nonprimary_shower_MuScore": second_max_nonprimary_shower_MuScores,
        "lantern_second_max_nonprimary_shower_PiScore": second_max_nonprimary_shower_PiScores,
        "lantern_second_max_nonprimary_shower_PrScore": second_max_nonprimary_shower_PrScores,
        "lantern_second_max_nonprimary_shower_electron_confidence": second_max_nonprimary_shower_electron_confidences,
        "lantern_second_max_nonprimary_shower_ph_normedscore": second_max_nonprimary_shower_ph_normedscores,
        "lantern_second_max_nonprimary_shower_el_normedscore": second_max_nonprimary_shower_el_normedscores,
        "lantern_second_max_nonprimary_shower_PrimaryScore": second_max_nonprimary_shower_PrimaryScores,
        "lantern_second_max_nonprimary_shower_FromNeutralScore": second_max_nonprimary_shower_FromNeutralScores,
        "lantern_second_max_nonprimary_shower_FromChargedScore": second_max_nonprimary_shower_FromChargedScores,
        "lantern_second_max_nonprimary_shower_CosTheta": second_max_nonprimary_shower_CosThetas,
        "lantern_second_max_nonprimary_shower_CosThetaY": second_max_nonprimary_shower_CosThetaYs,
        "lantern_second_max_nonprimary_shower_DistToVtx": second_max_nonprimary_shower_DistToVtxs,

        "lantern_diphoton_opening_angle": diphoton_opening_angles,
        "lantern_diphoton_energy": diphoton_energies,
        "lantern_diphoton_costheta": diphoton_costhetas,
        "lantern_diphoton_mass": diphoton_masses,

        "lantern_prim_shower_photon_num": prim_shower_photon_nums,
        "lantern_prim_shower_electron_num": prim_shower_electron_nums,
        "lantern_prim_shower_muon_num": prim_shower_muon_nums,
        "lantern_prim_shower_charged_pion_num": prim_shower_charged_pion_nums,
        "lantern_prim_shower_proton_num": prim_shower_proton_nums,

    })


    # see function here: https://github.com/NuTufts/lantern_ana/blob/94f31b83e8a170230ca7b948c701671ab3099bbd/lantern_ana/utils/get_primary_muon_candidates.py
    # this code is similar, but considers all types of tracks, and counts all types of particles

    prim_muon_track_max_muscores = []
    prim_proton_track_max_prscores = []
    prim_charged_pion_track_max_piscores = []

    prim_track_photon_nums = []
    prim_track_electron_nums = []
    prim_track_muon_nums = []
    prim_track_charged_pion_nums = []
    prim_track_proton_nums = []

    prim_track_photon_nums_5MeV = []
    prim_track_electron_nums_5MeV = []
    prim_track_muon_nums_5MeV = []
    prim_track_charged_pion_nums_5MeV = []
    prim_track_proton_nums_5MeV = []

    prim_track_photon_nums_10MeV = []
    prim_track_electron_nums_10MeV = []
    prim_track_muon_nums_10MeV = []
    prim_track_charged_pion_nums_10MeV = []
    prim_track_proton_nums_10MeV = []

    prim_track_photon_nums_15MeV = []
    prim_track_electron_nums_15MeV = []
    prim_track_muon_nums_15MeV = []
    prim_track_charged_pion_nums_15MeV = []
    prim_track_proton_nums_15MeV = []

    prim_track_photon_nums_20MeV = []
    prim_track_electron_nums_20MeV = []
    prim_track_muon_nums_20MeV = []
    prim_track_charged_pion_nums_20MeV = []
    prim_track_proton_nums_20MeV = []

    prim_track_photon_nums_25MeV = []
    prim_track_electron_nums_25MeV = []
    prim_track_muon_nums_25MeV = []
    prim_track_charged_pion_nums_25MeV = []
    prim_track_proton_nums_25MeV = []

    prim_track_photon_nums_30MeV = []
    prim_track_electron_nums_30MeV = []
    prim_track_muon_nums_30MeV = []
    prim_track_charged_pion_nums_30MeV = []
    prim_track_proton_nums_30MeV = []

    prim_track_photon_nums_35MeV = []
    prim_track_electron_nums_35MeV = []
    prim_track_muon_nums_35MeV = []
    prim_track_charged_pion_nums_35MeV = []
    prim_track_proton_nums_35MeV = []

    prim_track_photon_nums_40MeV = []
    prim_track_electron_nums_40MeV = []
    prim_track_muon_nums_40MeV = []
    prim_track_charged_pion_nums_40MeV = []
    prim_track_proton_nums_40MeV = []

    prim_track_photon_nums_45MeV = []
    prim_track_electron_nums_45MeV = []
    prim_track_muon_nums_45MeV = []
    prim_track_charged_pion_nums_45MeV = []
    prim_track_proton_nums_45MeV = []

    prim_track_photon_nums_50MeV = []
    prim_track_electron_nums_50MeV = []
    prim_track_muon_nums_50MeV = []
    prim_track_charged_pion_nums_50MeV = []
    prim_track_proton_nums_50MeV = []

    nTracks = df["lantern_nTracks"].to_numpy()
    trackIsSecondary = df["lantern_trackIsSecondary"].to_numpy()
    trackClassified = df["lantern_trackClassified"].to_numpy()
    trackCharge = df["lantern_trackCharge"].to_numpy()
    trackCosTheta = df["lantern_trackCosTheta"].to_numpy()
    trackCosThetaY = df["lantern_trackCosThetaY"].to_numpy()
    trackDistToVtx = df["lantern_trackDistToVtx"].to_numpy()
    trackComp = df["lantern_trackComp"].to_numpy()
    trackPurity = df["lantern_trackPurity"].to_numpy()
    trackPrimaryScore = df["lantern_trackPrimaryScore"].to_numpy()
    trackFromNeutralScore = df["lantern_trackFromNeutralScore"].to_numpy()
    trackFromChargedScore = df["lantern_trackFromChargedScore"].to_numpy()
    trackPID = df["lantern_trackPID"].to_numpy()
    trackElScore = df["lantern_trackElScore"].to_numpy()
    trackPhScore = df["lantern_trackPhScore"].to_numpy()
    trackMuScore = df["lantern_trackMuScore"].to_numpy()
    trackPiScore = df["lantern_trackPiScore"].to_numpy()
    trackPrScore = df["lantern_trackPrScore"].to_numpy()
    trackRecoE = df["lantern_trackRecoE"].to_numpy()

    for event_i in tqdm(range(len(df)), desc="Analyzing LANTERN tracks", mininterval=10):
        curr_nTracks_val = nTracks[event_i]
        if np.isnan(curr_nTracks_val):
            curr_nTracks = 0
        else:
            curr_nTracks = int(curr_nTracks_val)
        curr_trackIsSecondary = trackIsSecondary[event_i]
        curr_trackClassified = trackClassified[event_i]
        curr_trackCharge = trackCharge[event_i]
        curr_trackCosTheta = trackCosTheta[event_i]
        curr_trackCosThetaY = trackCosThetaY[event_i]
        curr_trackDistToVtx = trackDistToVtx[event_i]
        curr_trackComp = trackComp[event_i]
        curr_trackPurity = trackPurity[event_i]
        curr_trackPrimaryScore = trackPrimaryScore[event_i]
        curr_trackFromNeutralScore = trackFromNeutralScore[event_i]
        curr_trackFromChargedScore = trackFromChargedScore[event_i]
        curr_trackPID = trackPID[event_i]
        curr_trackElScore = trackElScore[event_i]
        curr_trackPhScore = trackPhScore[event_i]
        curr_trackMuScore = trackMuScore[event_i]
        curr_trackPiScore = trackPiScore[event_i]
        curr_trackPrScore = trackPrScore[event_i]
        curr_trackRecoE = trackRecoE[event_i]
        curr_trackCosTheta = trackCosTheta[event_i]
        curr_trackCosThetaY = trackCosThetaY[event_i]
        curr_trackDistToVtx = trackDistToVtx[event_i]
        curr_num_photons = 0
        curr_num_electrons = 0
        curr_num_muons = 0
        curr_num_protons = 0
        curr_num_charged_pions = 0

        curr_num_photons_5MeV = 0
        curr_num_electrons_5MeV = 0
        curr_num_muons_5MeV = 0
        curr_num_charged_pions_5MeV = 0
        curr_num_protons_5MeV = 0

        curr_num_photons_10MeV = 0
        curr_num_electrons_10MeV = 0
        curr_num_muons_10MeV = 0
        curr_num_charged_pions_10MeV = 0
        curr_num_protons_10MeV = 0

        curr_num_photons_15MeV = 0
        curr_num_electrons_15MeV = 0
        curr_num_muons_15MeV = 0
        curr_num_charged_pions_15MeV = 0
        curr_num_protons_15MeV = 0

        curr_num_photons_20MeV = 0
        curr_num_electrons_20MeV = 0
        curr_num_muons_20MeV = 0
        curr_num_charged_pions_20MeV = 0
        curr_num_protons_20MeV = 0

        curr_num_photons_25MeV = 0
        curr_num_electrons_25MeV = 0
        curr_num_muons_25MeV = 0
        curr_num_charged_pions_25MeV = 0
        curr_num_protons_25MeV = 0

        curr_num_photons_30MeV = 0
        curr_num_electrons_30MeV = 0
        curr_num_muons_30MeV = 0
        curr_num_charged_pions_30MeV = 0
        curr_num_protons_30MeV = 0

        curr_num_photons_35MeV = 0
        curr_num_electrons_35MeV = 0
        curr_num_muons_35MeV = 0
        curr_num_charged_pions_35MeV = 0
        curr_num_protons_35MeV = 0

        curr_num_photons_40MeV = 0
        curr_num_electrons_40MeV = 0
        curr_num_muons_40MeV = 0
        curr_num_charged_pions_40MeV = 0
        curr_num_protons_40MeV = 0

        curr_num_photons_45MeV = 0
        curr_num_electrons_45MeV = 0
        curr_num_muons_45MeV = 0
        curr_num_charged_pions_45MeV = 0
        curr_num_protons_45MeV = 0

        curr_num_photons_50MeV = 0
        curr_num_electrons_50MeV = 0
        curr_num_muons_50MeV = 0
        curr_num_charged_pions_50MeV = 0
        curr_num_protons_50MeV = 0

        curr_max_muscore = np.nan   
        curr_max_prscore = np.nan
        curr_max_piscore = np.nan
        
        for track_i in range(curr_nTracks):

            if curr_trackIsSecondary[track_i] != 0: # only considering primary tracks
                continue

            if curr_trackClassified[track_i] != 1: # only considering classified tracks
                continue

            min_charge, min_completeness, min_purity = 0, 0, 0
            if curr_trackCharge[track_i] < min_charge or curr_trackComp[track_i] < min_completeness or curr_trackPurity[track_i] < min_purity:
                continue

            curr_trackRecoE_curr_track = curr_trackRecoE[track_i]

            if curr_trackPID[track_i] == 13: # muon
                curr_num_muons += 1
                if curr_trackRecoE_curr_track > 5:
                    curr_num_muons_5MeV += 1
                if curr_trackRecoE_curr_track > 10:
                    curr_num_muons_10MeV += 1
                if curr_trackRecoE_curr_track > 15:
                    curr_num_muons_15MeV += 1
                if curr_trackRecoE_curr_track > 20:
                    curr_num_muons_20MeV += 1
                if curr_trackRecoE_curr_track > 25:
                    curr_num_muons_25MeV += 1
                if curr_trackRecoE_curr_track > 30:
                    curr_num_muons_30MeV += 1
                if curr_trackRecoE_curr_track > 35:
                    curr_num_muons_35MeV += 1
                if curr_trackRecoE_curr_track > 40:
                    curr_num_muons_40MeV += 1
                if curr_trackRecoE_curr_track > 45:
                    curr_num_muons_45MeV += 1
                if curr_trackRecoE_curr_track > 50:
                    curr_num_muons_50MeV += 1
                if curr_trackMuScore[track_i] > curr_max_muscore or curr_max_muscore is np.nan:
                    curr_max_muscore = curr_trackMuScore[track_i]
            elif curr_trackPID[track_i] == 2212: # proton
                curr_num_protons += 1
                if curr_trackRecoE_curr_track > 5:
                    curr_num_protons_5MeV += 1
                if curr_trackRecoE_curr_track > 10:
                    curr_num_protons_10MeV += 1
                if curr_trackRecoE_curr_track > 15:
                    curr_num_protons_15MeV += 1
                if curr_trackRecoE_curr_track > 20:
                    curr_num_protons_20MeV += 1
                if curr_trackRecoE_curr_track > 25:
                    curr_num_protons_25MeV += 1
                if curr_trackRecoE_curr_track > 30:
                    curr_num_protons_30MeV += 1
                if curr_trackRecoE_curr_track > 35:
                    curr_num_protons_35MeV += 1
                if curr_trackRecoE_curr_track > 40:
                    curr_num_protons_40MeV += 1
                if curr_trackRecoE_curr_track > 45:
                    curr_num_protons_45MeV += 1
                if curr_trackRecoE_curr_track > 50:
                    curr_num_protons_50MeV += 1
                if curr_trackPrScore[track_i] > curr_max_prscore or curr_max_prscore is np.nan:
                    curr_max_prscore = curr_trackPrScore[track_i]
            elif curr_trackPID[track_i] == 211: # charged pion
                curr_num_charged_pions += 1
                if curr_trackRecoE_curr_track > 5:
                    curr_num_charged_pions_5MeV += 1
                if curr_trackRecoE_curr_track > 10:
                    curr_num_charged_pions_10MeV += 1
                if curr_trackRecoE_curr_track > 15:
                    curr_num_charged_pions_15MeV += 1
                if curr_trackRecoE_curr_track > 20:
                    curr_num_charged_pions_20MeV += 1
                if curr_trackRecoE_curr_track > 25:
                    curr_num_charged_pions_25MeV += 1
                if curr_trackRecoE_curr_track > 30:
                    curr_num_charged_pions_30MeV += 1
                if curr_trackRecoE_curr_track > 35:
                    curr_num_charged_pions_35MeV += 1
                if curr_trackRecoE_curr_track > 40:
                    curr_num_charged_pions_40MeV += 1
                if curr_trackRecoE_curr_track > 45:
                    curr_num_charged_pions_45MeV += 1
                if curr_trackRecoE_curr_track > 50:
                    curr_num_charged_pions_50MeV += 1
                if curr_trackPiScore[track_i] > curr_max_piscore or curr_max_piscore is np.nan:
                    curr_max_piscore = curr_trackPiScore[track_i]
            elif curr_trackPID[track_i] == 22: # photon
                curr_num_photons += 1
                if curr_trackRecoE_curr_track > 5:
                    curr_num_photons_5MeV += 1
                if curr_trackRecoE_curr_track > 10:
                    curr_num_photons_10MeV += 1
                if curr_trackRecoE_curr_track > 15:
                    curr_num_photons_15MeV += 1
                if curr_trackRecoE_curr_track > 20:
                    curr_num_photons_20MeV += 1
                if curr_trackRecoE_curr_track > 25:
                    curr_num_photons_25MeV += 1
                if curr_trackRecoE_curr_track > 30:
                    curr_num_photons_30MeV += 1
                if curr_trackRecoE_curr_track > 35:
                    curr_num_photons_35MeV += 1
                if curr_trackRecoE_curr_track > 40:
                    curr_num_photons_40MeV += 1
                if curr_trackRecoE_curr_track > 45:
                    curr_num_photons_45MeV += 1
                if curr_trackRecoE_curr_track > 50:
                    curr_num_photons_50MeV += 1
            elif curr_trackPID[track_i] == 11: # electron
                curr_num_electrons += 1
                if curr_trackRecoE_curr_track > 5:
                    curr_num_electrons_5MeV += 1
                if curr_trackRecoE_curr_track > 10:
                    curr_num_electrons_10MeV += 1
                if curr_trackRecoE_curr_track > 15:
                    curr_num_electrons_15MeV += 1
                if curr_trackRecoE_curr_track > 20:
                    curr_num_electrons_20MeV += 1
                if curr_trackRecoE_curr_track > 25:
                    curr_num_electrons_25MeV += 1
                if curr_trackRecoE_curr_track > 30:
                    curr_num_electrons_30MeV += 1
                if curr_trackRecoE_curr_track > 35:
                    curr_num_electrons_35MeV += 1
                if curr_trackRecoE_curr_track > 40:
                    curr_num_electrons_40MeV += 1
                if curr_trackRecoE_curr_track > 45:
                    curr_num_electrons_45MeV += 1
                if curr_trackRecoE_curr_track > 50:
                    curr_num_electrons_50MeV += 1
            else:
                assert False, "Invalid track PID"

        prim_track_photon_nums.append(curr_num_photons)
        prim_track_electron_nums.append(curr_num_electrons)
        prim_track_muon_nums.append(curr_num_muons)
        prim_track_charged_pion_nums.append(curr_num_charged_pions)
        prim_track_proton_nums.append(curr_num_protons)

        prim_track_photon_nums_5MeV.append(curr_num_photons_5MeV)
        prim_track_electron_nums_5MeV.append(curr_num_electrons_5MeV)
        prim_track_muon_nums_5MeV.append(curr_num_muons_5MeV)
        prim_track_charged_pion_nums_5MeV.append(curr_num_charged_pions_5MeV)
        prim_track_proton_nums_5MeV.append(curr_num_protons_5MeV)

        prim_track_photon_nums_10MeV.append(curr_num_photons_10MeV)
        prim_track_electron_nums_10MeV.append(curr_num_electrons_10MeV)
        prim_track_muon_nums_10MeV.append(curr_num_muons_10MeV)
        prim_track_charged_pion_nums_10MeV.append(curr_num_charged_pions_10MeV)
        prim_track_proton_nums_10MeV.append(curr_num_protons_10MeV)

        prim_track_photon_nums_15MeV.append(curr_num_photons_15MeV)
        prim_track_electron_nums_15MeV.append(curr_num_electrons_15MeV)
        prim_track_muon_nums_15MeV.append(curr_num_muons_15MeV)
        prim_track_charged_pion_nums_15MeV.append(curr_num_charged_pions_15MeV)
        prim_track_proton_nums_15MeV.append(curr_num_protons_15MeV)

        prim_track_photon_nums_20MeV.append(curr_num_photons_20MeV)
        prim_track_electron_nums_20MeV.append(curr_num_electrons_20MeV)
        prim_track_muon_nums_20MeV.append(curr_num_muons_20MeV)
        prim_track_charged_pion_nums_20MeV.append(curr_num_charged_pions_20MeV)
        prim_track_proton_nums_20MeV.append(curr_num_protons_20MeV)

        prim_track_photon_nums_25MeV.append(curr_num_photons_25MeV)
        prim_track_electron_nums_25MeV.append(curr_num_electrons_25MeV)
        prim_track_muon_nums_25MeV.append(curr_num_muons_25MeV)
        prim_track_charged_pion_nums_25MeV.append(curr_num_charged_pions_25MeV)
        prim_track_proton_nums_25MeV.append(curr_num_protons_25MeV)

        prim_track_photon_nums_30MeV.append(curr_num_photons_30MeV)
        prim_track_electron_nums_30MeV.append(curr_num_electrons_30MeV)
        prim_track_muon_nums_30MeV.append(curr_num_muons_30MeV)
        prim_track_charged_pion_nums_30MeV.append(curr_num_charged_pions_30MeV)
        prim_track_proton_nums_30MeV.append(curr_num_protons_30MeV)

        prim_track_photon_nums_35MeV.append(curr_num_photons_35MeV)
        prim_track_electron_nums_35MeV.append(curr_num_electrons_35MeV)
        prim_track_muon_nums_35MeV.append(curr_num_muons_35MeV)
        prim_track_charged_pion_nums_35MeV.append(curr_num_charged_pions_35MeV)
        prim_track_proton_nums_35MeV.append(curr_num_protons_35MeV)

        prim_track_photon_nums_40MeV.append(curr_num_photons_40MeV)
        prim_track_electron_nums_40MeV.append(curr_num_electrons_40MeV)
        prim_track_muon_nums_40MeV.append(curr_num_muons_40MeV)
        prim_track_charged_pion_nums_40MeV.append(curr_num_charged_pions_40MeV)
        prim_track_proton_nums_40MeV.append(curr_num_protons_40MeV)

        prim_track_photon_nums_45MeV.append(curr_num_photons_45MeV)
        prim_track_electron_nums_45MeV.append(curr_num_electrons_45MeV)
        prim_track_muon_nums_45MeV.append(curr_num_muons_45MeV)
        prim_track_charged_pion_nums_45MeV.append(curr_num_charged_pions_45MeV)
        prim_track_proton_nums_45MeV.append(curr_num_protons_45MeV)

        prim_track_photon_nums_50MeV.append(curr_num_photons_50MeV)
        prim_track_electron_nums_50MeV.append(curr_num_electrons_50MeV)
        prim_track_muon_nums_50MeV.append(curr_num_muons_50MeV)
        prim_track_charged_pion_nums_50MeV.append(curr_num_charged_pions_50MeV)
        prim_track_proton_nums_50MeV.append(curr_num_protons_50MeV)

        prim_muon_track_max_muscores.append(curr_max_muscore)
        prim_proton_track_max_prscores.append(curr_max_prscore)
        prim_charged_pion_track_max_piscores.append(curr_max_piscore)

    new_lantern_cols_dic.update({
        "lantern_prim_track_photon_num": prim_track_photon_nums,
        "lantern_prim_track_electron_num": prim_track_electron_nums,
        "lantern_prim_track_muon_num": prim_track_muon_nums,
        "lantern_prim_track_charged_pion_num": prim_track_charged_pion_nums,
        "lantern_prim_track_proton_num": prim_track_proton_nums,

        "lantern_prim_photon_num": np.array(prim_shower_photon_nums) + np.array(prim_track_photon_nums),
        "lantern_prim_electron_num": np.array(prim_shower_electron_nums) + np.array(prim_track_electron_nums),
        "lantern_prim_muon_num": np.array(prim_shower_muon_nums) + np.array(prim_track_muon_nums),
        "lantern_prim_charged_pion_num": np.array(prim_shower_charged_pion_nums) + np.array(prim_track_charged_pion_nums),
        "lantern_prim_proton_num": np.array(prim_shower_proton_nums) + np.array(prim_track_proton_nums),

        "lantern_prim_track_photon_num_5MeV": prim_track_photon_nums_5MeV,
        "lantern_prim_track_electron_num_5MeV": prim_track_electron_nums_5MeV,
        "lantern_prim_track_muon_num_5MeV": prim_track_muon_nums_5MeV,
        "lantern_prim_track_charged_pion_num_5MeV": prim_track_charged_pion_nums_5MeV,
        "lantern_prim_track_proton_num_5MeV": prim_track_proton_nums_5MeV,

        "lantern_prim_track_photon_num_10MeV": prim_track_photon_nums_10MeV,
        "lantern_prim_track_electron_num_10MeV": prim_track_electron_nums_10MeV,
        "lantern_prim_track_muon_num_10MeV": prim_track_muon_nums_10MeV,
        "lantern_prim_track_charged_pion_num_10MeV": prim_track_charged_pion_nums_10MeV,
        "lantern_prim_track_proton_num_10MeV": prim_track_proton_nums_10MeV,

        "lantern_prim_track_photon_num_15MeV": prim_track_photon_nums_15MeV,
        "lantern_prim_track_electron_num_15MeV": prim_track_electron_nums_15MeV,
        "lantern_prim_track_muon_num_15MeV": prim_track_muon_nums_15MeV,
        "lantern_prim_track_charged_pion_num_15MeV": prim_track_charged_pion_nums_15MeV,
        "lantern_prim_track_proton_num_15MeV": prim_track_proton_nums_15MeV,

        "lantern_prim_track_photon_num_20MeV": prim_track_photon_nums_20MeV,
        "lantern_prim_track_electron_num_20MeV": prim_track_electron_nums_20MeV,
        "lantern_prim_track_muon_num_20MeV": prim_track_muon_nums_20MeV,
        "lantern_prim_track_charged_pion_num_20MeV": prim_track_charged_pion_nums_20MeV,
        "lantern_prim_track_proton_num_20MeV": prim_track_proton_nums_20MeV,

        "lantern_prim_track_photon_num_25MeV": prim_track_photon_nums_25MeV,
        "lantern_prim_track_electron_num_25MeV": prim_track_electron_nums_25MeV,
        "lantern_prim_track_muon_num_25MeV": prim_track_muon_nums_25MeV,
        "lantern_prim_track_charged_pion_num_25MeV": prim_track_charged_pion_nums_25MeV,
        "lantern_prim_track_proton_num_25MeV": prim_track_proton_nums_25MeV,

        "lantern_prim_track_photon_num_30MeV": prim_track_photon_nums_30MeV,
        "lantern_prim_track_electron_num_30MeV": prim_track_electron_nums_30MeV,
        "lantern_prim_track_muon_num_30MeV": prim_track_muon_nums_30MeV,
        "lantern_prim_track_charged_pion_num_30MeV": prim_track_charged_pion_nums_30MeV,
        "lantern_prim_track_proton_num_30MeV": prim_track_proton_nums_30MeV,

        "lantern_prim_track_photon_num_35MeV": prim_track_photon_nums_35MeV,
        "lantern_prim_track_electron_num_35MeV": prim_track_electron_nums_35MeV,
        "lantern_prim_track_muon_num_35MeV": prim_track_muon_nums_35MeV,
        "lantern_prim_track_charged_pion_num_35MeV": prim_track_charged_pion_nums_35MeV,
        "lantern_prim_track_proton_num_35MeV": prim_track_proton_nums_35MeV,

        "lantern_prim_track_photon_num_40MeV": prim_track_photon_nums_40MeV,
        "lantern_prim_track_electron_num_40MeV": prim_track_electron_nums_40MeV,
        "lantern_prim_track_muon_num_40MeV": prim_track_muon_nums_40MeV,
        "lantern_prim_track_charged_pion_num_40MeV": prim_track_charged_pion_nums_40MeV,
        "lantern_prim_track_proton_num_40MeV": prim_track_proton_nums_40MeV,

        "lantern_prim_track_photon_num_45MeV": prim_track_photon_nums_45MeV,
        "lantern_prim_track_electron_num_45MeV": prim_track_electron_nums_45MeV,
        "lantern_prim_track_muon_num_45MeV": prim_track_muon_nums_45MeV,
        "lantern_prim_track_charged_pion_num_45MeV": prim_track_charged_pion_nums_45MeV,
        "lantern_prim_track_proton_num_45MeV": prim_track_proton_nums_45MeV,

        "lantern_prim_track_photon_num_50MeV": prim_track_photon_nums_50MeV,
        "lantern_prim_track_electron_num_50MeV": prim_track_electron_nums_50MeV,
        "lantern_prim_track_muon_num_50MeV": prim_track_muon_nums_50MeV,
        "lantern_prim_track_charged_pion_num_50MeV": prim_track_charged_pion_nums_50MeV,
        "lantern_prim_track_proton_num_50MeV": prim_track_proton_nums_50MeV,

        "lantern_prim_muon_track_max_muscore": prim_muon_track_max_muscores,
        "lantern_prim_proton_track_max_prscore": prim_proton_track_max_prscores,
        "lantern_prim_charged_pion_track_max_piscore": prim_charged_pion_track_max_piscores,
    })

    df = pd.concat([df, pd.DataFrame(new_lantern_cols_dic, index=df.index)], axis=1)

    return df

def do_combined_postprocessing(df):

    # checked that using the Pandora SCE vertex is further from the WC and Lantern vertices

    # compute distances using sqrt-of-squares
    df = df.with_columns([
        (
            ((pl.col("wc_reco_nuvtxX") - pl.col("pandora_reco_nu_vtx_x"))**2 +
             (pl.col("wc_reco_nuvtxY") - pl.col("pandora_reco_nu_vtx_y"))**2 +
             (pl.col("wc_reco_nuvtxZ") - pl.col("pandora_reco_nu_vtx_z"))**2)
            .sqrt()
            .alias("wc_pandora_dist")
        ),
        (
            ((pl.col("wc_reco_nuvtxX") - pl.col("lantern_vtxX"))**2 +
             (pl.col("wc_reco_nuvtxY") - pl.col("lantern_vtxY"))**2 +
             (pl.col("wc_reco_nuvtxZ") - pl.col("lantern_vtxZ"))**2)
            .sqrt()
            .alias("wc_lantern_dist")
        ),
        (
            ((pl.col("lantern_vtxX") - pl.col("pandora_reco_nu_vtx_x"))**2 +
             (pl.col("lantern_vtxY") - pl.col("pandora_reco_nu_vtx_y"))**2 +
             (pl.col("lantern_vtxZ") - pl.col("pandora_reco_nu_vtx_z"))**2)
            .sqrt()
            .alias("lantern_pandora_dist")
        ),
        (
            ((pl.col("wc_reco_nuvtxX") - pl.col("wc_truth_vtxX"))**2 +
             (pl.col("wc_reco_nuvtxY") - pl.col("wc_truth_vtxY"))**2 +
             (pl.col("wc_reco_nuvtxZ") - pl.col("wc_truth_vtxZ"))**2)
            .sqrt()
            .alias("wc_truth_dist")
        ),
        (
            ((pl.col("pandora_reco_nu_vtx_x") - pl.col("wc_truth_vtxX"))**2 +
             (pl.col("pandora_reco_nu_vtx_y") - pl.col("wc_truth_vtxY"))**2 +
             (pl.col("pandora_reco_nu_vtx_z") - pl.col("wc_truth_vtxZ"))**2)
            .sqrt()
            .alias("pandora_truth_dist")
        ),
        (
            ((pl.col("lantern_vtxX") - pl.col("wc_truth_vtxX"))**2 +
             (pl.col("lantern_vtxY") - pl.col("wc_truth_vtxY"))**2 +
             (pl.col("lantern_vtxZ") - pl.col("wc_truth_vtxZ"))**2)
            .sqrt()
            .alias("lantern_truth_dist")
        ),
        (
            ((pl.col("glee_reco_vertex_x") - pl.col("wc_truth_vtxX"))**2 +
             (pl.col("glee_reco_vertex_y") - pl.col("wc_truth_vtxY"))**2 +
             (pl.col("glee_reco_vertex_z") - pl.col("wc_truth_vtxZ"))**2)
            .sqrt()
            .alias("glee_truth_dist")
        ),
    ])

    # changing to nan when a vertex is its no-vertex default:
    # lantern (-999, -999, -999); WC (-1, -1, -1), which never survives the generic neutrino selection;
    # Pandora -3.4e38 when no neutrino slice was found (the float32 distance overflows to inf);
    # gLEE -99999
    lantern_invalid = (pl.col("lantern_vtxX") - (-999)).abs() < 1e-2
    wc_invalid = (pl.col("wc_reco_nuvtxX") == -1) & (pl.col("wc_reco_nuvtxY") == -1) & (pl.col("wc_reco_nuvtxZ") == -1)
    pandora_invalid = pl.col("pandora_reco_nu_vtx_x").abs() > 1e30
    glee_invalid = pl.col("glee_reco_vertex_x") < -9999
    def _nan_if(cond, col):
        return pl.when(cond).then(np.nan).otherwise(pl.col(col)).alias(col)
    df = df.with_columns([
        _nan_if(wc_invalid | pandora_invalid, "wc_pandora_dist"),
        _nan_if(wc_invalid | lantern_invalid, "wc_lantern_dist"),
        _nan_if(lantern_invalid | pandora_invalid, "lantern_pandora_dist"),
        _nan_if(wc_invalid, "wc_truth_dist"),
        _nan_if(pandora_invalid, "pandora_truth_dist"),
        _nan_if(lantern_invalid, "lantern_truth_dist"),
        _nan_if(glee_invalid, "glee_truth_dist"),
    ])

    return df


def remove_vector_variables(df):

    print("removing vector variables...")

    def get_vector_component(x, index):
        """Extract component from vector, handling float/NaN values."""
        if isinstance(x, (float, np.floating)) or not hasattr(x, '__getitem__'):
            return np.nan
        return x[index]

    df["wc_reco_muonMomentum_0"] = df["wc_reco_muonMomentum"].apply(lambda x: get_vector_component(x, 0))
    df["wc_reco_muonMomentum_1"] = df["wc_reco_muonMomentum"].apply(lambda x: get_vector_component(x, 1))
    df["wc_reco_muonMomentum_2"] = df["wc_reco_muonMomentum"].apply(lambda x: get_vector_component(x, 2))
    df["wc_reco_muonMomentum_3"] = df["wc_reco_muonMomentum"].apply(lambda x: get_vector_component(x, 3))

    df["wc_reco_showerMomentum_0"] = df["wc_reco_showerMomentum"].apply(lambda x: get_vector_component(x, 0))
    df["wc_reco_showerMomentum_1"] = df["wc_reco_showerMomentum"].apply(lambda x: get_vector_component(x, 1))
    df["wc_reco_showerMomentum_2"] = df["wc_reco_showerMomentum"].apply(lambda x: get_vector_component(x, 2))
    df["wc_reco_showerMomentum_3"] = df["wc_reco_showerMomentum"].apply(lambda x: get_vector_component(x, 3))

    if "wc_truth_muonMomentum" in df.columns:
        df["wc_truth_muonMomentum_0"] = df["wc_truth_muonMomentum"].apply(lambda x: get_vector_component(x, 0))
        df["wc_truth_muonMomentum_1"] = df["wc_truth_muonMomentum"].apply(lambda x: get_vector_component(x, 1))
        df["wc_truth_muonMomentum_2"] = df["wc_truth_muonMomentum"].apply(lambda x: get_vector_component(x, 2))
        df["wc_truth_muonMomentum_3"] = df["wc_truth_muonMomentum"].apply(lambda x: get_vector_component(x, 3))

    save_columns = [col for col in df.columns if col not in vector_columns]
    return df[save_columns]


def _config_total_goal_pots(pot_dic, weight_configs):
    """Return {config name: total goal POT} = sum of that config's per-group goal POT."""
    totals = {}
    for config in weight_configs:
        _, norm_goal_pot_dic, _ = _compute_config_pot_dics(pot_dic, config)
        totals[config["name"]] = sum(norm_goal_pot_dic.values())
    return totals


def _spread_run_period_series(n_rows, pot_dic, weight_configs, seed):
    """Spread n_rows events of a sample normalized to the full exposure over run periods.

    Used for the derived coherent-1g rows and the dedicated rad-corr simulation, whose
    events come from one run period's files but should cover runs 1-5.  A single copy
    of each event is kept (duplicating into every run period would undercount the
    per-bin MC variance): each event is randomly assigned ONE detailed_run_period in
    proportion to the expected full-dataset POT of that period
    (expected_full_dataset_data_POT_by_detailed_period), i.e. the physical exposure,
    independent of which open-data / fake-data files exist.

    Each config then normalizes these rows like any other overlay: the n_g rows that
    land in normalizing group g of the config are treated as carrying the fraction
    n_g / n_rows of the sample, so their scale is goal_c(g) * n_rows / n_g and every
    group's total matches its own goal POT (in expectation over the per-event base
    weights).  Rows in a detailed period the config does not map get a null
    normalizing period, goal and scale (-> null weight), as for every other sample.

    Returns (series, scales): series is the list of Series to set (detailed_run_period
    plus, per config, normalizing_run_period_<name> and norm_goal_pot_<name>); scales
    maps config name -> numpy array of goal_c(g) * n_rows / n_g (NaN where unmapped).
    The caller turns a scale into a weight: (per-POT weight) * scale.
    """
    periods = list(expected_full_dataset_data_POT_by_detailed_period.keys())
    pots = np.array([expected_full_dataset_data_POT_by_detailed_period[d] for d in periods], dtype=float)
    rng = np.random.default_rng(seed)
    det_arr = np.array(periods, dtype=object)[rng.choice(len(periods), size=n_rows, p=pots / pots.sum())]

    series = [pl.Series("detailed_run_period", det_arr.tolist(), dtype=pl.String)]
    scales = {}
    for config in weight_configs:
        name = config["name"]
        goal_dic = _compute_config_pot_dics(pot_dic, config)[1]
        nrp_arr = np.array([config["run_period_map"].get(d) for d in det_arr], dtype=object)
        scale = np.full(n_rows, np.nan)
        goal_arr = np.full(n_rows, np.nan)
        for nrp, goal in goal_dic.items():
            in_g = nrp_arr == nrp
            n_g = int(in_g.sum())
            if n_g == 0:
                if goal > 0:
                    raise ValueError(f"config '{name}': no spread rows landed in normalizing run period {nrp} "
                                     f"(goal POT {goal:.3e}) out of {n_rows}; cannot normalize that group")
                continue
            scale[in_g] = goal * n_rows / n_g
            goal_arr[in_g] = goal
        series.append(pl.Series(f"normalizing_run_period_{name}", nrp_arr.tolist(), dtype=pl.String))
        series.append(pl.Series(f"norm_goal_pot_{name}", goal_arr, dtype=pl.Float64, nan_to_null=True))
        scales[name] = scale
    return series, scales


def apply_rad_corr_sim_normalization(df, pot_dic, weight_configs, seed=34567):
    """Normalize the dedicated numuCC rad-corr simulation (numucc_rad_corr_sim) to
    each config's full goal POT, spreading its events across run periods.

    The sample (numucc_radcorr_1g_*.root, uboone/ubsim PR #20) adds a Tomalak et al.
    collinear photon to GENIE numuCC events with the physical emission probability,
    keeping only the radiating events but counting all the POT.  It replaces the old
    reweighting of delete_one_gamma_overlay events, removed 2026-10-06 (that was ~6x
    below the Tomalak et al. emission probability, which this sample reproduces).

    The sample exists only in run 5, so do_orthogonalization_and_POT_weighting can only
    scale it to the run-5 normalizing group's goal POT.  It should instead cover runs 1-5,
    so each event is randomly assigned ONE detailed_run_period ∝ expected full-dataset
    POT and every row's net weight is replaced by

        weight_cv_weight_spline * goal_c(g) / (sample POT * n_g / n)

    for the normalizing group g its period falls in (null where the config does not map
    the period); see _spread_run_period_series.  Call after apply_rootino_correction: the sample's
    ROOTino events are valid run-5 events, so they get no runs-1-3 zeroing and no
    runs-4-5 rescale (pre_rootino_<weight_col> is set to the same new weight).  The
    per-event pi0-Dalitz and hA2025 factors are folded in later, as for every sample.

    Rows of other filetypes are returned unchanged.
    """
    is_sim = pl.col("filetype") == "numucc_rad_corr_sim"
    n_sim = df.filter(is_sim).height
    if n_sim == 0:
        return df

    sim_pot = sum(v for (ft, _drp), v in pot_dic.items() if ft == "numucc_rad_corr_sim")
    if sim_pot <= 0:
        raise ValueError("numucc_rad_corr_sim events present but no POT for it in pot_dic!")
    print(f"normalizing {n_sim} numucc_rad_corr_sim events: sample POT = {sim_pot:.4e}, "
          f"per-config total goal POT = {_config_total_goal_pots(pot_dic, weight_configs)}")

    sim_df = df.filter(is_sim)
    new_series, scales = _spread_run_period_series(sim_df.height, pot_dic, weight_configs, seed)
    for config in weight_configs:
        wcol = config["weight_col"]
        weight = pl.Series(wcol, sim_df["weight_cv_weight_spline"].cast(pl.Float64).to_numpy()
                           * scales[config["name"]] / sim_pot, nan_to_null=True).cast(pl.Float32)
        new_series.append(weight.alias(wcol))
        if f"pre_rootino_{wcol}" in sim_df.columns:
            new_series.append(weight.alias(f"pre_rootino_{wcol}"))
    # cast each replacement to the existing column's dtype so the concat back stays aligned
    new_series = [s.cast(sim_df.schema[s.name]) if s.name in sim_df.columns else s for s in new_series]
    sim_df = sim_df.with_columns(new_series)

    return pl.concat([df.filter(~is_sim), sim_df], how="diagonal_relaxed")


def apply_nc_coh_1g_reweighting(df, pot_dic, weight_configs, seed=23456):
    """Append NC_coherent_1g_reweighted events derived from isotropic_one_gamma_overlay.

    This is the *apply* half of the NC-coherent-1g reweighting: it reads the
    binned weights previously written by compute_nc_coh_1g_reweighting
    (coh_1g_reweighting.parquet) and applies them per-event.  Call
    compute_nc_coh_1g_reweighting first to (re)generate that parquet from the
    central sample.

    The saved weight is POT-independent (events per POT).  Like the rad-corr
    simulation, each appended event is randomly assigned ONE detailed_run_period in
    proportion to the expected full-dataset POT -- rather than inheriting the parent
    iso1g run period -- and for each weighting config its net weight is
    coherent_1g_weight_per_pot * goal_c(g) * n / n_g, where g is the config's
    normalizing group for that period and n_g / n the fraction of the coherent rows
    landing in g (null where the config does not map the period).  Each group's
    coherent total then matches its own goal POT; norm_goal_pot_<config> and
    normalizing_run_period_<config> are reset to match the reassigned period.  See
    _spread_run_period_series.

    Accepts either an eager DataFrame or a LazyFrame.

    - Eager DataFrame: returns the full df with coherent rows appended.
    - LazyFrame: uses predicate pushdown to collect *only* the new coherent rows
      (small, cheap) and returns them as an eager DataFrame.  The caller is
      responsible for concatenating these rows with the full df after calling
      pl.read_parquet separately.
    """
    print("applying NC Coherent 1g reweighting to the dataframe")
    print(f"  weight configs: {[c['name'] for c in weight_configs]}")

    is_lazy = isinstance(df, pl.LazyFrame)

    coherent_weights_lf = pl.scan_parquet(
        f"{intermediate_files_location}/coh_1g_reweighting.parquet"
    )
    print("  coherent_weights parquet queued for lazy scan")

    print(f"  coherent per-config total goal POT: {_config_total_goal_pots(pot_dic, weight_configs)}")

    lf = df if is_lazy else df.lazy()

    coherent_1g_lf = (
        lf.filter(pl.col("filetype") == "isotropic_one_gamma_overlay")
        # inner join: events in empty coherent bins are dropped
        .join(coherent_weights_lf, on=["run", "subrun", "event"], how="inner")
        .with_columns([
            pl.lit("NC_coherent_1g_reweighted").alias("filetype"),
            pl.lit(False).alias("normal_overlay"),
            pl.lit(False).alias("del1g_overlay"),
            pl.lit(False).alias("iso1g_overlay"),
            # the photon-gun parent has no neutrino (its wc_truth_nuEnergy is the photon
            # energy and wc_truth_nuPdg is 22); replace with the true nu energy sampled
            # from the reference coherent simulation in compute_nc_coh_1g_reweighting,
            # and describe the event as an NC numu interaction.  create_rw_syst_df.py
            # uses this wc_truth_nuEnergy to borrow flux weights from nu_overlay events.
            pl.col("coherent_1g_true_nuEnergy").cast(pl.Float32).alias("wc_truth_nuEnergy"),
            pl.lit(14).cast(pl.Int32).alias("wc_truth_nuPdg"),
            pl.lit(False).alias("wc_truth_isCC"),
        ])
        .drop(["coherent_1g_true_nuEnergy"])
    )

    def _spread_coherent_run_periods(cdf):
        """Assign each appended coherent event ONE detailed_run_period and set its
        per-config net weight from the per-POT weight (see _spread_run_period_series)."""
        if cdf.height == 0:
            return cdf.with_columns([pl.lit(None, dtype=pl.Float32).alias(c["weight_col"])
                                     for c in weight_configs]).drop("coherent_1g_weight_per_pot")
        series, scales = _spread_run_period_series(cdf.height, pot_dic, weight_configs, seed)
        w_per_pot = cdf["coherent_1g_weight_per_pot"].cast(pl.Float64).to_numpy()
        series += [pl.Series(c["weight_col"], w_per_pot * scales[c["name"]], nan_to_null=True).cast(pl.Float32)
                   for c in weight_configs]
        return cdf.with_columns(series).drop("coherent_1g_weight_per_pot")

    print("  collecting coherent_1g rows...")
    coherent_1g_df = _spread_coherent_run_periods(coherent_1g_lf.collect())
    print(f"  produced {coherent_1g_df.height} coherent-1g rows")
    # these are copies of iso1g rows: reassign their signal categories (every category scheme has
    # a NC_coherent_1g_reweighted category) instead of keeping their parents'
    coherent_1g_df = add_signal_categories(coherent_1g_df)

    if is_lazy:
        return coherent_1g_df

    df = pl.concat([df, coherent_1g_df], how="diagonal_relaxed")
    del coherent_1g_df
    gc.collect()
    return df
