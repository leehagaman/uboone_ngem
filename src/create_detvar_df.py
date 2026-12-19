
import uproot
import numpy as np
import pandas as pd
import polars as pl
import os
import gc
import time
import argparse


from ntuple_variables.variables import wc_T_BDT_including_training_vars, wc_T_KINEvars_including_training_vars, wc_training_only_vars
from ntuple_variables.variables import wc_T_spacepoints_vars, wc_T_eval_vars, wc_T_pf_vars, wc_T_pf_data_vars, wc_T_eval_data_vars
from ntuple_variables.variables import blip_vars, pandora_vars, glee_vars, lantern_vars, vector_columns
from postprocessing import do_orthogonalization_and_POT_weighting, add_extra_true_photon_variables, do_spacepoint_postprocessing, add_signal_categories
from postprocessing import do_wc_postprocessing, do_pandora_postprocessing, do_lantern_postprocessing, do_combined_postprocessing, do_glee_postprocessing
from pelee_nue_selection import add_pelee_nue_selections
from postprocessing import add_afro_1mu1p_sel, _config_total_goal_pots, _compute_config_pot_dics, _orthogonalization_masks, orthogonalization_combined_mask
from coh_1g_reweighting import coherent_1g_bin_index
from blip_postprocessing import do_blip_postprocessing
from postprocessing import remove_vector_variables

from file_locations import data_files_location, intermediate_files_location
from check_ntuple_alignment import assert_ntuple_trees_aligned
from pot_and_trigger_numbers import expected_full_dataset_data_POT

from create_df import _arrays_filling_missing
from pi0_dalitz_reweighting import apply_pi0_dalitz_reweighting
from pion_fsi_reweighting import compute_pion_fsi_weights_from_arrays

from df_helpers import align_columns_for_concat, format_duration
from df_helpers import DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL, DETVAR_SCE_RECOMB2_VARTYPES, DETVAR_MATCH_KEYS
from memory_monitoring import start_memory_logger


def _filetype_from_filename(filename):
    """Infer the detvar filetype from a filename (string-only, no ROOT open)."""
    fn = filename.lower()
    if "nu_overlay" in fn:
        return "nu_overlay"
    if "nue_overlay" in fn:
        return "nue_overlay"
    if "dirt" in fn:
        return "dirt_overlay"
    if "ncdelta" in fn:
        return "ncdeltarad_overlay"
    if "nc_pi0" in fn or "ncpi0" in fn or "nc_pio" in fn or "ncpio" in fn:
        return "nc_pi0_overlay"
    if "ccpi0" in fn:
        return "numucc_pi0_overlay"
    if "delete_one_gamma" in fn or "del1g" in fn:
        return "delete_one_gamma_overlay"
    if "isotropic_one_gamma" in fn or "iso1g" in fn:
        return "isotropic_one_gamma_overlay"
    raise ValueError("Unknown filetype!", filename)


def _vartype_from_filename(filename):
    """Infer the detector-variation type from a filename (string-only, no ROOT open)."""
    fn = filename.lower()
    if "lya" in fn:
        return "LYAtt"
    if "lyd" in fn:
        return "LYDown"
    if "lyr" in fn:
        return "LYRayleigh"
    if "wmthetaxz" in fn:
        return "WireModThetaXZ"
    if "wmthetayz" in fn:
        return "WireModThetaYZ"
    if "wmx" in fn:
        return "WireModX"
    if "wmyz" in fn:
        return "WireModYZ"
    if "recomb2" in fn:
        return "Recomb2"
    if "sce" in fn:
        return "SCE"
    if "cv" in fn:
        return "CV"
    raise ValueError("Unknown vartype!", filename)


def _detailed_run_period_from_filename(filename):
    """Infer the DetVar detailed_run_period (e.g. "1", "3a", "3b_1mil", "4bcd") from a filename
    (string-only, no ROOT open)."""
    # the two run 3b CV files have no trailing run suffix; they get distinct periods so each
    # can be put in only its own CV group's weight config (see df_helpers.detvar_weight_col)
    if "_3b_1mil_" in filename:
        return "3b_1mil"
    elif "_3b_500k_" in filename:
        return "3b_500k"
    elif "13a" in filename.lower() and "3.root" in filename: # the run-3 part of the 13a detvar batch is run 3a only
        return "3a"
    elif "_cv_2_" in filename.lower(): # the run 2 nue_overlay CV file has no trailing run suffix ("..._cv_2_surprise_reco2_hist.root")
        return "2"
    elif "1.root" in filename:
        return "1"
    elif "2.root" in filename:
        return "2"
    elif "3.root" in filename:
        return "3"
    elif "4a.root" in filename:
        return "4a"
    elif "4b.root" in filename:
        return "4b"
    elif "4c.root" in filename:
        return "4c"
    elif "4d.root" in filename:
        return "4d"
    elif "4bcd.root" in filename:
        return "4bcd"
    # the v10_04_07_26 del1g/iso1g retuples name the combined run 4b/4c/4d file "..._hist_4.root"
    # (their "Run4abcd5" tag would otherwise match the "4a" substring check below)
    elif "_hist_4.root" in filename:
        return "4bcd"
    elif "5.root" in filename:
        return "5"
    elif "4a" in filename.lower(): # if the filename doesn't end with the run period, look for run strings in the file names
        return "4a"
    elif "run4b" in filename.lower():
        return "4b"
    elif "run4c" in filename.lower():
        return "4c"
    elif "run4d" in filename.lower():
        return "4d"
    elif "run4bcd" in filename.lower():
        return "4bcd"
    elif "run5" in filename.lower():
        return "5"
    else:
        raise ValueError("Invalid detailed run period!", filename)


def _get_file_metadata(filename, frac_events=1):
    """Open a ROOT file briefly to collect per-file metadata without reading branch data.

    Returns a dict with keys:
        filetype, vartype, detailed_run_period, file_POT, n_events,
        root_file_size_gb, curr_wc_T_BDT_including_training_vars, curr_wc_T_pf_vars
    """
    filetype = _filetype_from_filename(filename)

    if not filetype or filetype == '':
        raise ValueError(f"filetype is empty or None for filename: {filename}")

    vartype = _vartype_from_filename(filename)

    root_file_size_gb = os.path.getsize(f"{data_files_location}/{filename}") / 1024**3

    if not (0.0 < frac_events <= 1.0):
        raise ValueError("--frac_events/-f must be in the interval (0, 1].")

    f = uproot.open(f"{data_files_location}/{filename}")
    total_entries = f["wcpselection"]["T_eval"].num_entries
    n_events = total_entries if frac_events >= 1.0 else max(1, int(total_entries * frac_events))

    print(f"{total_entries=}, {frac_events=}, {n_events=}")

    # every per-event tree must be entry-aligned with T_eval (see check_ntuple_alignment.py)
    assert_ntuple_trees_aligned(f, filename)

    # this nanosecond timing variable only exists in the CV and merged files
    curr_wc_T_pf_vars = [var for var in wc_T_pf_vars if var != "evtTimeNS_cor"]

    # Some productions lack the WCPMTInfo* branches in T_BDTvars; detect that from the
    # tree itself rather than by filename (same logic as create_df.py).
    curr_wc_T_BDT_including_training_vars = wc_T_BDT_including_training_vars
    bdt_keys = set(f["wcpselection"]["T_BDTvars"].keys())
    missing_bdt_vars = [var for var in wc_T_BDT_including_training_vars if var not in bdt_keys]
    if missing_bdt_vars:
        if any("WCPMTInfo" not in var for var in missing_bdt_vars):
            raise KeyError(f"{filename}: T_BDTvars is missing non-WCPMTInfo branches: "
                           f"{[v for v in missing_bdt_vars if 'WCPMTInfo' not in v]}")
        print(f"    WARNING: {filename} has no WCPMTInfo branches in T_BDTvars, NOT LOADING "
              f"{len(missing_bdt_vars)} WCPMTInfo VARIABLES FOR {filetype} (they will be null)")
        curr_wc_T_BDT_including_training_vars = [var for var in wc_T_BDT_including_training_vars if var in bdt_keys]

    file_POT_total = np.sum(f["wcpselection"]["T_pot"].arrays("pot_tor875good", library="np")["pot_tor875good"])
    f.close()

    detailed_run_period = _detailed_run_period_from_filename(filename)

    file_POT = file_POT_total * frac_events

    return {
        "filetype": filetype,
        "vartype": vartype,
        "detailed_run_period": detailed_run_period,
        "file_POT": file_POT,
        "n_events": n_events,
        "root_file_size_gb": root_file_size_gb,
        "curr_wc_T_BDT_including_training_vars": curr_wc_T_BDT_including_training_vars,
        "curr_wc_T_pf_vars": curr_wc_T_pf_vars,
    }


def _load_chunk(filename, filetype, vartype, detailed_run_period, file_POT,
                curr_wc_T_BDT_including_training_vars, curr_wc_T_pf_vars,
                entry_start, entry_stop, **_):
    """Load events [entry_start, entry_stop) from a ROOT file and return a DataFrame.

    **_ absorbs unused metadata keys (n_events, root_file_size_gb) so callers can
    pass the full _get_file_metadata dict via **meta.
    """
    f = uproot.open(f"{data_files_location}/{filename}")
    slice_kwargs = {"entry_start": entry_start, "entry_stop": entry_stop}

    # loading Wire-Cell variables
    dic = {}
    dic.update(f["wcpselection"]["T_BDTvars"].arrays(curr_wc_T_BDT_including_training_vars, library="np", **slice_kwargs))
    dic.update(f["wcpselection"]["T_KINEvars"].arrays(wc_T_KINEvars_including_training_vars, library="np", **slice_kwargs))
    dic.update(f["wcpselection"]["T_spacepoints"].arrays(wc_T_spacepoints_vars, library="np", **slice_kwargs))
    dic.update(f["wcpselection"]["T_PFeval"].arrays(curr_wc_T_pf_vars, library="np", **slice_kwargs))
    dic.update(f["wcpselection"]["T_eval"].arrays(wc_T_eval_vars, library="np", **slice_kwargs))
    all_df = pd.DataFrame({col: arr.tolist() if arr.ndim != 1 else arr for col, arr in dic.items()}).add_prefix("wc_")
    del dic
    all_df["wc_file_POT"] = file_POT

    n_rows = len(all_df)

    # loading blip variables (blip variables already have the "blip_" prefix)
    dic = _arrays_filling_missing(f["nuselection"]["NeutrinoSelectionFilter"], blip_vars,
                                  slice_kwargs, n_rows, filename, "blip")
    blip_df = pd.DataFrame({col: arr.tolist() if arr.ndim != 1 else arr for col, arr in dic.items()})
    del dic
    all_df = pd.concat([all_df, blip_df], axis=1)
    del blip_df

    # loading pandora variables
    dic = _arrays_filling_missing(f["nuselection"]["NeutrinoSelectionFilter"], pandora_vars,
                                  slice_kwargs, n_rows, filename, "pandora")
    pandora_df = pd.DataFrame({col: arr.tolist() if arr.ndim != 1 else arr for col, arr in dic.items()}).add_prefix("pandora_")
    del dic
    all_df = pd.concat([all_df, pandora_df], axis=1)
    del pandora_df

    # hA2025 pion-FSI reweight, computed exactly as in create_df._load_chunk from the
    # nuselection generator truth (folded into the weights by apply_detvar_truth_reweights).
    # Skipped for the isotropic one-gamma gun, which has no GENIE interaction.
    if filetype != "isotropic_one_gamma_overlay":
        mcg = f["nuselection"]["NeutrinoSelectionFilter"].arrays(
            ["mc_generator_pdg", "mc_generator_mother", "mc_generator_rescatter",
             "mc_generator_statuscode", "mc_generator_E", "mc_generator_px",
             "mc_generator_py", "mc_generator_pz"], library="np", **slice_kwargs)
        hA2025_w, _ = compute_pion_fsi_weights_from_arrays(
            mcg["mc_generator_pdg"], mcg["mc_generator_mother"],
            mcg["mc_generator_rescatter"], mcg["mc_generator_statuscode"],
            mcg["mc_generator_E"], mcg["mc_generator_px"],
            mcg["mc_generator_py"], mcg["mc_generator_pz"])
        all_df["hA2025_pion_fsi_rw_weight"] = np.asarray(hA2025_w, dtype=np.float32)
        del mcg

    # loading gLEE variables
    dic = _arrays_filling_missing(f["singlephotonana"]["vertex_tree"], glee_vars,
                                  slice_kwargs, n_rows, filename, "glee vertex_tree")
    dic.update(_arrays_filling_missing(f["singlephotonana"]["eventweight_tree"], ["GTruth_gQ2"],
                                       slice_kwargs, n_rows, filename, "glee eventweight_tree"))
    glee_df = pd.DataFrame({col: arr.tolist() if arr.ndim != 1 else arr for col, arr in dic.items()}).add_prefix("glee_")
    del dic
    all_df = pd.concat([all_df, glee_df], axis=1)
    del glee_df

    # loading LANTERN variables
    dic = _arrays_filling_missing(f["lantern"]["EventTree"], lantern_vars,
                                  slice_kwargs, n_rows, filename, "lantern")
    lantern_df = pd.DataFrame({col: arr.tolist() if arr.ndim != 1 else arr for col, arr in dic.items()}).add_prefix("lantern_")
    del dic
    all_df = pd.concat([all_df, lantern_df], axis=1)
    del lantern_df

    del f

    # remove some of these prefixes, for things that should be universal
    all_df.rename(columns={"wc_run": "run", "wc_subrun": "subrun", "wc_event": "event"}, inplace=True)

    previous_num_events = all_df.shape[0]
    all_df = all_df.query("wc_kine_reco_Enu > 0").reset_index(drop=True)
    print(f"    kept {all_df.shape[0]}/{previous_num_events} events after preselection wc_kine_reco_Enu > 0")

    all_df["detailed_run_period"] = detailed_run_period
    all_df["filename"] = filename
    all_df["filetype"] = filetype
    all_df["vartype"] = vartype

    # nue_overlay: the nominal pipeline (create_df.add_nue_flux_sampling_weight)
    # reweights the intrinsic-nue flux sampling per file and postprocessing requires
    # the column for any nue_overlay rows.  DetVar does NOT apply that correction:
    # the covariance is a fractional (CV-var)/CV difference on RSE-matched events, so
    # the reweight would only slightly reshape the nue energy mix, and a per-file
    # computation here (after the reco preselection above) would give matched CV and
    # variation events different weights, faking a detector effect.  Unit weights
    # keep the column contract; the warning is printed per file in the main loop.
    if filetype == "nue_overlay":
        all_df["nue_flux_sampling_weight"] = np.float32(1.0)

    return all_df


def process_root_file(filename, frac_events=1):
    """Load an entire ROOT file as a single DataFrame. Thin wrapper around _get_file_metadata + _load_chunk."""
    start_time = time.time()
    print(f"loading {filename}...")
    meta = _get_file_metadata(filename, frac_events)
    all_df = _load_chunk(filename, entry_start=0, entry_stop=meta["n_events"], **meta)
    end_time = time.time()
    events_per_POT = all_df.shape[0] / (meta["file_POT"] / 1e19)
    progress_str = (
        f"\nloaded {meta['filetype']:<30}   Vartype {meta['vartype']:<12} Run {meta['detailed_run_period']:<4} "
        f"{all_df.shape[0]:>10,d} events {meta['file_POT']:>10.2e} POT "
        f"{events_per_POT:>6.2f} events / 1e19 POT "
        f"{meta['root_file_size_gb']:>6.2f} GB {end_time - start_time:>6.2f} s"
    )
    if frac_events < 1.0:
        progress_str += f" (f={frac_events})"
    print(progress_str)
    return meta["filetype"], meta["detailed_run_period"], meta["vartype"], all_df, meta["file_POT"]


def convert_iso1g_to_nc_coh_1g(all_df, pot_dic, weight_configs, iso1g_cv_generated):
    """Turn the isotropic_one_gamma_overlay DetVar rows into NC_coherent_1g_reweighted rows.

    In the nominal prediction the NC coherent 1g contribution is made of iso1g photon-gun
    events reweighted bin by bin in true (costheta, E_gamma) (coh_1g_reweighting.py), and
    the raw iso1g rows are never part of a prediction.  The DetVar iso1g samples are
    different photon-gun events, so instead of the run/subrun/event-keyed nominal weights
    this uses the per-bin table coh_1g_reweighting_bins.parquet.

    Like the nominal weights, the DetVar weights are defined per GENERATED event: bin b has
    nominal coherent rate R_b (events per POT) spread over its n_b nominal iso1g events (of
    N_nom generated in total).  The DetVar CV iso1g sample comes from the same photon gun,
    so of its N_gen generated (= loaded, before the wc_kine_reco_Enu > 0 preselection)
    events, N_gen * n_b / N_nom are expected in bin b, and each DetVar CV event in b gets

        weight = R_b * G / (N_gen * n_b / N_nom) = (R_b / n_b) * (N_nom / N_gen) * G,

    with G the config's total goal POT (the same normalization as
    apply_nc_coh_1g_reweighting).  The DetVar CV coherent total after preselection then
    matches the nominal preselected coherent total, up to the statistics of the two
    samples.  (Dividing R_b by the number of DetVar CV events left after the preselection
    instead, as was done before 2026-11-25, put the full generated rate onto the
    preselected events: ~2.7x too much coherent in DetVar.)  N_gen is counted per config
    over the run periods of the iso1g CV rows that config weights.

    Each variation event gets the weight of its RSE-matched CV event, so CV and variation
    differ only in reconstruction (like the other DetVar samples, whose CV and variation
    weights are identical).  Rows keep their own detailed_run_period, so the run mix
    follows the DetVar iso1g sample sizes.

    iso1g_cv_generated: {detailed_run_period: number of events loaded from that period's
    iso1g CV DetVar file before the preselection}.

    Weights are set only where the row already has a weight in that config, so the
    CV-group nulling (SCE/Recomb2 vs the rest) is kept.  Iso1g rows left with no weight
    in either config (empty-coherent bins, variations with no CV match) are dropped
    when the presel parquet is written (see _drop_unweighted_coherent_expr)."""
    is_iso = pl.col("filetype") == "isotropic_one_gamma_overlay"
    n_iso = all_df.select(is_iso.sum()).item()
    if n_iso == 0:
        print("no isotropic_one_gamma_overlay DetVar rows, so no NC_coherent_1g_reweighted DetVar rows")
        return all_df
    bins_path = f"{intermediate_files_location}/coh_1g_reweighting_bins.parquet"
    if not os.path.exists(bins_path):
        raise FileNotFoundError(f"{bins_path} is missing: it is written by compute_nc_coh_1g_reweighting "
                                "(create_df.py), which must run before create_detvar_df.py")
    print(f"converting {n_iso:,} iso1g DetVar rows into NC_coherent_1g_reweighted rows...")
    bin_table = pl.read_parquet(bins_path)
    if "n_iso1g_total" not in bin_table.columns:
        raise ValueError(f"{bins_path} has no n_iso1g_total column: it predates the generated-event "
                         "DetVar normalization, rerun create_df.py first")
    n_nom_total = int(bin_table["n_iso1g_total"][0])
    total_goal = _config_total_goal_pots(pot_dic, weight_configs)
    print(f"  per-config total goal POT: {total_goal}")
    print(f"  iso1g CV DetVar events loaded before preselection, per run period: {iso1g_cv_generated}")
    print(f"  nominal iso1g events: {n_nom_total:,}")

    rse = ["run", "subrun", "event"]
    light = (all_df.select([pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"), "filetype", "vartype",
                            "detailed_run_period"] + rse
                           + ["wc_true_leading_shower_costheta", "wc_true_leading_shower_energy"]
                           + [c["weight_col"] for c in weight_configs])
             .filter(pl.col("filetype") == "isotropic_one_gamma_overlay"))
    cos = light["wc_true_leading_shower_costheta"].to_numpy().astype(np.float64)
    energy = light["wc_true_leading_shower_energy"].to_numpy().astype(np.float64)
    finite = np.isfinite(cos) & np.isfinite(energy)
    if not finite.all():
        print(f"  WARNING: {int((~finite).sum()):,} iso1g DetVar rows have no finite true leading shower "
              "costheta/energy; they get no coherent weight")
    bin_idx = np.where(finite, coherent_1g_bin_index(np.nan_to_num(cos), np.nan_to_num(energy)), -1)
    light = light.with_columns(pl.Series("coherent_1g_bin", bin_idx.astype(np.int32)))

    cv = light.filter((pl.col("vartype") == "CV") & (pl.col("coherent_1g_bin") >= 0))
    if cv.select(rse).is_duplicated().any():
        raise ValueError("duplicate run/subrun/event among the iso1g DetVar CV rows; cannot match variations to them")
    cv_periods = set(cv["detailed_run_period"].unique().to_list())
    if cv_periods - set(iso1g_cv_generated):
        raise ValueError(f"iso1g DetVar CV rows in run periods {sorted(cv_periods - set(iso1g_cv_generated))} "
                         "with no recorded generated-event count")

    # nominal per-event per-POT weight in each bin, R_b / n_b
    per_bin = bin_table.select(
        "coherent_1g_bin",
        (pl.col("coherent_1g_rate_per_pot") / pl.col("n_iso1g_events")).alias("_nominal_weight_per_pot"))

    # per config: N_gen over the run periods whose iso1g CV rows this config weights, and the
    # resulting per-event weight (None where the CV row has no weight in this config)
    cv = cv.join(per_bin, on="coherent_1g_bin", how="left")
    cv_w_cols = []
    for c in weight_configs:
        wc = c["weight_col"]
        periods = sorted(cv.filter(pl.col(wc).is_not_null())["detailed_run_period"].unique().to_list())
        n_gen = sum(iso1g_cv_generated[p] for p in periods)
        if n_gen == 0:
            cv_w_cols.append(pl.lit(None, dtype=pl.Float64).alias(f"_coh_w_{wc}"))
            continue
        scale = n_nom_total / n_gen * total_goal[c["name"]]
        print(f"  {wc}: iso1g CV periods {periods}, N_gen = {n_gen:,}, N_nom / N_gen = {n_nom_total / n_gen:.4f}")
        cv_w_cols.append(
            pl.when(pl.col(wc).is_not_null())
            .then(pl.col("_nominal_weight_per_pot").fill_null(0.0) * scale)
            .otherwise(None).alias(f"_coh_w_{wc}"))
    cv_w = cv.select(rse + cv_w_cols + [pl.col("coherent_1g_bin").alias("_cv_bin")])

    light = light.join(cv_w, on=rse, how="left")
    for vartype, grp in light.group_by("vartype", maintain_order=True):
        n_w = grp["_cv_bin"].is_not_null().sum()
        n_bin_diff = grp.filter(pl.col("_cv_bin").is_not_null() & (pl.col("_cv_bin") != pl.col("coherent_1g_bin"))).height
        print(f"    {vartype[0]:<15} {grp.height:>9,} rows, {n_w:>9,} matched to their CV event"
              f" ({n_bin_diff:,} in a different true-kinematics bin than their CV event)")

    # weight per config: the CV event's coherent weight (zero in an empty coherent bin, null
    # with no CV match or outside this config's CV group); null/zero rows are dropped later
    new_cols = []
    for c in weight_configs:
        wc = c["weight_col"]
        w = np.full(all_df.height, np.nan)
        w[light["_row"].to_numpy()] = light[f"_coh_w_{wc}"].fill_null(np.nan).to_numpy()
        w = pl.Series(f"_coh_w_{wc}", w).fill_nan(None)
        new_cols.append(
            pl.when(is_iso)
            .then(pl.when(pl.col(wc).is_not_null() & (w > 0)).then(w).otherwise(None))
            .otherwise(pl.col(wc)).cast(all_df.schema[wc]).alias(wc))
    all_df = all_df.with_columns(new_cols)
    all_df = all_df.with_columns([
        pl.when(is_iso).then(pl.lit(False)).otherwise(pl.col(c)).alias(c)
        for c in ("normal_overlay", "del1g_overlay", "iso1g_overlay") if c in all_df.columns
    ] + [pl.when(is_iso).then(pl.lit("NC_coherent_1g_reweighted")).otherwise(pl.col("filetype")).alias("filetype")])
    total_rate = bin_table["coherent_1g_rate_per_pot"].sum()
    for c in weight_configs:
        cv_coh = all_df.filter((pl.col("filetype") == "NC_coherent_1g_reweighted") & (pl.col("vartype") == "CV"))
        tot_all = cv_coh[c["weight_col"]].sum()
        tot_presel = cv_coh.filter(pl.col("wc_kine_reco_Enu") > 0)[c["weight_col"]].sum()
        print(f"  NC coherent 1g DetVar CV total ({c['weight_col']}): {tot_presel:.4f} events after "
              f"wc_kine_reco_Enu > 0 ({tot_all:.4f} loaded); nominal generated total "
              f"{total_rate * total_goal[c['name']]:.4f}")
    return all_df


# ── Run-period coverage of the DetVar samples ───────────────────────────────────
# Not every DetVar sample exists in every run period (e.g. nu_overlay DetVar only for
# runs 1, 3, 4d and 5).  The POT weighting only weights a sample in the periods where it
# has a CV file, so truth classes covered only by a sparse sample would be
# under-represented relative to classes with a complete dedicated sample, skewing the
# composition the fractional DetVar covariance is averaged over.
# apply_detvar_run_period_coverage_scaling gives each uncovered normalizing run period's
# goal POT to the covered periods of the same detector era, using the finest era
# grouping that has a covered period (then coarser ones).
DETVAR_ERA_LEVELS = [
    {"1": "1", "2": "2", "3": "3", "4a": "4", "4nota": "4", "5": "5"},
    {"1": "1", "2": "2-3", "3": "2-3", "4a": "4", "4nota": "4", "5": "5"},
    {"1": "1-3", "2": "1-3", "3": "1-3", "4a": "4-5", "4nota": "4-5", "5": "4-5"},
    {"1": "all", "2": "all", "3": "all", "4a": "all", "4nota": "all", "5": "all"},
]
# truth class -> the samples (pot_dic filetypes) that can provide it (see
# postprocessing._orthogonalization_masks)
DETVAR_CLASS_SAMPLES = {
    "nc_delta_rad": ["nu_overlay", "ncdeltarad_overlay"],
    "nc_1pi0": ["nu_overlay", "nc_pi0_overlay"],
    "nue_cc": ["nu_overlay", "nue_overlay"],
    "numucc_pi0": ["nu_overlay", "numucc_pi0_overlay"],
    "nu_overlay_other": ["nu_overlay"],
    "nc_coherent_1g": ["isotropic_one_gamma_overlay"],
}


def _detvar_truth_class_expr():
    masks = _orthogonalization_masks()
    return (
        pl.when(pl.col("filetype") == "NC_coherent_1g_reweighted").then(pl.lit("nc_coherent_1g"))
        .when(masks["ncdeltarad_overlay_true_nc_delta_rad"] | masks["nu_overlay_true_nc_delta_rad"]).then(pl.lit("nc_delta_rad"))
        .when(masks["nc_pi0_overlay_true_nc_1pi0"] | masks["nu_overlay_true_nc_1pi0"]).then(pl.lit("nc_1pi0"))
        .when(masks["nue_overlay_true_nue_cc"] | masks["nu_overlay_true_nue_cc"]).then(pl.lit("nue_cc"))
        .when(masks["numucc_pi0_overlay_true_numucc_pi0"] | masks["nu_overlay_true_numucc_pi0"]).then(pl.lit("numucc_pi0"))
        .when(masks["nu_overlay_other"]).then(pl.lit("nu_overlay_other"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )


def detvar_run_period_coverage_factors(pot_dic, config):
    """{(truth class, normalizing_run_period): weight factor} for one DetVar weight config.

    A normalizing run period is covered for a class if any of the class's samples has a
    CV file (a pot_dic entry) mapped to it by this config.  Each uncovered period's goal
    POT is shared among the covered periods of its era (finest DETVAR_ERA_LEVELS level
    with a covered period) in proportion to their goal POT, so a covered period q gets
    factor 1 + sum_u goal(u) / goal(covered periods in u's era).  This assumes a missing
    period looks like the covered periods of the same era, in both event rate per POT
    and detector-variation effect."""
    _, goal, _ = _compute_config_pot_dics(pot_dic, config)
    rpm = config["run_period_map"]
    factors = {}
    for cls, samples in DETVAR_CLASS_SAMPLES.items():
        covered = {rpm[drp] for (ft, drp) in pot_dic if ft in samples and drp in rpm}
        f = {p: 1.0 for p in covered}
        for u in goal:
            if u in covered or goal[u] <= 0:
                continue
            for level in DETVAR_ERA_LEVELS:
                group = [q for q in covered if level[q] == level[u]]
                if group:
                    group_goal = sum(goal[q] for q in group)
                    for q in group:
                        f[q] += goal[u] / group_goal
                    break
        for p, v in f.items():
            factors[(cls, p)] = v
    return factors


def apply_detvar_run_period_coverage_scaling(all_df, pot_dic, weight_configs):
    """Scale each DetVar weight column by detvar_run_period_coverage_factors, per truth
    class and normalizing run period, so every class represents the full goal exposure
    (see the comment above DETVAR_ERA_LEVELS).  Must run after the POT weighting and
    convert_iso1g_to_nc_coh_1g (it uses the normalizing_run_period_<config> columns and
    the NC_coherent_1g_reweighted filetype)."""
    print("scaling DetVar weights for run-period coverage (per truth class and detector era)...")
    all_df = all_df.with_columns(_detvar_truth_class_expr().alias("_detvar_class"))
    for c in weight_configs:
        wc, nrp_col = c["weight_col"], f"normalizing_run_period_{c['name']}"
        factors = detvar_run_period_coverage_factors(pot_dic, c)
        for cls in DETVAR_CLASS_SAMPLES:
            row = {p: round(v, 4) for (k, p), v in sorted(factors.items()) if k == cls}
            print(f"  {wc} {cls:<17} {row}")
        n_unclassified = all_df.filter(pl.col(wc).is_not_null() & pl.col("_detvar_class").is_null()).height
        if n_unclassified:
            raise ValueError(f"{n_unclassified} weighted DetVar rows have no truth class for the run-period "
                             "coverage scaling (a filetype missing from DETVAR_CLASS_SAMPLES?)")
        fac_df = pl.DataFrame({"_detvar_class": [k for (k, _) in factors],
                               nrp_col: [p for (_, p) in factors],
                               "_cov_factor": list(factors.values())},
                              schema={"_detvar_class": pl.String, nrp_col: all_df.schema[nrp_col],
                                      "_cov_factor": pl.Float64})
        # join only the key columns: a join on all_df would copy every column
        all_df = all_df.with_columns(
            all_df.select("_detvar_class", nrp_col)
            .join(fac_df, on=["_detvar_class", nrp_col], how="left", maintain_order="left")["_cov_factor"]
        )
        missing = all_df.filter(pl.col(wc).is_not_null() & pl.col("_cov_factor").is_null())
        if missing.height:
            raise ValueError(f"{missing.height} weighted DetVar rows in {wc} have no coverage factor: "
                             f"{missing.group_by('_detvar_class', nrp_col).len().to_dicts()}")
        all_df = all_df.with_columns((pl.col(wc) * pl.col("_cov_factor")).cast(all_df.schema[wc]).alias(wc)).drop("_cov_factor")
    return all_df.drop("_detvar_class")


def apply_detvar_truth_reweights(all_df, weight_cols):
    """Fold the hA2025 pion-FSI and pi0 Dalitz reweights into the DetVar weight columns,
    as create_df does for the nominal per-config weights.

    Both factors depend only on generator truth, so RSE-matched CV and variation events
    get the same factor and no detector effect is faked; they change the class mix the
    fractional DetVar effect is averaged over to match the nominal prediction.
    hA2025_pion_fsi_rw_weight is computed in _load_chunk for every GENIE DetVar file; the
    isotropic one-gamma gun has none (as in create_df), so its rows and the
    NC_coherent_1g_reweighted rows built from them get 1.0.  Any other row without it is
    an error."""
    no_genie = pl.col("filetype").is_in(["isotropic_one_gamma_overlay", "NC_coherent_1g_reweighted"])
    if "hA2025_pion_fsi_rw_weight" not in all_df.columns:
        all_df = all_df.with_columns(pl.lit(None, dtype=pl.Float32).alias("hA2025_pion_fsi_rw_weight"))
    missing = all_df.filter(pl.col("hA2025_pion_fsi_rw_weight").is_null() & ~no_genie)
    if missing.height:
        raise ValueError(f"{missing.height} GENIE DetVar rows have no hA2025_pion_fsi_rw_weight: "
                         f"{missing.group_by('filetype', 'detailed_run_period').len().to_dicts()}")
    all_df = all_df.with_columns(
        pl.when(no_genie).then(pl.lit(1.0)).otherwise(pl.col("hA2025_pion_fsi_rw_weight"))
        .cast(pl.Float32).alias("hA2025_pion_fsi_rw_weight"))
    all_df = apply_pi0_dalitz_reweighting(all_df, make_plots=False)
    for wc in weight_cols:
        before = all_df[wc].sum()
        all_df = all_df.with_columns(
            (pl.col(wc) * pl.col("pi0_dalitz_reweight_weight") * pl.col("hA2025_pion_fsi_rw_weight"))
            .cast(all_df.schema[wc]).alias(wc))
        print(f"  {wc}: total {before:.1f} -> {all_df[wc].sum():.1f} after the hA2025 and pi0 Dalitz reweights")
    return all_df


def _drop_unweighted_coherent_expr():
    """Keep-expression dropping NC_coherent_1g_reweighted DetVar rows with no weight in
    either CV group (see convert_iso1g_to_nc_coh_1g)."""
    return ~((pl.col("filetype") == "NC_coherent_1g_reweighted")
             & pl.col(DETVAR_WEIGHT_COL).is_null() & pl.col(DETVAR_SCE_RECOMB2_WEIGHT_COL).is_null())


if __name__ == "__main__":
    main_start_time = time.time()
    
    parser = argparse.ArgumentParser(description="Create merged dataframe from SURPRISE 4b ROOT files")
    parser.add_argument("-f", "--frac_events", type=float, default=1.0,
                        help="Fraction of events (and POT) to load from each file, in (0,1]. Default: 1.0")
    parser.add_argument("-m", "--memory_logger", action="store_true", default=False,
                        help="Start a memory logger thread")
    parser.add_argument("--just_one_file", action="store_true", default=False,
                        help="Only process one file for debugging purposes")
    parser.add_argument("--chunk_size", type=int, default=100_000,
                        help="Number of events per chunk when reading ROOT files. Default: 100000")
    args = parser.parse_args()

    if args.memory_logger:
        start_memory_logger(10)

    if args.frac_events < 1.0:
        print(f"Loading {args.frac_events} fraction of events from each file")

    for file in os.listdir(intermediate_files_location):
        if ((file.startswith("curr_detvar_df_pl_") and file.endswith(".parquet")) or
                (file.startswith("chunk_detvar_") and file.endswith(".parquet")) or
                file == "detvar_presel_df_train_vars.parquet"):
            os.remove(f"{intermediate_files_location}/{file}")
    print("Deleted intermediate parquet files")

    print(f"Starting loop over root files (chunk_size={args.chunk_size:,})...")

    filenames = os.listdir(data_files_location)
    filenames.sort()
    # sorting these puts an NC Pi0 overlay first, which will have all the WCPMTInfo and truth variables present,
    # so it can be used to add columns to future dataframes with missing values

    pot_dic = {}
    iso1g_cv_generated = {}

    for file_num, filename in enumerate(filenames):

        if args.just_one_file and "checkout_MCC9.10_Run4c4d5_v10_04_07_13_BNB_NCpi0_overlay_surprise_reco2_hist_4c.root" not in filename:
            continue

        if "UNUSED" in filename or "older_downloads" in filename:
            continue

        if "nfs000000150070ba7d00000751" in filename: # TEMPORARY: weird file in directory now
            continue

        if not "detvar" in filename.lower():
            continue

        print(f"loading {filename}...")
        file_start_time = time.time()

        meta = _get_file_metadata(filename, frac_events=args.frac_events)
        filetype = meta["filetype"]
        vartype = meta["vartype"]
        detailed_run_period = meta["detailed_run_period"]
        file_POT = meta["file_POT"]
        n_events = meta["n_events"]

        if vartype == "CV":
            key = (filetype, detailed_run_period)
            if key in pot_dic:
                raise ValueError(f"Duplicate CV POT key {key} -- two CV files share a detailed_run_period, give them distinct ones (like 3b_1mil/3b_500k)")
            pot_dic[key] = file_POT
            if filetype == "isotropic_one_gamma_overlay":
                # generated-sample size for the coherent DetVar normalization
                # (convert_iso1g_to_nc_coh_1g): every loaded event, before the
                # wc_kine_reco_Enu > 0 preselection in _load_chunk
                iso1g_cv_generated[detailed_run_period] = n_events

        n_chunks = (n_events + args.chunk_size - 1) // args.chunk_size
        chunk_parquet_paths = []

        for chunk_idx, chunk_start in enumerate(range(0, n_events, args.chunk_size)):
            chunk_stop = min(chunk_start + args.chunk_size, n_events)
            print(f"  chunk {chunk_idx + 1}/{n_chunks}: events {chunk_start}-{chunk_stop}...")

            curr_df = _load_chunk(filename, entry_start=chunk_start, entry_stop=chunk_stop, **meta)

            print("  doing post-processing that requires vector variables...")

            curr_df = do_wc_postprocessing(curr_df)
            curr_df = add_extra_true_photon_variables(curr_df)
            curr_df = do_spacepoint_postprocessing(curr_df)
            curr_df = do_pandora_postprocessing(curr_df)
            curr_df = do_blip_postprocessing(curr_df)
            curr_df = do_lantern_postprocessing(curr_df)
            curr_df = do_glee_postprocessing(curr_df)
            curr_df = add_afro_1mu1p_sel(curr_df)
            curr_df = add_pelee_nue_selections(curr_df)

            curr_df = remove_vector_variables(curr_df)

            # converting to polars
            curr_df_pl = pl.from_pandas(curr_df)
            del curr_df

            # Validate filetype column after conversion to polars
            filetype_values = curr_df_pl["filetype"].unique().to_list()
            if '' in filetype_values or None in filetype_values:
                empty_count = curr_df_pl.filter(pl.col("filetype") == '').height
                null_count = curr_df_pl.filter(pl.col("filetype").is_null()).height
                if empty_count > 0 or null_count > 0:
                    raise ValueError(f"filetype column has empty/null values after polars conversion for {filename} chunk {chunk_idx}: {empty_count} empty, {null_count} null")

            curr_df_pl = curr_df_pl.with_columns([pl.col(pl.Float64).cast(pl.Float32)])
            curr_df_pl = curr_df_pl.with_columns([pl.col(pl.Int32).cast(pl.Int64)])

            chunk_path = f"{intermediate_files_location}/chunk_detvar_{file_num}_{chunk_idx}.parquet"
            curr_df_pl.write_parquet(chunk_path)
            chunk_parquet_paths.append(chunk_path)
            del curr_df_pl

        # combine chunks into the per-file parquet
        parquet_path = f"{intermediate_files_location}/curr_detvar_df_pl_{file_num}.parquet"
        if len(chunk_parquet_paths) == 1:
            os.rename(chunk_parquet_paths[0], parquet_path)
            print("single chunk, renamed to final parquet")
        else:
            print(f"combining {len(chunk_parquet_paths)} chunks into {parquet_path}...")
            pl.concat(
                [pl.read_parquet(p) for p in chunk_parquet_paths],
                how="diagonal_relaxed",
            ).write_parquet(parquet_path)
            for p in chunk_parquet_paths:
                os.remove(p)
        print(f"curr_detvar_df_pl size: {os.path.getsize(parquet_path) / 1e9:.2f} GB (on disk)")
        print("saved to parquet file")

        file_end_time = time.time()
        events_per_POT = n_events / (file_POT / 1e19)
        progress_str = (
            f"\nloaded {filetype:<30}   Vartype {vartype:<12} Run {detailed_run_period:<4} "
            f"{n_events:>10,d} events {file_POT:>10.2e} POT "
            f"{events_per_POT:>6.2f} events / 1e19 POT "
            f"{meta['root_file_size_gb']:>6.2f} GB {file_end_time - file_start_time:>6.2f} s"
        )
        if args.frac_events < 1.0:
            progress_str += f" (f={args.frac_events})"
        print(progress_str)

    print("loading polars dataframes from parquet files...")

    detvar_parts = sorted([
        f"{intermediate_files_location}/{file}"
        for file in os.listdir(intermediate_files_location)
        if file.startswith("curr_detvar_df_pl_") and file.endswith(".parquet")
    ])
    print(f"Found {len(detvar_parts)} per-file detvar parquets")

    # Stream the union concat to disk instead of reading every per-file df into a list
    # and pl.concat()-ing them (which holds the whole dataset twice -- once in the list,
    # once in the concat result).  diagonal_relaxed unions differing schemas with
    # null-fill (replacing align_columns_for_concat), and reading the single combined
    # parquet back gives one defragged df at ~1x peak.  The filetype validation below
    # (after concat) still catches any empty/null filetype.
    # The orthogonalization mask and the Int64->Int32 / Float64->Float32 downcast are applied in
    # this stream too, so the df is never held in memory with the rows the orthogonalization drops
    # or at 64-bit width (the ~25M-row df is ~200 GB even so).  The mask only uses raw ntuple
    # columns, read here from the per-file parquets before the filetype corruption described below.
    _temp_detvar_path = f"{intermediate_files_location}/_temp_detvar_all_df.parquet"
    _lf = pl.concat([pl.scan_parquet(p) for p in detvar_parts], how="diagonal_relaxed")
    _schema = _lf.collect_schema()
    _lf = _lf.filter(orthogonalization_combined_mask()).with_columns(
        [pl.col(c).cast(pl.Float32) for c, dt in _schema.items() if dt == pl.Float64]
        + [pl.col(c).clip(-2147483648, 2147483647).cast(pl.Int32) for c, dt in _schema.items() if dt == pl.Int64]
    )
    _lf.sink_parquet(_temp_detvar_path)
    gc.collect()
    all_df = pl.read_parquet(_temp_detvar_path)
    os.remove(_temp_detvar_path)
    gc.collect()
    # the streamed filter must keep exactly the rows the mask keeps in each per-file parquet
    _n_expected = sum(pl.scan_parquet(p).select(orthogonalization_combined_mask().sum()).collect().item()
                      for p in detvar_parts)
    if all_df.height != _n_expected:
        raise ValueError(f"the streamed concat kept {all_df.height} rows, but the orthogonalization mask "
                         f"keeps {_n_expected} rows of the per-file parquets")
    print(f"kept {all_df.height} rows after the orthogonalization mask")
    print(f"all_df size: {all_df.estimated_size() / 1e9:.2f} GB")
    
    # Repair filetype/vartype after the streaming concat.  sink_parquet can corrupt
    # low-cardinality String columns via dictionary encoding, turning some values into
    # '' (the same issue create_df.py repairs for filetype -- here it also hit vartype,
    # which was previously unchecked and silently produced empty-vartype events).  Both
    # are derivable from the filename, so re-infer any '' / null values from it.
    for _col, _infer in (("filetype", _filetype_from_filename), ("vartype", _vartype_from_filename)):
        _bad_mask = pl.col(_col).is_null() | (pl.col(_col) == "")
        _bad = all_df.filter(_bad_mask).height
        if _bad > 0:
            print(f"WARNING: {_bad} rows have empty/null {_col} after streaming concat -- re-inferring from filename")
            _fixed = pl.Series(_col, [
                v if (v is not None and v != "") else _infer(fn)
                for v, fn in zip(all_df[_col].to_list(), all_df["filename"].to_list())
            ])
            all_df = all_df.with_columns(_fixed)
            if all_df.filter(_bad_mask).height > 0:
                raise ValueError(f"{_col} still has empty/null values after re-inference!")

    for file in os.listdir(intermediate_files_location):
        if file.startswith("curr_detvar_df_pl_") and file.endswith(".parquet"):
            os.remove(f"{intermediate_files_location}/{file}")
    print("Deleted intermediate curr_detvar_df_pl*.parquet files")

    if all_df.is_empty():
        raise ValueError("No events in the dataframe!")
    
    print(f"all_df.height={all_df.height}")

    print("doing post-processing that doesn't require vector variables using polars...")

    all_df = do_combined_postprocessing(all_df)

    # Downcast Float64->Float32 and Int64->Int32 (as create_df.py does).  DetVar carries
    # the full WC training vars, so at ~3.7M events the Float64 df is ~80 GB; halving it
    # keeps the resident df (and the final write) well under memory, and matches the
    # nominal all_df dtypes that the detvar covariance compares against.  Converted in
    # column batches so we never hold a full second copy of the df at once.
    print("Converting dtypes to reduce memory usage...")
    int32_min, int32_max = -2147483648, 2147483647
    float64_cols = [c for c, dt in all_df.schema.items() if dt == pl.Float64]
    int64_cols   = [c for c, dt in all_df.schema.items() if dt == pl.Int64]
    print(f"  converting {len(float64_cols)} Float64->Float32, {len(int64_cols)} Int64->Int32")
    for i in range(0, len(float64_cols), 50):
        all_df = all_df.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols[i:i + 50]])
        gc.collect()
    for i in range(0, len(int64_cols), 50):
        all_df = all_df.with_columns([pl.col(c).clip(int32_min, int32_max).cast(pl.Int32) for c in int64_cols[i:i + 50]])
        gc.collect()

    # DetVar has no beam-on data, so each normalizing run period is scaled to the
    # expected full-dataset data POT (the same explicit goal_pot as the nominal
    # "full_pred" config).  This makes the run-period mix of the DetVar CV data-like,
    # and keeps the relative nu_overlay / nue_overlay weighting right within a period
    # (both are scaled to the same goal; the summed-POT denominators for the shared
    # true-nueCC class are handled by the orthogonalization).  An explicit goal also
    # means a period that has nue_overlay but no nu_overlay DetVar (e.g. run 2) still
    # gets a non-zero weight; postprocessing raises if any weighted period ends up with
    # a zero goal POT.  The truth classes those periods miss are made up afterwards by
    # apply_detvar_run_period_coverage_scaling.
    #
    # There is one weight config per DetVar CV group (see df_helpers.detvar_weight_col):
    # each event's weight is goal POT / the POT of the CV files in its own group, so a
    # run period's weight is right relative to the other run periods.  Pooling both run
    # 3b CVs into one run 3 denominator would under-weight run 3 (by ~31% for the main
    # group and ~66% for SCE/Recomb2).  Each config leaves out the other group's run 3b
    # CV period, which gives those rows a null weight in this config.
    shared_run_period_map = {
        "1": "1", "2": "2", "3": "3", "3a": "3", "4a": "4a",
        "4b": "4nota", "4c": "4nota", "4d": "4nota", "4bcd": "4nota", "5": "5",
    }
    shared_config = dict(goal_pot=expected_full_dataset_data_POT, goal_pot_filetypes=None,
                         total_pot=None, exclude_filetypes=[])
    detvar_weight_configs = [
        dict(name="detvar", weight_col=DETVAR_WEIGHT_COL,
             run_period_map={**shared_run_period_map, "3b_1mil": "3"}, **shared_config),
        dict(name="detvar_sce_recomb2", weight_col=DETVAR_SCE_RECOMB2_WEIGHT_COL,
             run_period_map={**shared_run_period_map, "3b_500k": "3"}, **shared_config),
    ]
    # DELIBERATE APPROXIMATION: the DetVar weights do NOT include the runs 1-3 rootino
    # correction (apply_rootino_correction) that the nominal prediction applies.  It is a
    # ~1-2% composition change; the DetVar covariance is a fractional CV-vs-variation
    # difference on RSE-matched events, so it would only slightly change the sample mix the
    # fractional detector effect is averaged over.  The hA2025 pion-FSI and pi0 Dalitz
    # reweights ARE applied (apply_detvar_truth_reweights below): hA2025 alone moves the
    # numuCC 1pi0 rate by ~22% and NC 1pi0 by ~5%, too large to ignore.
    print("NOTE: DetVar weights ignore the runs 1-3 rootino correction applied in the nominal "
          "prediction (deliberate approximation)")
    all_df = do_orthogonalization_and_POT_weighting(all_df, pot_dic, detvar_weight_configs)

    # each variation only gets the weight of its own CV group (the configs above weight
    # every row in their run periods, including the other group's variations)
    is_sce_recomb2 = pl.col("vartype").is_in(DETVAR_SCE_RECOMB2_VARTYPES)
    is_cv = pl.col("vartype") == "CV"
    all_df = all_df.with_columns([
        pl.when(is_sce_recomb2).then(None).otherwise(pl.col(DETVAR_WEIGHT_COL)).alias(DETVAR_WEIGHT_COL),
        pl.when(is_sce_recomb2 | is_cv).then(pl.col(DETVAR_SCE_RECOMB2_WEIGHT_COL)).otherwise(None)
            .alias(DETVAR_SCE_RECOMB2_WEIGHT_COL),
    ])

    # the weighting adds new Float64 columns; downcast them too
    new_float64_cols = [c for c, dt in all_df.schema.items() if dt == pl.Float64]
    if new_float64_cols:
        all_df = all_df.with_columns([pl.col(c).cast(pl.Float32) for c in new_float64_cols])
        gc.collect()

    # iso1g DetVar rows -> NC_coherent_1g_reweighted rows (the raw iso1g sample is not part
    # of any prediction, so none of its rows are kept with their POT weights)
    all_df = convert_iso1g_to_nc_coh_1g(all_df, pot_dic, detvar_weight_configs, iso1g_cv_generated)
    gc.collect()

    # give every truth class the full goal exposure despite run periods without DetVar
    # files for its samples (per-era approximation, see DETVAR_ERA_LEVELS)
    all_df = apply_detvar_run_period_coverage_scaling(all_df, pot_dic, detvar_weight_configs)
    gc.collect()

    # same hA2025 pion-FSI and pi0 Dalitz factors as the nominal prediction
    all_df = apply_detvar_truth_reweights(all_df, (DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL))
    gc.collect()

    all_df = add_signal_categories(all_df)

    # duplicate checks, done in polars to avoid materializing a multi-million-row Python
    # string list.  Within each CV group, every (filetype, run, subrun, event) must appear
    # at most once per vartype, so CV-variation matching on those keys is unambiguous.
    # (The two run 3b CVs share most of their run/subrun/event numbers, but they are in
    # different groups.)
    for weight_col in (DETVAR_WEIGHT_COL, DETVAR_SCE_RECOMB2_WEIGHT_COL):
        # lazy, so only the key columns are filtered (an eager filter copies every column)
        n_dups = (all_df.lazy().filter(pl.col(weight_col).is_not_null())
                  .select(pl.struct(["vartype"] + DETVAR_MATCH_KEYS).is_duplicated().sum()).collect().item())
        if n_dups > 0:
            raise ValueError(f"Duplicate vartype/filetype/run/subrun/event within the {weight_col} DetVar group! ({n_dups} rows)")

    print(f"saving {intermediate_files_location}/detvar_presel_df_train_vars.parquet...", end="", flush=True)
    start_time = time.time()
    # stream the filtered write straight to disk: no separate presel_df copy and no
    # write-buffer spike on top of the full df (that spike was OOM-ing during write_parquet)
    all_df.lazy().filter((pl.col("wc_kine_reco_Enu") > 0) & _drop_unweighted_coherent_expr()).sink_parquet(
        f"{intermediate_files_location}/detvar_presel_df_train_vars.parquet"
    )
    end_time = time.time()
    file_size_gb = os.path.getsize(f"{intermediate_files_location}/detvar_presel_df_train_vars.parquet") / 1024**3
    print(f"done, {file_size_gb:.2f} GB, {format_duration(end_time - start_time)}")

    main_end_time = time.time()
    print(f"Total time to create the dataframes: {format_duration(main_end_time - main_start_time)}")
