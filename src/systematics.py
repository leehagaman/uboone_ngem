import numpy as np
import os
import hashlib
from tqdm import tqdm
import polars as pl
from .file_locations import intermediate_files_location, covariance_cache_location
from .df_helpers import get_vals, detvar_weight_col, DETVAR_MATCH_KEYS

# The GENIE tune CV weight column the stored universes are relative to (universe 0 of every
# tune-scaled knob).  Keep in sync with postprocessing.GENIE_CV_WEIGHT_COL (not imported:
# this module uses package-relative imports, postprocessing.py absolute ones).
GENIE_CV_WEIGHT_COL = "pandora_weightTune"

from scipy.special import erfinv, erfcinv, erfc
from scipy.stats import chi2
from scipy.stats import poisson


def chi2_decomposition(diff, cov):
    # see https://journals.aps.org/prd/abstract/10.1103/PhysRevD.111.092010, equation 6

    cov_inv = np.linalg.inv(cov)
    simple_chi2 = diff @ cov_inv @ diff

    eigenvalues, eigenvectors = np.linalg.eig(cov)
    epsilon_values = []
    for eigenvalue, eigenvector in zip(eigenvalues, eigenvectors.T):
        transformed_diff = diff @ eigenvector
        epsilon = transformed_diff / np.sqrt(eigenvalue)
        epsilon_values.append(epsilon)
    epsilon_values = np.array(epsilon_values)

    summed_decomp_chi2 = sum(epsilon_values**2)

    if not np.isclose(summed_decomp_chi2, simple_chi2):
        raise ValueError(f"Summed decomposition chi2 {summed_decomp_chi2} is not close to simple chi2 {simple_chi2}")

    return epsilon_values
    

def get_significance(chisquare, ndf, printout=False):
    # probability of getting a more extreme result
    p_value = 1. - chi2.cdf(chisquare, ndf)
    sigma = np.sqrt(2.) * erfcinv(p_value)
    return p_value, sigma

def get_significance_from_p_value(p_value):
    sigma = np.sqrt(2.) * erfcinv(p_value)
    return sigma

def get_poisson_significance(measured, expected):
    # probability of getting an equal or more extreme result
    p_value = 1. - poisson.cdf(measured - 0.001, expected)
    sigma = np.sqrt(2.) * erfinv(1. - p_value)
    return p_value, sigma


def get_data_stat_cov(data_counts, pred_counts, method="pearson"):
    if method == "pearson":
        return np.diag(pred_counts)
    elif method == "neyman":
        return np.diag(data_counts)
    elif method == "cnp":
        # see https://github.com/BNLIF/LEEana/blob/58ee2a420d3e6b864f2eefb96181b10f404d6c39/plot_script/plot_check_gof.C#L594
        # see equation 14 of https://arxiv.org/pdf/1903.07185
        num_bins = len(pred_counts)
        diag_cov = np.zeros(num_bins)
        for bin_i in range(num_bins):
            if data_counts[bin_i] == 0 and pred_counts[bin_i] == 0:
                diag_cov[bin_i] = 1e9
            elif pred_counts[bin_i] > 0:
                diag_cov[bin_i] = 3 / (1 / data_counts[bin_i] + 2 / pred_counts[bin_i])
        return np.diag(diag_cov)
    else:
        raise ValueError(f"Invalid data stat cov method: {method}")


def get_pred_stat_cov(pred_vals, pred_weights, bins):
    diag_cov = np.zeros(len(bins) - 1)
    for bin_i in range(len(bins) - 1):
        pred_weights_in_bin = pred_weights[(pred_vals >= bins[bin_i]) & (pred_vals < bins[bin_i+1])]
        diag_cov[bin_i] = np.sum(pred_weights_in_bin**2)
    return np.diag(diag_cov)


def create_cov_matrix(unisim_hists, cv_hist, manual_uni_count=None):
    # Similar to np.cov, but manually setting the number of universes to divide by
    # In some of the unisims, one of the universes is actually the CV. In these cases, 
    # we need to divide by the number of universes minus one.
    curr_cov = np.zeros((len(unisim_hists), len(unisim_hists)))
    for uni_i in range(unisim_hists.shape[1]):
        diff = np.array(unisim_hists[:,uni_i]) - np.array(cv_hist)
        curr_cov += np.outer(diff, diff)

    if manual_uni_count is None:
        uni_count = unisim_hists.shape[1]
    else:
        uni_count = manual_uni_count

    return curr_cov / uni_count


def create_universe_histograms(vals, bins, sys_weight_arrs, other_weights, description="", quiet=False,
                               chunk_size=50):
    # sys_weight_arrs is an object array from .to_numpy() on a Polars List column:
    # shape (n_events,), each element a 1D float array of length n_universes.
    # We process universes in chunks of chunk_size to avoid a single large allocation
    # (e.g. flux_all: 1000 universes × 1.87M events × 4 bytes = 7.5 GB if stacked at once).

    num_bins = len(bins) - 1
    num_unis = len(sys_weight_arrs[0])

    # finding the bin indices once, rather than a thousand times for each weight
    bin_indices = np.searchsorted(bins, vals, side='right') - 1

    # removing events outside of the bins
    valid = (bin_indices >= 0) & (bin_indices < len(bins) - 1)
    bin_indices = bin_indices[valid]
    sys_weight_arrs = sys_weight_arrs[valid]
    other_weights = other_weights[valid]

    hists = np.zeros((num_bins, num_unis))

    for chunk_start in tqdm(range(0, num_unis, chunk_size), desc=f"Creating {description} universe histograms", disable=quiet, mininterval=10):
        chunk_end = min(chunk_start + chunk_size, num_unis)
        chunk = np.array([arr[chunk_start:chunk_end] for arr in sys_weight_arrs], dtype=np.float32)
        # replacing nan, inf, negative, or large weights with 1, the same way as we did for the CV in postprocessing.py
        chunk = np.nan_to_num(chunk, nan=1, posinf=1, neginf=1)
        chunk[chunk > 30] = 1
        chunk[chunk < 0] = 1
        for i, uni_weights in enumerate(chunk.T):
            hists[:, chunk_start + i] = np.bincount(bin_indices, weights=uni_weights.astype(np.float64) * other_weights, minlength=num_bins)

    return hists


class SuspectedPolarsCorruption(RuntimeError):
    """Raised when the inputs to the reweightable systematics look corrupted in memory (events
    missing from the weights join, a join that does not reproduce, a polars panic, or ragged
    universe lists).  Under heavy machine load polars 1.34-1.44 has corrupted data inside a
    long-running process; once that happens nothing in the same process can be trusted, so the
    caller should restart from a fresh process (plot_many_variables.py re-executes itself)."""


def _is_polars_panic(exc):
    return type(exc).__name__ == "PanicException"


def _verified_index_join(left_df, right_keys_df, join_keys, max_attempts=4):
    """Inner join of left_df (a DataFrame or LazyFrame) onto the rows of right_keys_df,
    adding a "_weights_row_idx" column with each match's row index in right_keys_df.

    The join is repeated until two consecutive results agree on the row count and on the sum of
    the matched row indices, so a silently corrupted result (seen under heavy machine load with
    polars 1.34-1.44) is caught instead of used.  A polars panic counts as a failed attempt."""
    right_indexed = right_keys_df.with_row_index("_weights_row_idx")
    previous = None
    for attempt in range(max_attempts):
        try:
            result = left_df.lazy().join(right_indexed.lazy(), on=join_keys, how="inner").collect()
        except BaseException as exc:
            if not _is_polars_panic(exc):
                raise
            print(f"WARNING: polars panicked during the weights join (attempt {attempt + 1}): {exc}; retrying...")
            previous = None
            continue
        signature = (result.height, int(result.get_column("_weights_row_idx").cast(pl.Int64).sum()))
        if previous is not None and signature == previous[0]:
            return previous[1]
        if previous is not None:
            print(f"WARNING: weights join results disagree between attempts ({previous[0]} vs {signature}), "
                  f"possible polars corruption under load; retrying...")
        previous = (signature, result)
    raise SuspectedPolarsCorruption(
        "the join between the prediction and weights_df did not give a reproducible result after "
        f"{max_attempts} attempts; polars is likely misbehaving under machine load -- reduce concurrent load and rerun")


def create_rw_frac_cov_matrices(mc_pred_df, var, bins, weights_df=None, net_weight_var="wc_net_weight_open_data",
                                require_all_events=False):
    # require_all_events=True: every mc_pred_df event is known to have weights (true for the full
    # presel prediction against presel_weights_df), so a missing event, a polars panic, or ragged
    # universe lists mean in-memory corruption and raise SuspectedPolarsCorruption instead of
    # producing (and caching) an approximate covariance

    print("creating reweightable systematic covariance matrices...")

    derived_filetypes = ["NC_coherent_1g_reweighted"]
    col_names = mc_pred_df.collect_schema().names() if isinstance(mc_pred_df, pl.LazyFrame) else mc_pred_df.columns
    if "filetype" in col_names:
        derived_counts = mc_pred_df.filter(pl.col("filetype").is_in(derived_filetypes)).group_by("filetype").agg(pl.len().alias("count"))
        if isinstance(derived_counts, pl.LazyFrame):
            derived_counts = derived_counts.collect()
        for row in derived_counts.iter_rows(named=True):
            print(f"NOTE: {row['count']} events with filetype='{row['filetype']}' are present in mc_pred_df. "
                  "Their flux universes are borrowed from true-E_nu-matched numu nu_overlay events "
                  "(flux_weight_donor_matching.py); their GENIE and re-interaction universes are unit weights, "
                  "and their cross-section uncertainty is the separate 100% normalization 'NormNCCoh1g'.")

    # Filter mc_pred_df to events present in weights, fetching only key columns from weights
    # so no List[Float32] universe columns are loaded yet.
    join_keys = ["filename", "run", "subrun", "event"]
    if GENIE_CV_WEIGHT_COL not in col_names:
        raise ValueError(
            f"mc_pred_df has no '{GENIE_CV_WEIGHT_COL}' column. Since 2026-09-10 the GENIE tune CV weight used to "
            f"build the base weight and to divide the stored universes is the Pandora weightTune "
            f"(postprocessing.GENIE_CV_WEIGHT_COL), not wc_weight_cv -- keep '{GENIE_CV_WEIGHT_COL}' in any "
            f"column subset you select before calling get_rw_sys_frac_cov_matrices (and recreate the dataframes "
            f"with create_df.py --create_file_dfs if all_df predates that change).")
    pred_vars = list(dict.fromkeys(join_keys + [net_weight_var, GENIE_CV_WEIGHT_COL, var]
                                   + (["filetype"] if "filetype" in col_names else [])))
    weights_parquet_path = f"{intermediate_files_location}/presel_weights_df.parquet"

    print("filtering mc_pred_df to events present in weights...")
    if weights_df is None:
        base_merged = (
            mc_pred_df.select(pred_vars).lazy()
            .join(pl.scan_parquet(weights_parquet_path).select(join_keys), on=join_keys, how="inner")
            .collect(engine="streaming")
        )
    elif isinstance(weights_df, pl.LazyFrame):
        base_merged = (
            mc_pred_df.select(pred_vars).lazy()
            .join(weights_df.select(join_keys), on=join_keys, how="inner")
            .collect()
        )
    else:
        # One join per call, carrying the weights_df row index, so each universe column is then
        # pulled with a plain gather instead of another hash join against the ~30 GB weights_df.
        # Under heavy machine load polars has returned corrupted join results here (rows silently
        # dropped, or a "capacity overflow" panic), so the join is run twice and must agree.
        base_merged = _verified_index_join(mc_pred_df.select(pred_vars), weights_df.select(join_keys), join_keys)

    mc_pred_count = mc_pred_df.select(pl.len()).collect().item() if isinstance(mc_pred_df, pl.LazyFrame) else mc_pred_df.height
    if base_merged.height != mc_pred_count:
        if require_all_events:
            raise SuspectedPolarsCorruption(
                f"{mc_pred_count - base_merged.height} of {mc_pred_count} prediction events are missing from the "
                f"weights join, but require_all_events=True says all of them have weights")
        print(f"WARNING: missing events in weights_df, approximate reweightable systematic uncertainties! {base_merged.height=}, mc_pred_df.height={mc_pred_count}")

    pred_vals = get_vals(base_merged, var)

    rw_sys_frac_cov_dic = {}

    print("getting CV histogram and non-GENIE weights...")
    cv_hist = np.histogram(pred_vals, weights=base_merged.get_column(net_weight_var).to_numpy(), bins=bins)[0]
    cv_hist = np.maximum(cv_hist, 1e-3) # avoiding nans when we divide in the next step, this bin will have large stat uncertainty anyway

    # we use these weights when we consider a new weight independent of the GENIE CV weights
    normal_weights = base_merged.get_column(net_weight_var).to_numpy()

    # we use these weights when we replace the GENIE tune CV weight with the new systematic weight (the
    # stored GENIE universe weights are tune * knob ratio, so the tune weight is divided out of the net
    # weight).  The tune weight is the Pandora weightTune (postprocessing.GENIE_CV_WEIGHT_COL) -- the same
    # column the base weight is built from and, event by event, exactly universe 0 of the stored knobs; WC's
    # wc_weight_cv is NOT used here because in multi-interaction events it belongs to a different MCTruth
    # (ipynb_notebooks/genie_tune_weight_mismatch.ipynb).
    # Only divide where the tune weight is a valid weight (same validity as the postprocessing clamp and the
    # universe-weight clamp in create_universe_histograms): rows from samples with no GENIE weight tree
    # (delete_one_gamma / isotropic_one_gamma, hence the derived
    # NC_coherent_1g_reweighted rows, and nuwro) carry the -1 sentinel and unit universe
    # weights, so for them the universe weight has to multiply the net weight unchanged.  Dividing by
    # the -1 sentinel flipped their sign in every universe, giving every knob (even dead ones) an
    # identical spurious deviation of 2x their share of the prediction (seen 2026-09-07 as a >100%
    # GENIE band on the 1gNp1mu selection).
    cv_arr = base_merged.get_column(GENIE_CV_WEIGHT_COL).to_numpy().astype(np.float64)
    valid_cv = np.isfinite(cv_arr) & (cv_arr > 0) & (cv_arr <= 30)
    non_genie_cv_weights = normal_weights / np.where(valid_cv, cv_arr, 1.0)

    def _fetch_universe_weights(col_name):
        if weights_df is None:
            return (
                base_merged.select(join_keys).lazy()
                .join(pl.scan_parquet(weights_parquet_path).select(join_keys + [col_name]), on=join_keys, how="inner")
                .collect(engine="streaming")
                .get_column(col_name).to_numpy()
            )
        elif isinstance(weights_df, pl.LazyFrame):
            return (
                base_merged.select(join_keys).lazy()
                .join(weights_df.select(join_keys + [col_name]), on=join_keys, how="inner")
                .collect()
                .get_column(col_name).to_numpy()
            )
        else:
            return weights_df.get_column(col_name).gather(base_merged.get_column("_weights_row_idx")).to_numpy()

    def _get_universe_weights(col_name):
        """Fetch a single List[Float32] universe column, joining only that column.

        The result is validated for a uniform universe count across events: polars has been
        seen returning corrupted results under heavy memory/CPU load in this project (see the
        streaming-race notes in save_PROfit_rootfiles.py), and a ragged universe column crashes
        create_universe_histograms with an "inhomogeneous shape" ValueError hours into a
        plotting run.  A ragged result is refetched once (a transient race gives a clean second
        read); if it is still ragged, the anomalous events fall back to unit weights with a loud
        warning instead of crashing.

        Empty/null lists are not ragged: they are samples with no universes of this family (e.g.
        numucc_rad_corr_sim has no reint universes), so they get unit weights (no variation) and
        the universe count comes from the other events.  A selection made up mostly (or only) of
        such events is therefore fine.
        """
        for attempt in range(2):
            try:
                uni = _fetch_universe_weights(col_name)
            except BaseException as exc:
                if require_all_events and _is_polars_panic(exc):
                    raise SuspectedPolarsCorruption(f"polars panicked fetching '{col_name}' universe weights: {exc}") from exc
                raise
            lengths = np.array([len(a) if a is not None else 0 for a in uni])
            filled_values, filled_counts = np.unique(lengths[lengths > 0], return_counts=True)
            if len(filled_values) <= 1:
                break
            print(f"WARNING: non-uniform universe weight lengths for '{col_name}' "
                  f"(attempt {attempt + 1}): length counts {dict(zip(filled_values.tolist(), filled_counts.tolist()))}"
                  + (", refetching..." if attempt == 0 else ""))
        # with no filled events at all there is no variation; one unit universe gives a zero covariance
        num_unis = int(filled_values[np.argmax(filled_counts)]) if len(filled_values) > 0 else 1
        if len(filled_values) > 1 and require_all_events:
            raise SuspectedPolarsCorruption(f"universe weights for '{col_name}' are still non-uniform after a refetch")
        if len(filled_values) > 1:
            bad_indices = np.where((lengths > 0) & (lengths != num_unis))[0]
            print(f"WARNING: universe weights for '{col_name}' still non-uniform after refetch; "
                  f"assigning unit weights to {len(bad_indices)} of {len(uni)} events "
                  f"(possible polars data corruption under load, treat this covariance with caution)")
            uni = np.array(list(uni), dtype=object)
            for idx in bad_indices:
                uni[idx] = np.ones(num_unis, dtype=np.float32)
            lengths[bad_indices] = num_unis

        empty_indices = np.where(lengths == 0)[0]
        if len(empty_indices) == 0:
            return uni
        print(f"  {len(empty_indices)} of {len(uni)} events have no '{col_name}' universes "
              f"(a sample without this weight family); assigning them unit weights")
        # an explicit 1D object array: when every list is empty, polars returns a 2D (n_events, 0)
        # array, into whose rows a unit-weight array would silently broadcast to nothing
        filled_uni = np.empty(len(uni), dtype=object)
        filled_uni[:] = list(uni)
        uni = filled_uni
        for idx in empty_indices:
            uni[idx] = np.ones(num_unis, dtype=np.float32)
        return uni

    for sys_name, col_name, event_weights in [
        ("All_UBGenie", "All_UBGenie", non_genie_cv_weights),
        ("flux",        "flux_all",    normal_weights),
        ("reinteraction", "reint_all", normal_weights),
    ]:
        uni_weights = _get_universe_weights(col_name)
        hists = create_universe_histograms(pred_vals, bins, uni_weights, event_weights, description=sys_name)
        cov = create_cov_matrix(hists, cv_hist)
        denom = np.outer(cv_hist, cv_hist)
        rw_sys_frac_cov_dic[sys_name] = np.nan_to_num(np.divide(cov, denom, out=np.zeros_like(cov), where=(denom != 0)), nan=0, posinf=0, neginf=0)
        del uni_weights

    print("creating GENIE unisim systematic covariance matrices...")

    for unisim_type in [
            "AxFFCCQEshape_UBGenie",
            "DecayAngMEC_UBGenie",
            "NormCCCOH_UBGenie",
            "NormNCCOH_UBGenie",
            "RPA_CCQE_UBGenie",
            "ThetaDelta2NRad_UBGenie",
            "Theta_Delta2Npi_UBGenie",
            "VecFFCCQEshape_UBGenie",
            "XSecShape_CCMEC_UBGenie",
            "xsr_scc_Fa3_SCC",
            "xsr_scc_Fv3_SCC",
        ]:

        if unisim_type == "RPA_CCQE_UBGenie":
            num_unis = 2
        elif unisim_type == "xsr_scc_Fa3_SCC" or unisim_type == "xsr_scc_Fv3_SCC":
            num_unis = 10
        else:
            num_unis = None

        event_weights = normal_weights if unisim_type in ("xsr_scc_Fa3_SCC", "xsr_scc_Fv3_SCC") else non_genie_cv_weights

        uni_weights = _get_universe_weights(unisim_type)
        unisim_hists = create_universe_histograms(pred_vals, bins, uni_weights, event_weights, description=unisim_type, quiet=True)
        del uni_weights
        unisim_cov = create_cov_matrix(unisim_hists, cv_hist, manual_uni_count=num_unis)
        denom = np.outer(cv_hist, cv_hist)
        rw_sys_frac_cov_dic[unisim_type] = np.nan_to_num(np.divide(unisim_cov, denom, out=np.zeros_like(unisim_cov), where=(denom != 0)), nan=0, posinf=0, neginf=0)

    # 100% Gaussian, fully correlated normalization uncertainties on the NC coherent 1g
    # prediction and on the numuCC radiative-correction simulation (PROfit: the NormNCCoh1g
    # and NormNumuCCRadCorr spline knobs, see create_rw_syst_df.py).  A +1 sigma shift
    # doubles that sample's histogram d, so the covariance is outer(d, d).
    denom = np.outer(cv_hist, cv_hist)
    for norm_knob_name, norm_filetype in [("NormNCCoh1g", "NC_coherent_1g_reweighted"),
                                          ("NormNumuCCRadCorr", "numucc_rad_corr_sim")]:
        if "filetype" in base_merged.columns:
            is_sample = (base_merged.get_column("filetype") == norm_filetype).to_numpy()
            sample_hist = np.histogram(pred_vals[is_sample], weights=normal_weights[is_sample], bins=bins)[0]
        else:
            print(f"WARNING: no filetype column in mc_pred_df, so the {norm_knob_name} normalization uncertainty is zero")
            sample_hist = np.zeros(len(bins) - 1)
        rw_sys_frac_cov_dic[norm_knob_name] = np.nan_to_num(
            np.divide(np.outer(sample_hist, sample_hist), denom, out=np.zeros_like(denom), where=(denom != 0)), nan=0, posinf=0, neginf=0)

    print("done getting reweightable systematic covariance matrices")

    return rw_sys_frac_cov_dic


def _bootstrap_hist_cov(vals, weights, bins):
    """Exact covariance of a weighted histogram over with-replacement bootstrap resamples of
    its N events (the infinite-rounds limit of resampling + np.histogram):
    Cov(H_b, H_c) = delta_bc * sum_{i in b} w_i^2 - S_b * S_c / N, with S_b = sum_{i in b} w_i.
    Events outside the bins count toward N but fill no bin, as with np.histogram."""
    bins = np.asarray(bins, dtype=float)
    vals = np.asarray(vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    in_range = (vals >= bins[0]) & (vals <= bins[-1])
    # np.histogram bins are half-open except the last, which includes its right edge
    bin_idx = np.clip(np.searchsorted(bins, vals[in_range], side="right") - 1, 0, len(bins) - 2)
    in_weights = weights[in_range]
    sum_w = np.bincount(bin_idx, weights=in_weights, minlength=len(bins) - 1)
    sum_w2 = np.bincount(bin_idx, weights=in_weights**2, minlength=len(bins) - 1)
    return np.diag(sum_w2) - np.outer(sum_w, sum_w) / len(vals)


def create_detvar_frac_cov_matrices(detvar_df, var, bins, use_detvar_bootstrapping, num_bootstrap_rounds_detvar=None, num_bootstrap_samples_detvar=None):
    # num_bootstrap_rounds_detvar / num_bootstrap_samples_detvar = None (default) uses the exact
    # infinite-rounds/infinite-samples limit of the bootstrap procedure below, which takes
    # milliseconds instead of minutes per variation; integers use the sampled procedure

    print("creating detvar systematic covariance matrices...")

    cv_df = detvar_df.filter(pl.col("vartype") == "CV")

    detvar_sys_frac_cov_dic = {}

    for vartype in ["LYAtt", "LYDown", "LYRayleigh", "WireModX", "WireModYZ", "WireModThetaXZ", "WireModThetaYZ", "Recomb2", "SCE"]:
        curr_df = detvar_df.filter(pl.col("vartype") == vartype)

        if curr_df.height == 0:
            print(f"WARNING: no detvar events for vartype '{vartype}', skipping its covariance matrix")
            continue

        # match within this variation's CV group (see df_helpers.detvar_weight_col), whose
        # weight column is normalized to that group's CV POT and null outside the group
        weight_col = detvar_weight_col(vartype)
        group_cv_df = cv_df.filter(pl.col(weight_col).is_not_null())
        matching_cv_df = group_cv_df.join(curr_df.select(DETVAR_MATCH_KEYS), on=DETVAR_MATCH_KEYS, how="inner")
        matching_curr_df = curr_df.join(matching_cv_df.select(DETVAR_MATCH_KEYS), on=DETVAR_MATCH_KEYS, how="inner")

        if not use_detvar_bootstrapping:
            matching_cv_counts = np.histogram(get_vals(matching_cv_df, var), weights=get_vals(matching_cv_df, weight_col), bins=bins)[0]
            matching_var_counts = np.histogram(get_vals(matching_curr_df, var), weights=get_vals(matching_curr_df, weight_col), bins=bins)[0]
            diff = matching_cv_counts - matching_var_counts
            curr_cov = np.outer(diff, diff)
            denom = np.outer(matching_cv_counts, matching_cv_counts)
            curr_frac_cov = np.divide(curr_cov, denom, out=np.zeros_like(curr_cov), where=(denom != 0))
            curr_frac_cov = np.nan_to_num(curr_frac_cov, nan=0, posinf=0, neginf=0)
        else:
            # bootstrapping to estimate the statistical uncertainty on the CV-var difference
            # see page 68 of https://microboone-docdb.fnal.gov/cgi-bin/sso/RetrieveFile?docid=33302&filename=MicroBooNE_Wire_Cell_LEE_Analysis_Internal_Note-16.pdf&version=30
            # also see code at https://github.com/BNLIF/wcp-uboone-bdt/blob/05acfe6d3c2a175ff52573669be7ce8ba77c623c/src/mcm_1.h#L77

            matching_cv_vals = get_vals(matching_cv_df, var)
            matching_cv_weights = get_vals(matching_cv_df, weight_col)
            matching_var_vals = get_vals(matching_curr_df, var)
            matching_var_weights = get_vals(matching_curr_df, weight_col)

            matching_cv_counts = np.histogram(matching_cv_vals, weights=matching_cv_weights, bins=bins)[0]
            matching_var_counts = np.histogram(matching_var_vals, weights=matching_var_weights, bins=bins)[0]
            nominal_cv_var_diff = matching_var_counts - matching_cv_counts

            if num_bootstrap_rounds_detvar is None:
                # M_R: the CV and var spectra are resampled independently, so their bootstrap
                # covariances add
                bootstrap_cv_var_diff_cov = (_bootstrap_hist_cov(matching_cv_vals, matching_cv_weights, bins)
                                             + _bootstrap_hist_cov(matching_var_vals, matching_var_weights, bins))
            else:
                bootstrap_cv_var_diff_cov = None

            # sampling the CV and var spectra with replacement to get statistically plausible CV-var differences
            bootstrap_cv_var_diffs = [] # each row is a spectrum difference between CV and var for each bootstrap sample, each column is a sample
            for bootstrap_i in tqdm(range(num_bootstrap_rounds_detvar or 0), desc=f"Bootstrapping {vartype} detvar systematic covariance matrices", mininterval=10):
                
                bootstrap_cv_indices = np.random.choice(len(matching_cv_vals), size=len(matching_cv_vals), replace=True)
                bootstrap_cv_vals = matching_cv_vals[bootstrap_cv_indices]
                bootstrap_cv_weights = matching_cv_weights[bootstrap_cv_indices]

                bootstrap_var_indices = np.random.choice(len(matching_var_vals), size=len(matching_var_vals), replace=True)
                bootstrap_var_vals = matching_var_vals[bootstrap_var_indices]
                bootstrap_var_weights = matching_var_weights[bootstrap_var_indices]

                bootstrap_cv_counts = np.histogram(bootstrap_cv_vals, weights=bootstrap_cv_weights, bins=bins)[0]
                bootstrap_var_counts = np.histogram(bootstrap_var_vals, weights=bootstrap_var_weights, bins=bins)[0]
                bootstrap_cv_var_diffs.append(bootstrap_var_counts - bootstrap_cv_counts)
            
            # building a covariance matrix to describe the statistical uncertainty on the CV-var difference, called M_R in the note
            # np.atleast_2d: np.cov squeezes a single-bin covariance to a 0-d scalar, which
            # multivariate_normal below rejects (one-bin total-count grids use a single bin)
            if bootstrap_cv_var_diff_cov is None:
                bootstrap_cv_var_diff_cov = np.atleast_2d(np.cov(bootstrap_cv_var_diffs, rowvar=False))

            if num_bootstrap_samples_detvar is None:
                # infinite-samples limit of the r * V_D construction below: with r ~ N(0, 1)
                # independent of V_D ~ N(d, M_R), Cov(r * V_D) = E[V_D V_D^T] = M_R + d d^T
                curr_cov = bootstrap_cv_var_diff_cov + np.outer(nominal_cv_var_diff, nominal_cv_var_diff)
            else:
                # drawing samples from the bootstrap_cv_var_diff_cov covariance matrix, each called V_D in the note
                bootstrap_cv_var_diff_samples = np.random.multivariate_normal(nominal_cv_var_diff, bootstrap_cv_var_diff_cov, size=num_bootstrap_samples_detvar)

                normal_distribution_samples = np.random.normal(0, 1, size=len(bootstrap_cv_var_diff_samples))

                # each called r * V_D
                bootstrap_scaled_cv_var_diff_samples = normal_distribution_samples[:, None] * bootstrap_cv_var_diff_samples

                # called M_D in the note
                curr_cov = np.atleast_2d(np.cov(bootstrap_scaled_cv_var_diff_samples, rowvar=False))

            denom = np.outer(matching_cv_counts, matching_cv_counts)
            curr_frac_cov = np.divide(curr_cov, denom, out=np.zeros_like(curr_cov), where=(denom != 0))
            curr_frac_cov = np.nan_to_num(curr_frac_cov, nan=0, posinf=0, neginf=0)

        detvar_sys_frac_cov_dic[vartype] = curr_frac_cov

    print("done getting detvar systematic covariance matrices")

    return detvar_sys_frac_cov_dic

def _key_hash(sel, var, bins):
    bins_arr = np.asarray(bins, dtype=float)
    h = hashlib.sha256()
    h.update(sel.encode("utf-8"))
    h.update(b"\x00")
    h.update(var.encode("utf-8"))
    h.update(b"\x00")
    h.update(bins_arr.tobytes())
    return h.hexdigest()

def _key_hash_detvar(sel, var, bins, use_detvar_bootstrapping, num_bootstrap_rounds_detvar, num_bootstrap_samples_detvar):
    bins_arr = np.asarray(bins, dtype=float)
    h = hashlib.sha256()
    h.update(sel.encode("utf-8"))
    h.update(b"\x00")
    h.update(var.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(use_detvar_bootstrapping).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(num_bootstrap_rounds_detvar).encode("utf-8"))
    h.update(b"\x00")
    h.update(str(num_bootstrap_samples_detvar).encode("utf-8"))
    h.update(bins_arr.tobytes())
    return h.hexdigest()

def _save_cache_atomically(cache_path, **arrays):
    """Write a covariance cache file under a temporary name, then rename it into place, so another
    process (several notebooks / plot scripts share the cache) never reads a half-written file."""
    tmp_path = f"{cache_path[:-len('.npz')]}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, cache_path)


def get_rw_sys_frac_cov_matrices(mc_pred_df, selname, var, bins, dont_load_rw_from_systematic_cache=False, weights_df=None, net_weight_var="wc_net_weight_open_data",
                                 require_all_events=False):

    if not dont_load_rw_from_systematic_cache:
        key_h = _key_hash(selname, var, bins)
        cache_path = f"{covariance_cache_location}/cov_{key_h}.npz"
        if os.path.exists(cache_path):
            print("loading reweightable systematic covariance matrices from cache...")
            with np.load(cache_path, allow_pickle=True) as data:
                return data["rw_sys_frac_cov_dic"].item()

    rw_sys_frac_cov_dic = create_rw_frac_cov_matrices(mc_pred_df, var, bins, weights_df=weights_df, net_weight_var=net_weight_var,
                                                      require_all_events=require_all_events)

    key_h = _key_hash(selname, var, bins)
    cache_path = f"{covariance_cache_location}/cov_{key_h}.npz"
    _save_cache_atomically(cache_path, rw_sys_frac_cov_dic=rw_sys_frac_cov_dic)

    return rw_sys_frac_cov_dic


def get_detvar_sys_frac_cov_matrices(detvar_df, selname, var, bins, dont_load_detvar_from_systematic_cache=False, use_detvar_bootstrapping=True, num_bootstrap_rounds_detvar=None, num_bootstrap_samples_detvar=None):
    # detvar_df is not optional, it must be loaded by the user and must have the selection cuts applied to match those on mc_pred_df

    if not dont_load_detvar_from_systematic_cache:
        key_h = _key_hash_detvar(selname, var, bins, use_detvar_bootstrapping, num_bootstrap_rounds_detvar, num_bootstrap_samples_detvar)
        cache_path = f"{covariance_cache_location}/detvar_cov_{key_h}.npz"
        if os.path.exists(cache_path):
            print("loading DetVar systematic covariance matrices from cache...")
            with np.load(cache_path, allow_pickle=True) as data:
                return data["detvar_sys_frac_cov_dic"].item()

    detvar_sys_frac_cov_dic = create_detvar_frac_cov_matrices(detvar_df, var, bins, use_detvar_bootstrapping, num_bootstrap_rounds_detvar=num_bootstrap_rounds_detvar, num_bootstrap_samples_detvar=num_bootstrap_samples_detvar)

    key_h = _key_hash_detvar(selname, var, bins, use_detvar_bootstrapping, num_bootstrap_rounds_detvar, num_bootstrap_samples_detvar)
    cache_path = f"{covariance_cache_location}/detvar_cov_{key_h}.npz"
    _save_cache_atomically(cache_path, detvar_sys_frac_cov_dic=detvar_sys_frac_cov_dic)

    return detvar_sys_frac_cov_dic
