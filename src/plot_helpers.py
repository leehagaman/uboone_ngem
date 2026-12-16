import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['hatch.linewidth'] = 0.2
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec

from .signal_categories import *
from .systematics import get_rw_sys_frac_cov_matrices, get_detvar_sys_frac_cov_matrices, get_data_stat_cov, get_pred_stat_cov
from .systematics import get_significance, get_significance_from_p_value, chi2_decomposition
from .df_helpers import get_vals, detvar_weight_col, collect_detvar_columns, DETVAR_WEIGHT_COL, DETVAR_MATCH_KEYS
from .file_locations import intermediate_files_location


# Map a net-weight column to its weighting-config name.  The per-run-period goal
# POT and run period live in the suffixed helper columns
# norm_goal_pot_<name> / normalizing_run_period_<name> that
# do_orthogonalization_and_POT_weighting adds, so the POT a prediction is
# normalized to is read straight from the dataframe (no hardcoded numbers here).
NET_WEIGHT_CONFIG_NAME = {
    "wc_net_weight_full_pred": "full_pred",
    "wc_net_weight_open_data": "open_data",
    "wc_net_weight_nuwro": "nuwro",
    "wc_net_weight_gibuu": "gibuu",
    "run4b_only_wc_net_weight": "run4b_only",
    "wc_net_weight": "detvar",
    "wc_net_weight_sce_recomb2": "detvar_sce_recomb2",
}


def derive_normalizing_POT(pred_sel_df, net_weight_var):
    """Total goal POT the prediction is normalized to, read from the dataframe.

    Sums one ``norm_goal_pot_<config>`` value per normalizing run period present in
    ``pred_sel_df``, so a df filtered to a single run period yields that period's POT
    and a combined df yields the total.  The numbers ultimately come from
    pot_and_trigger_numbers.py via the weighting, so nothing is hardcoded here.
    Returns None if the helper columns are absent (e.g. an older dataframe) or the
    config name is unknown.

    For each run period the single per-group goal POT is taken as the value carried
    by the most rows -- this is robust to the rare appended (rad-corr / coherent-1g)
    rows that may carry a stale goal POT, which would otherwise inflate the sum.
    """
    name = NET_WEIGHT_CONFIG_NAME.get(net_weight_var)
    if name is None:
        return None
    nrp_col = f"normalizing_run_period_{name}"
    goal_col = f"norm_goal_pot_{name}"
    cols = (pred_sel_df.collect_schema().names()
            if isinstance(pred_sel_df, pl.LazyFrame) else pred_sel_df.columns)
    if nrp_col not in cols or goal_col not in cols:
        return None
    sub = pred_sel_df.select([nrp_col, goal_col])
    if isinstance(sub, pl.LazyFrame):
        sub = sub.collect()
    sub = sub.filter(pl.col(goal_col).is_not_null() & pl.col(nrp_col).is_not_null())
    if sub.height == 0:
        return None
    # one goal POT per run period = the value carried by the most rows in that period
    per_nrp = (
        sub.group_by([nrp_col, goal_col]).len()
        .sort("len", descending=True)
        .unique(subset=[nrp_col], keep="first")
    )
    return float(per_nrp.get_column(goal_col).sum())


def custom_step(bins, counts, ax=None, **kwargs):
    extra_counts = np.concatenate([counts, [counts[-1]]])
    extra_counts = np.nan_to_num(extra_counts, nan=0, posinf=0, neginf=0)
    if ax is None:
        plt.step(bins, extra_counts, where="post", **kwargs)
    else:
        ax.step(bins, extra_counts, where="post", **kwargs)


def add_underflow_overflow(bins, display_bins, include_overflow, include_underflow, log_x):
    if include_overflow and include_underflow:
        if log_x:
            bin_width_log = np.log10(bins[-1]) - np.log10(bins[-2])
            display_bins = np.concatenate([bins, [10**(np.log10(bins[-1]) + bin_width_log)]])
            bins = np.concatenate([bins, [np.inf]])
            display_bins = np.concatenate([[10**(np.log10(bins[0]) - bin_width_log)], display_bins])
            bins = np.concatenate([[-np.inf], bins])
        else:
            bin_width = bins[-1] - bins[-2]
            display_bins = np.concatenate([bins, [bins[-1] + bin_width]])
            bins = np.concatenate([bins, [np.inf]])
            display_bins = np.concatenate([[bins[0] - bin_width], display_bins])
            bins = np.concatenate([[-np.inf], bins])
    elif include_overflow:
        if log_x:
            bin_width_log = np.log10(bins[-1]) - np.log10(bins[-2])
            display_bins = np.concatenate([bins, [10**(np.log10(bins[-1]) + bin_width_log)]])
            bins = np.concatenate([bins, [np.inf]])
        else:
            bin_width = bins[-1] - bins[-2]
            display_bins = np.concatenate([bins, [bins[-1] + bin_width]])
            bins = np.concatenate([bins, [np.inf]])
    elif include_underflow:
        if log_x:
            bin_width_log = np.log10(bins[-1]) - np.log10(bins[-2])
            display_bins = np.concatenate([[10**(np.log10(bins[0]) - bin_width_log)], bins])
            bins = np.concatenate([[-np.inf], bins])
        else:
            bin_width = bins[1] - bins[0]
            display_bins = np.concatenate([[bins[0] - bin_width], bins])
            bins = np.concatenate([[-np.inf], bins])
    else:
        display_bins = bins

    return bins, display_bins


# values that are always treated as sentinels when they sit at the edge of a variable's
# distribution, however rare: float max (ROOT/pandora defaults), +-2^31 (int defaults), and
# common hand-chosen defaults
KNOWN_SENTINEL_VALUES = [
    -3.4028234663852886e+38, 3.4028234663852886e+38, -3.402408285460702e+38, 3.402408285460702e+38,
    -2147483648.0, 2147483648.0, 2147483647.0, -9999999.0, -999999.0, -99999.0, -9999.0, 9999.0, -999.0,
]
SENTINEL_MIN_FRACTION = 0.01   # a value holding at least this fraction of events can be a sentinel...
SENTINEL_MIN_GAP_FRACTION = 0.5  # ...if it lies further than this fraction of the other values' 5%-95% width outside them
MAX_SENTINELS = 6
TARGET_NUM_BINS = 20


def _is_known_sentinel(val):
    return any(np.isclose(val, s, rtol=1e-6, atol=0) for s in KNOWN_SENTINEL_VALUES)


def _find_sentinels(vals, unique_vals, unique_counts):
    """Values that look like sentinels (default values for "not filled"), split into those below
    and above the bulk of the distribution.

    Candidates are known default values (any frequency) and any value holding at least
    SENTINEL_MIN_FRACTION of events.  A candidate is a sentinel if it lies outside the 5%-95%
    range of the non-sentinel values by more than SENTINEL_MIN_GAP_FRACTION of that range's width
    (known defaults only need to lie outside it), or if it is negative while essentially all other
    values (above their 0.1% percentile) are non-negative.  Natural point masses at a boundary (e.g. 0 for
    a non-negative variable, or cos = -1) are deliberately not sentinels.  For integer-valued variables it must also be more than 1 away from all other values, so that
    e.g. a zero count next to counts of 1-2 is not called a sentinel; at least 3 other distinct
    values are required.  Rare
    garbage values beyond a sentinel don't hide it; they go into underflow/overflow bins."""
    # everything works on the distinct values and their counts, so this stays fast for millions of events
    n_total = unique_counts.sum()
    is_integer_valued = np.all(np.mod(unique_vals, 1) == 0)
    frequent = unique_vals[unique_counts / n_total >= SENTINEL_MIN_FRACTION]
    known_mask = np.zeros(len(unique_vals), dtype=bool)
    for known_val in KNOWN_SENTINEL_VALUES:
        known_mask |= np.abs(unique_vals - known_val) <= 1e-6 * abs(known_val)
    known = unique_vals[known_mask].tolist()
    candidates = sorted(set(frequent.tolist()) | set(known),
                        key=lambda v: -unique_counts[np.searchsorted(unique_vals, v)])
    finite_mask = np.abs(unique_vals) < 1e10

    def percentiles(mask, qs):
        # inverse-CDF percentiles of the values selected by mask, from the counts
        sel_vals, sel_counts = unique_vals[mask], unique_counts[mask]
        cum = np.cumsum(sel_counts)
        idx = np.searchsorted(cum, np.asarray(qs) / 100 * cum[-1], side="left")
        return sel_vals[np.clip(idx, 0, len(sel_vals) - 1)]

    is_sentinel = np.zeros(len(unique_vals), dtype=bool)
    # repeat, since removing one sentinel can expose another (two sentinels distort each other's percentiles)
    for _ in range(3):
        changed = False
        for cand in candidates:
            cand_idx = np.searchsorted(unique_vals, cand)
            if is_sentinel[cand_idx] or is_sentinel.sum() >= MAX_SENTINELS:
                continue
            rest_mask = ~is_sentinel
            rest_mask[cand_idx] = False
            finite_rest_mask = rest_mask & finite_mask
            if finite_rest_mask.sum() < 3:
                continue
            p_min, p5, p95 = percentiles(finite_rest_mask, [0.1, 5, 95])
            known_cand = _is_known_sentinel(cand)
            min_gap = 0.0 if known_cand else SENTINEL_MIN_GAP_FRACTION * (p95 - p5)
            # integer-valued: a sentinel must be more than one unit away from the other values
            rest_vals = unique_vals[rest_mask]
            int_gap_ok = known_cand or not is_integer_valued or (cand < rest_vals[0] - 1 or cand > rest_vals[-1] + 1)
            far_outside = cand < p5 - min_gap or cand > p95 + min_gap
            # a negative value under an otherwise non-negative variable (energies, distances,
            # masses), where a heavy tail can make the 5%-95% width too large for the gap rule
            negative_under_nonnegative = cand < 0 and p_min >= 0
            if int_gap_ok and (far_outside or negative_under_nonnegative):
                is_sentinel[cand_idx] = True
                changed = True
        if not changed:
            break

    rest_mask = ~is_sentinel
    if np.any(rest_mask & finite_mask):
        rest_mask = rest_mask & finite_mask
    rest_median = percentiles(rest_mask, [50])[0]
    sentinels = unique_vals[is_sentinel]
    low = sorted(v for v in sentinels if v < rest_median)
    high = sorted(v for v in sentinels if v > rest_median)
    return low, high


def _format_sentinel(val):
    if abs(val) > 1e37:
        return "-FLT_MAX" if val < 0 else "FLT_MAX"
    if float(val).is_integer() and abs(val) < 1e12:
        return f"{int(val)}"
    return f"{val:.4g}"


def _low_side_edges(unique_vals, sentinels, reg_lo):
    """Edges and bin kinds below the regular range, in increasing order, ending just before
    reg_lo.  Each sentinel gets a bin holding exactly that value (edges at midpoints to its
    neighbouring distinct values); the stretches of values between sentinels / below the first
    one / between the last one and reg_lo get an "underflow" bin only if they contain values."""
    edges, kinds = [], []
    current = -np.inf  # lower edge of the next bin to open
    prev_special = -np.inf
    for s in sorted(sentinels) + [reg_lo]:
        is_end = s == reg_lo and s not in sentinels
        between = unique_vals[(unique_vals > prev_special) & (unique_vals < s)]
        if len(between) > 0:
            # an underflow bin for the values strictly between the previous special point and s
            edges.append(current)
            kinds.append("underflow")
            current = s if is_end else (between[-1] + s) / 2
        if is_end:
            break
        edges.append(current)
        kinds.append(f"sentinel:{s}")
        above = unique_vals[unique_vals > s]
        current = (s + above[0]) / 2 if len(above) > 0 else np.inf
        prev_special = s
    # the last bin opened ends at reg_lo, the first regular edge
    return edges, kinds


def auto_binning(all_vals, return_sentinel_bins=False):
    """Automatic binning for a variable's values.

    Sentinel values (see _find_sentinels) get their own bins, displayed one bin width each
    outside the main range, together with underflow/overflow bins in value order.  The main range
    covers the 5%-95% percentiles of the non-sentinel values.  Integer-valued variables get
    integer-aligned bins.

    Returns bins, display_bins, display_bin_centers, log_x, and with return_sentinel_bins=True also
    a list of (display_lo, display_hi, label, side) for the sentinel bins, for annotate_sentinel_bins.
    """

    all_vals = np.asarray(all_vals)
    if all_vals.dtype == bool:
        all_vals = all_vals.astype(int)
    all_vals = all_vals.astype(float)

    # Filter out NaN and infinite values
    all_vals = all_vals[np.isfinite(all_vals)]
    if len(all_vals) == 0:
        raise ValueError("all_vals contains no finite values after filtering NaN/inf")

    log_x = False
    unique_vals, unique_counts = np.unique(all_vals, return_counts=True)

    # two-valued variables (flags): one bin per value, no sentinel handling
    if len(unique_vals) <= 2:
        if len(unique_vals) == 1:
            bins = np.array([unique_vals[0] - 0.5, unique_vals[0] + 0.5])
        else:
            bins = np.array([unique_vals[0] - 0.5, (unique_vals[0] + unique_vals[1]) / 2, unique_vals[1] + 0.5])
        print("choosing two bins:", bins)
        display_bins = bins.copy()
        display_bin_centers = (display_bins[:-1] + display_bins[1:]) / 2
        if return_sentinel_bins:
            return bins, display_bins, display_bin_centers, log_x, []
        return bins, display_bins, display_bin_centers, log_x

    low_sentinels, high_sentinels = _find_sentinels(all_vals, unique_vals, unique_counts)
    if low_sentinels or high_sentinels:
        print(f"sentinel bins: low {low_sentinels}, high {high_sentinels}")
    vals = all_vals[~np.isin(all_vals, low_sentinels + high_sentinels)]

    in_range_vals = vals[(vals > -1e10) & (vals < 1e10)]
    if len(in_range_vals) == 0:
        in_range_vals = vals
    min_val = np.min(vals)
    max_val = np.max(vals)
    lower_common_edge = np.percentile(in_range_vals, 5)
    upper_common_edge = np.percentile(in_range_vals, 95)
    is_integer_valued = np.all(np.mod(vals, 1) == 0)

    print(f"choosing bins automatically, min_val = {min_val:.4e}, max_val = {max_val:.4e}, lower_common_edge = {lower_common_edge:.4e}, upper_common_edge = {upper_common_edge:.4e}")

    if is_integer_valued and -1e6 < lower_common_edge and upper_common_edge < 1e6:
        lo = np.floor(lower_common_edge)
        hi = np.ceil(upper_common_edge)
        # integer-aligned bins, each holding the same number of integer values
        step = max(1, int(np.ceil((hi - lo + 1) / TARGET_NUM_BINS)))
        num_bins = int(np.ceil((hi - lo + 1) / step))
        reg_bins = lo - 0.5 + step * np.arange(num_bins + 1)
        print(f"choosing integer bins (step {step}):", reg_bins)
    elif 0 < lower_common_edge and 10_000 < upper_common_edge and np.log10(upper_common_edge) - np.log10(lower_common_edge) > 3:
        reg_bins = np.logspace(np.log10(lower_common_edge) - 0.01, np.log10(upper_common_edge) + 0.01, TARGET_NUM_BINS + 1)
        print("choosing log bins:", reg_bins)
        log_x = True
    else:
        width = upper_common_edge - lower_common_edge
        pad = 1e-3 * width if width > 0 else 0.01 * max(abs(lower_common_edge), 1.0)
        reg_bins = np.linspace(lower_common_edge - pad, upper_common_edge + pad, TARGET_NUM_BINS + 1)
        print("choosing linear bins:", reg_bins)

    # a sentinel that ends up inside the (padded) regular range is just binned normally
    low_sentinels = [v for v in low_sentinels if v < reg_bins[0]]
    high_sentinels = [v for v in high_sentinels if v > reg_bins[-1]]
    low_edges, low_kinds = _low_side_edges(unique_vals[unique_vals < reg_bins[0]], low_sentinels, reg_bins[0])
    # the high side is the mirror image of the low side
    neg_edges, neg_kinds = _low_side_edges(np.sort(-unique_vals[unique_vals > reg_bins[-1]]),
                                           sorted(-v for v in high_sentinels), -reg_bins[-1])
    high_edges = [-e for e in neg_edges[::-1]]
    high_kinds = [f"sentinel:{-float(k[9:])}" if k.startswith("sentinel:") else "overflow" for k in neg_kinds[::-1]]
    bins = np.concatenate([low_edges, reg_bins, high_edges])

    # display edges: every extra bin (underflow, overflow, sentinel) gets the width of the
    # neighbouring regular bin, in log10 space for log_x
    to_u = np.log10 if log_x else (lambda x: x)
    from_u = (lambda u: 10**u) if log_x else (lambda u: u)
    reg_u = to_u(reg_bins)
    low_width = reg_u[1] - reg_u[0]
    high_width = reg_u[-1] - reg_u[-2]
    display_u = np.concatenate([
        reg_u[0] - low_width * np.arange(len(low_kinds), 0, -1),
        reg_u,
        reg_u[-1] + high_width * np.arange(1, len(high_kinds) + 1),
    ])
    display_bins = from_u(display_u)

    sentinel_bins = []
    n_reg = len(reg_bins) - 1
    for i, kind in enumerate(low_kinds):
        if kind.startswith("sentinel:"):
            sentinel_bins.append((display_bins[i], display_bins[i + 1], _format_sentinel(float(kind[9:])), "low"))
    for j, kind in enumerate(high_kinds):
        i = len(low_kinds) + n_reg + j
        if kind.startswith("sentinel:"):
            sentinel_bins.append((display_bins[i], display_bins[i + 1], _format_sentinel(float(kind[9:])), "high"))

    if not np.all(np.diff(bins) > 0):
        raise ValueError(f"bins is not sorted: {bins}")
    if len(bins) != len(display_bins):
        raise ValueError(f"bins and display_bins have different lengths: {bins}, {display_bins}")

    if log_x:
        display_bin_centers = np.sqrt(display_bins[:-1] * display_bins[1:])
    else:
        display_bin_centers = (display_bins[:-1] + display_bins[1:]) / 2

    if return_sentinel_bins:
        return bins, display_bins, display_bin_centers, log_x, sentinel_bins
    return bins, display_bins, display_bin_centers, log_x


def widen_spacer_for_xlabel(fig, gs, spacer_row, upper_ax, upper_row, lower_ax, min_gap_px=35, max_iter=5):
    """Grow the height ratio of the blank spacer row in `gs` until upper_ax's x-axis label sits at
    least min_gap_px above the top of lower_ax.  Long rotated sentinel tick labels push the x label
    down into the next panel otherwise.  upper_ax's pixel height divided by its height ratio gives the
    pixels-per-ratio-unit conversion used to size each step."""
    ratios = list(gs.get_height_ratios())
    for _ in range(max_iter):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        gap = upper_ax.xaxis.label.get_window_extent(renderer).y0 - lower_ax.get_window_extent(renderer).y1
        if gap >= min_gap_px:
            return
        unit_px = upper_ax.get_window_extent(renderer).height / ratios[upper_row]
        ratios[spacer_row] += (min_gap_px - gap) / unit_px
        gs.set_height_ratios(ratios)
        # existing axes don't follow the gridspec automatically
        for ax in fig.axes:
            subplotspec = ax.get_subplotspec()
            if subplotspec is not None and subplotspec.get_gridspec() is gs:
                ax.set_position(subplotspec.get_position(fig))


def annotate_sentinel_bins(axes, sentinel_bins, label_ax=None):
    """Shade sentinel bins on each of `axes`, and mark each with a tick at its centre, labelled
    with the sentinel's value (rotated) on label_ax, normally the bottom axis.  When there are
    sentinel bins, the regular x ticks are restricted to the non-sentinel range, since tick values
    inside the sentinel bins would be meaningless."""
    if not sentinel_bins:
        return
    inner_lo = max([hi for lo, hi, _, side in sentinel_bins if side == "low"], default=-np.inf)
    inner_hi = min([lo for lo, hi, _, side in sentinel_bins if side == "high"], default=np.inf)
    for ax in axes:
        x_lo, x_hi = ax.get_xlim()
        for lo, hi, _, _ in sentinel_bins:
            ax.axvspan(lo, hi, color="0.85", alpha=0.5, zorder=0, lw=0)
        ticks = [t for t in ax.get_xticks() if inner_lo <= t <= inner_hi]
        ax.set_xticks(ticks)
        # sentinel ticks are minor ticks, so the regular (major) tick labels keep their formatting
        centers = [np.sqrt(lo * hi) if ax.get_xscale() == "log" else (lo + hi) / 2 for lo, hi, _, _ in sentinel_bins]
        labels = [label for _, _, label, _ in sentinel_bins] if ax is label_ax else [""] * len(sentinel_bins)
        ax.set_xticks(centers, labels, minor=True)
        ax.tick_params(axis="x", which="minor", labelrotation=90, labelsize=8)
        ax.set_xlim(x_lo, x_hi)


def make_sys_frac_error_plot(tot_sys_frac_cov, tot_pred_sys_frac_cov, rw_sys_frac_cov_dic, detvar_sys_frac_cov_dic, pred_stat_cov, data_stat_cov, mc_pred_counts, pred_counts,
        display_var, display_bins, log_x, savename=None, show=True,
        include_total=True, include_pred_stat=True, include_data_stat=False, 
        include_rw=True, just_genie_breakdown=False,
        include_detvar=True, just_detvar_breakdown=False, detvar_df=None,
        print_sys_breakdown=False, ax=None, title="Systematic Breakdown", legend_fontsize=10):
    """Fractional-error breakdown.  With ax=None a new figure is made (and optionally saved/shown);
    otherwise the curves are drawn onto ax, e.g. a panel of a larger figure."""

    if include_detvar and detvar_df is None:
        raise ValueError("detvar_df must be provided if include_detvar is True")

    if just_genie_breakdown:
        if just_detvar_breakdown or include_total or include_pred_stat or include_data_stat:
            raise ValueError(f"trying to plot non-genie systematic breakdown with just_detvar_breakdown! just_detvar_breakdown = {just_detvar_breakdown}, include_total = {include_total}, include_pred_stat = {include_pred_stat}, include_data_stat = {include_data_stat}")

    if just_detvar_breakdown:
        if just_genie_breakdown or include_total or include_pred_stat or include_data_stat:
            raise ValueError(f"trying to plot non-detvar systematic breakdown with just_genie_breakdown! just_genie_breakdown = {just_genie_breakdown}, include_total = {include_total}, include_pred_stat = {include_pred_stat}, include_data_stat = {include_data_stat}")

    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=(10, 6))

    if include_total and include_data_stat:
        custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_sys_frac_cov)), label="Total (incl. Data Stat)", ls="-", color="k")
        if print_sys_breakdown:
            print(f"Total (incl. Data Stat): {np.sqrt(np.diag(tot_sys_frac_cov))}")
    elif include_total:
        custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_pred_sys_frac_cov)), label="Total (no Data Stat)", ls="-", color="k")
        if print_sys_breakdown:
            print(f"Total (no Data Stat): {np.sqrt(np.diag(tot_pred_sys_frac_cov))}")
    
    if include_pred_stat:
        denom = np.outer(pred_counts, pred_counts)
        pred_stat_frac_cov = np.divide(pred_stat_cov, denom, out=np.zeros_like(pred_stat_cov), where=(denom != 0))
        pred_stat_frac_cov = np.nan_to_num(pred_stat_frac_cov, nan=0, posinf=0, neginf=0)
        custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(pred_stat_frac_cov)), label="Pred Stat", ls="-")
        if print_sys_breakdown:
            print(f"Pred Stat: {np.sqrt(np.diag(pred_stat_frac_cov))}")
    if include_data_stat:
        denom = np.outer(pred_counts, pred_counts)
        data_stat_frac_cov = np.divide(data_stat_cov, denom, out=np.zeros_like(data_stat_cov), where=(denom != 0))
        data_stat_frac_cov = np.nan_to_num(data_stat_frac_cov, nan=0, posinf=0, neginf=0)
        custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(data_stat_frac_cov)), label="Data Stat", ls="-")
        if print_sys_breakdown:
            print(f"Data Stat: {np.sqrt(np.diag(data_stat_frac_cov))}")

    if include_rw:
        tot_genie_frac_cov = np.zeros((len(display_bins)-1, len(display_bins)-1))
        for rw_sys_name, rw_sys_frac_cov_mc in rw_sys_frac_cov_dic.items():
            rw_sys_cov = rw_sys_frac_cov_mc * np.outer(mc_pred_counts, mc_pred_counts) # fractional uncertainty on the MC pred, not including EXT
            denom = np.outer(pred_counts, pred_counts)
            rw_sys_frac_cov = np.divide(rw_sys_cov, denom, out=np.zeros_like(rw_sys_cov), where=(denom != 0))
            rw_sys_frac_cov = np.nan_to_num(rw_sys_frac_cov, nan=0, posinf=0, neginf=0)
            if rw_sys_name in [
                    "All_UBGenie",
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
                tot_genie_frac_cov += rw_sys_frac_cov
                if not just_genie_breakdown:
                    continue
            label = rw_sys_name
            if rw_sys_name == "flux":
                label = "Flux"
            elif rw_sys_name == "reinteraction":
                label = "Reinteraction"
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(rw_sys_frac_cov)), label=label)
            if print_sys_breakdown:
                print(f"{rw_sys_name}: {np.sqrt(np.diag(rw_sys_frac_cov))}")
        if just_genie_breakdown:
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_genie_frac_cov)), label="Total GENIE", color="k")
        else:
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_genie_frac_cov)), label="Total GENIE")
        if print_sys_breakdown:
            print(f"Total GENIE: {np.sqrt(np.diag(tot_genie_frac_cov))}")
    if include_detvar:
        tot_detvar_frac_cov = np.zeros((len(display_bins)-1, len(display_bins)-1))
        for detvar_sys_name, detvar_sys_frac_cov_mc in detvar_sys_frac_cov_dic.items():
            detvar_sys_cov = detvar_sys_frac_cov_mc * np.outer(mc_pred_counts, mc_pred_counts) # fractional uncertainty on the MC pred, not including EXT
            denom = np.outer(pred_counts, pred_counts)
            detvar_sys_frac_cov = np.divide(detvar_sys_cov, denom, out=np.zeros_like(detvar_sys_cov), where=(denom != 0))
            detvar_sys_frac_cov = np.nan_to_num(detvar_sys_frac_cov, nan=0, posinf=0, neginf=0)
            tot_detvar_frac_cov += detvar_sys_frac_cov
            if not just_detvar_breakdown:
                continue
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(detvar_sys_frac_cov)), label=detvar_sys_name)
            if print_sys_breakdown:
                print(f"{detvar_sys_name}: {np.sqrt(np.diag(detvar_sys_frac_cov))}")
        if just_detvar_breakdown:
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_detvar_frac_cov)), label="Total Detvar", color="k")
        else:
            custom_step(display_bins, ax=ax, counts=np.sqrt(np.diag(tot_detvar_frac_cov)), label="Total Detvar")
        if print_sys_breakdown:
            print(f"Total Detvar: {np.sqrt(np.diag(tot_detvar_frac_cov))}")

    ax.legend(ncol=1, loc='upper right', fontsize=legend_fontsize)

    if log_x:
        ax.set_xscale("log")

    ax.set_xlabel(display_var)
    ax.set_ylabel("Fractional Error")
    ax.set_title(title)
    ax.set_xlim(display_bins[0], display_bins[-1])

    if include_data_stat:
        ax.set_ylim(0, min(1, np.max(np.sqrt(np.diag(tot_sys_frac_cov))) * 1.2))
    else:
        ax.set_ylim(0, min(1, np.max(np.sqrt(np.diag(tot_pred_sys_frac_cov))) * 1.2))

    if own_figure:
        if savename is not None:
            plt.savefig(f"../plots/{savename}_systematic_breakdown.pdf")
        if show: plt.show()


def make_det_variation_histogram(var, display_var, bins, display_bins, display_bin_centers, log_x=False, log_y=False,
        additional_scaling_factor=1.0, normalizing_POT=2.098e19+4.038e19, 
        page_num=None, savename=None, show=True, detvar_df=None,
        axes=None, fractional_difference=False, legend_fontsize=12):
    """Spectrum of each detector variation (top) and its ratio to the CV (bottom).  Each variation is
    compared with its own matched CV events, and drawn as cv_counts * (var / matched cv).
    axes=(ax_spectra, ax_ratio) draws into panels of an existing figure instead of a new one.
    fractional_difference=True shows (Var - CV)/CV instead of Var/CV, the same difference the
    DetVar covariance is built from."""

    own_figure = axes is None
    if own_figure:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05})
    else:
        ax1, ax2 = axes

    cv_df = detvar_df.filter(pl.col("vartype") == "CV")

    # the displayed total CV is the main DetVar CV group (13a + run 3b 1mil + run 4d/5 CVs),
    # which leaves out the run 3b 500k CV that would double count run 3b
    # (see df_helpers.detvar_weight_col)
    cv_display_df = cv_df.filter(pl.col(DETVAR_WEIGHT_COL).is_not_null())

    cv_counts = np.histogram(get_vals(cv_display_df, var), weights=get_vals(cv_display_df, DETVAR_WEIGHT_COL)*additional_scaling_factor, bins=bins)[0]
    min_nonzero_y = np.min(cv_counts[cv_counts > 0])
    max_y = np.max(cv_counts)
    ax1.hist(display_bin_centers, weights=cv_counts, bins=display_bins, histtype="step", color="k", lw=2, zorder=-1, label="CV")

    ratios_by_var_dic = {}

    detvar_plot_vartypes = ["LYAtt", "LYDown", "LYRayleigh", "WireModX", "WireModYZ", "WireModThetaXZ", "WireModThetaYZ", "Recomb2", "SCE"]

    total_cv_weight = np.sum(get_vals(cv_display_df, DETVAR_WEIGHT_COL))
    # fixed colour per variation, matching the order (and so the colours) of the DetVar breakdown plot
    vartype_colors = {vartype: f"C{i}" for i, vartype in enumerate(detvar_plot_vartypes)}
    for vartype in detvar_plot_vartypes:
        curr_df = detvar_df.filter(pl.col("vartype") == vartype)

        if curr_df.height == 0:
            continue

        # match within this variation's CV group, weighted by that group's weight column
        weight_col = detvar_weight_col(vartype)
        group_cv_df = cv_df.filter(pl.col(weight_col).is_not_null())
        matching_cv_df = group_cv_df.join(curr_df.select(DETVAR_MATCH_KEYS), on=DETVAR_MATCH_KEYS, how="inner")

        matching_cv_weight = np.sum(get_vals(matching_cv_df, weight_col))
        match_weight = total_cv_weight / matching_cv_weight

        matching_curr_df = curr_df.join(matching_cv_df.select(DETVAR_MATCH_KEYS), on=DETVAR_MATCH_KEYS, how="inner")

        matching_cv_counts = np.histogram(get_vals(matching_cv_df, var), weights=get_vals(matching_cv_df, weight_col)*additional_scaling_factor*match_weight, bins=bins)[0]
        matching_var_counts = np.histogram(get_vals(matching_curr_df, var), weights=get_vals(matching_curr_df, weight_col)*additional_scaling_factor*match_weight, bins=bins)[0]

        # bins with no matched CV events have no defined ratio; they are drawn at Var/CV = 1
        var_over_cv_ratio = np.divide(matching_var_counts, matching_cv_counts, out=np.ones_like(cv_counts, dtype=float), where=(matching_cv_counts > 0))
        scaled_var_over_cv_ratio = var_over_cv_ratio * cv_counts

        ax1.hist(display_bin_centers, weights=scaled_var_over_cv_ratio, bins=display_bins, label=vartype, histtype="step", color=vartype_colors[vartype])

        ratios_by_var_dic[vartype] = var_over_cv_ratio

        min_nonzero_y = min(min_nonzero_y, np.min(scaled_var_over_cv_ratio[scaled_var_over_cv_ratio > 0]))
        max_y = max(max_y, np.max(scaled_var_over_cv_ratio))

    ax1.set_xticklabels([])

    for vartype, ratios in ratios_by_var_dic.items():
        custom_step(display_bins, ratios - 1 if fractional_difference else ratios, ax=ax2, label=vartype, color=vartype_colors[vartype])

    reference = 0 if fractional_difference else 1
    ax2.axhline(y=reference, color='k', linestyle='--', linewidth=1)
    ax2.set_xlabel(display_var)
    ax2.set_ylabel("(Var $-$ CV)/CV" if fractional_difference else "Var/CV")
    ax2.set_xlim(display_bins[0], display_bins[-1])
    if fractional_difference:
        # symmetric range that fits the largest difference, between +-0.1 and +-1
        max_abs_diff = max([np.max(np.abs(r - 1)) for r in ratios_by_var_dic.values()], default=0)
        half_range = min(1, max(0.1, 1.2 * max_abs_diff))
        ax2.set_ylim(-half_range, half_range)
    else:
        ax2.set_ylim(0.75, 1.25)
    if log_x:
        ax2.set_xscale("log")

    ax1.set_ylabel(f"MC Pred counts (no Dirt/EXT)")
    ax1.set_xlim(display_bins[0], display_bins[-1])
    if log_x:
        ax1.set_xscale("log")
    if log_y:
        ax1.set_yscale("log")
        ax1.set_ylim(min_nonzero_y / 10, max_y * 10)
    else:
        ax1.set_ylim(0, max_y * 1.2)
    ax1.legend(ncol=1, loc='upper right', fontsize=legend_fontsize)

    if own_figure:
        if page_num is not None:
            ax2.text(-0.1, -0.3, f"{page_num}", transform=ax2.transAxes, fontsize=8, ha="left", va="bottom")
        if savename is not None:
            plt.savefig(f"../plots/{savename}_det_variation_histograms.pdf")
        if show: plt.show()

def make_histogram_plot(

        # core information for plot
        pred_sel_df=None, data_sel_df=None, pred_and_data_sel_df=None, 
        bins=None, include_overflow=True, include_underflow=False, log_x=False, log_y=False, 
        var=None, display_var=None, breakdown_type="del1g_detailed",
        net_weight_var="wc_net_weight_open_data",
        title=None, savename=None,
        iso1g_norm_factor=None, del1g_norm_factor=None,
        include_data=True, additional_scaling_factor=1.0, data_type="Runs 1-5 Open Data",
        pred_normalizing_POT=None,
        include_legend=True, show=True,
        page_num=None,
        include_ratio=True, include_decomposition=False,
        legend_fontsize=6,
        legend_ncol=2,
        legend_loc='upper right',
        vertical_lines=None,  # x positions of dashed black guide lines (e.g. a BDT cut), drawn on the main and ratio panels
        xtick_labels=None,  # one label per bin, drawn (rotated) at the bin centers on the bottom panel, for categorical x axes
        ylim=None,
        yticks=None,

        # information for optional systematics
        selname=None,
        dont_load_rw_from_systematic_cache=False, dont_load_detvar_from_systematic_cache=False,
        use_rw_systematics=False, weights_df=None,
        require_all_rw_events=False,  # raise SuspectedPolarsCorruption if any prediction event lacks weights
        use_detvar_systematics=False, detvar_df=None,
        use_detvar_bootstrapping=True, num_bootstrap_rounds_detvar=None, num_bootstrap_samples_detvar=None,  # None = exact analytic bootstrap limit
        detvar_sys_frac_cov_dic_override=None,  # {name: fractional MC covariance} used instead of computing the DetVar covariances (e.g. a decorrelated Recomb2); detvar_df is still used for the variation panels
        return_p_value_info=False,

        # optional detector variation histogram plot
        plot_det_variations=False,

        # optional systematics breakdown plot
        plot_sys_breakdown=False,
        include_total=True, include_pred_stat=True, include_data_stat=False,
        include_rw=True, just_genie_breakdown=False,
        include_detvar=True, just_detvar_breakdown=False,
        print_sys_breakdown=False,

        # optional detvar-only fractional uncertainty breakdown plot
        plot_detvar_breakdown=False,

        # optional right-hand column on the same page: full systematic breakdown (top) and
        # DetVar breakdown (bottom); requires use_rw_systematics and use_detvar_systematics
        include_sys_breakdown_panels=False,
        # optional column on the same page: each DetVar variation's spectrum (top) and its
        # (Var - CV)/CV fractional difference (bottom); requires use_detvar_systematics
        include_detvar_variation_panels=False,

        # optional saving of prediction covariance matrix
        save_pred_cov_matrix=False,

        ):

    if include_decomposition and not include_ratio:
        raise ValueError("include_decomposition requires include_ratio to be True")
    if include_decomposition and not include_data:
        raise ValueError("include_decomposition requires include_data to be True")
    if include_decomposition and not use_rw_systematics:
        raise ValueError("include_decomposition requires use_rw_systematics to be True")
    if include_sys_breakdown_panels and not (use_rw_systematics and use_detvar_systematics):
        raise ValueError("include_sys_breakdown_panels requires use_rw_systematics and use_detvar_systematics to be True")
    if include_detvar_variation_panels and not use_detvar_systematics:
        raise ValueError("include_detvar_variation_panels requires use_detvar_systematics to be True")

    if isinstance(detvar_df, pl.LazyFrame):
        # the DetVar code below needs an eager df; collect only the columns it uses (reading the whole
        # DetVar file would take ~160 GB)
        detvar_df = collect_detvar_columns(detvar_df, var)

    if pred_and_data_sel_df is not None:
        pred_sel_df = pred_and_data_sel_df.filter(pl.col("filetype") != "data")
        data_sel_df = pred_and_data_sel_df.filter(pl.col("filetype") == "data")
    elif pred_sel_df is None:
        raise ValueError("Either pred_sel_df and or pred_and_data_sel_df must be provided")

    # POT the prediction is normalized to, read from the df's norm_goal_pot_<config>
    # column (per-run-period when filtered to one period, total when combined).
    # An explicitly-passed pred_normalizing_POT overrides this.  If it still can't be
    # determined, raise rather than guess, to avoid showing a misleading POT.
    if pred_normalizing_POT is None:
        pred_normalizing_POT = derive_normalizing_POT(pred_sel_df, net_weight_var)
    if pred_normalizing_POT is None:
        raise ValueError(
            f"Could not determine the prediction normalizing POT for net_weight_var={net_weight_var!r}. "
            f"Either pass pred_normalizing_POT explicitly, or use a net-weight column whose "
            f"norm_goal_pot_<config> / normalizing_run_period_<config> helper columns are present in the "
            f"dataframe (see NET_WEIGHT_CONFIG_NAME)."
        )

    if bins is None: # automatically calculate binning
        pred_vals = get_vals(pred_sel_df, var)
        if include_data:
            data_vals = get_vals(data_sel_df, var)
            all_vals = np.concatenate([pred_vals, data_vals])
        else:
            all_vals = pred_vals

        bins, display_bins, display_bin_centers, log_x, sentinel_bins = auto_binning(all_vals, return_sentinel_bins=True)
    else:
        sentinel_bins = []
        bins, display_bins = add_underflow_overflow(bins, bins, include_overflow, include_underflow, log_x)
        if log_x:
            display_bin_centers = np.sqrt(display_bins[:-1] * display_bins[1:])
        else:
            display_bin_centers = (display_bins[:-1] + display_bins[1:]) / 2


    # plotting the main histogram prediction, optionally with ratio and decomposition
    extra_columns = int(include_sys_breakdown_panels) + int(include_detvar_variation_panels)
    if extra_columns:
        # the usual panels in the left column, each set of extra panels in a column to its right
        fig_height = 12 if include_decomposition else (8 if include_ratio else 6)
        fig = plt.figure(figsize=(10 * (1 + extra_columns), fig_height))
        outer_gs = gridspec.GridSpec(1, 1 + extra_columns, figure=fig, wspace=0.2)
        left_spec = outer_gs[0]
        next_column = 1
    if include_sys_breakdown_panels:
        breakdown_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer_gs[next_column], height_ratios=[1, 0.01, 1])
        next_column += 1
        ax_sys_breakdown = fig.add_subplot(breakdown_gs[0])
        # breakdown_gs[1] is left blank as a spacer
        ax_detvar_breakdown = fig.add_subplot(breakdown_gs[2])
    if include_detvar_variation_panels:
        variation_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[next_column], height_ratios=[2, 1], hspace=0.05)
        next_column += 1
        ax_variation_spectra = fig.add_subplot(variation_gs[0])
        ax_variation_frac_diff = fig.add_subplot(variation_gs[1])
    if include_decomposition:
        if extra_columns:
            gs = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=left_spec, height_ratios=[2, 1, 0.01, 1])
        else:
            fig = plt.figure(figsize=(10, 12))
            gs = gridspec.GridSpec(4, 1, height_ratios=[2, 1, 0.01, 1])
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        # gs[2] is left blank as a spacer
        ax3 = fig.add_subplot(gs[3])
    elif include_ratio:
        if extra_columns:
            ratio_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=left_spec, height_ratios=[2, 1], hspace=0.05)
            ax1, ax2 = fig.add_subplot(ratio_gs[0]), fig.add_subplot(ratio_gs[1])
        else:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05})
    elif extra_columns:
        ax1 = fig.add_subplot(left_spec)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))

    # making the total prediction histogram with breakdown categories
    if breakdown_type == "del1g_detailed":
        breakdown_labels = del1g_detailed_category_labels
        breakdown_labels_latex = del1g_detailed_category_labels_latex
        breakdown_colors = del1g_detailed_category_colors
        breakdown_hatches = del1g_detailed_category_hatches
        breakdown_queries = del1g_detailed_category_queries
    elif breakdown_type == "filetype":
        breakdown_labels = filetype_category_labels
        breakdown_labels_latex = filetype_category_labels
        breakdown_colors = filetype_category_colors
        breakdown_hatches = filetype_category_hatches
        breakdown_queries = []
        for label_i in range(len(breakdown_labels)):
            breakdown_queries.append(pl.col("filetype_signal_category") == label_i)
    elif breakdown_type == "erin_categories":
        breakdown_labels = erin_category_labels
        breakdown_labels_latex = erin_category_labels_latex
        breakdown_colors = erin_category_colors
        breakdown_hatches = erin_category_hatches
        breakdown_queries = erin_category_queries
    elif breakdown_type == "erin_Np0p_categories":
        breakdown_labels = erin_Np0p_category_labels
        breakdown_labels_latex = erin_Np0p_category_labels_latex
        breakdown_colors = erin_Np0p_category_colors
        breakdown_hatches = erin_Np0p_category_hatches
        breakdown_queries = erin_Np0p_category_queries
    elif breakdown_type == "erin_Np0pNn0n_categories":
        breakdown_labels = erin_Np0pNn0n_category_labels
        breakdown_labels_latex = erin_Np0pNn0n_category_labels_latex
        breakdown_colors = erin_Np0pNn0n_category_colors
        breakdown_hatches = erin_Np0pNn0n_category_hatches
        breakdown_queries = erin_Np0pNn0n_category_queries
    elif breakdown_type == "erin_Np0pNn0n_pi0_categories":
        breakdown_labels = erin_Np0pNn0n_pi0_category_labels
        breakdown_labels_latex = erin_Np0pNn0n_pi0_category_labels_latex
        breakdown_colors = erin_Np0pNn0n_pi0_category_colors
        breakdown_hatches = erin_Np0pNn0n_pi0_category_hatches
        breakdown_queries = erin_Np0pNn0n_pi0_category_queries
    elif breakdown_type == "erin_intmode_categories":
        breakdown_labels = erin_intmode_category_labels
        breakdown_labels_latex = erin_intmode_category_labels_latex
        breakdown_colors = erin_intmode_category_colors
        breakdown_hatches = erin_intmode_category_hatches
        breakdown_queries = erin_intmode_category_queries
    else:
        raise ValueError(f"Invalid breakdown type: {breakdown_type}")
    breakdown_counts = []
    unweighted_breakdown_counts = []
    for breakdown_i, breakdown_label in enumerate(breakdown_labels):
        curr_df = pred_sel_df.filter(eval(breakdown_queries[breakdown_i], {'pl': pl, '__builtins__': {}}))
        vals = get_vals(curr_df, var)
        breakdown_counts.append(np.histogram(vals, weights=get_vals(curr_df, net_weight_var)*additional_scaling_factor, bins=bins)[0])
        unweighted_breakdown_counts.append(np.histogram(vals, bins=bins)[0])
    bottom = np.zeros(len(bins)-1)
    tot_pred = 0
    tot_unweighted_pred = 0
    for breakdown_i, (breakdown_label, breakdown_count, unweighted_breakdown_count, breakdown_color, breakdown_hatch, breakdown_label_latex) in enumerate(
                            zip(breakdown_labels, breakdown_counts, unweighted_breakdown_counts, breakdown_colors, breakdown_hatches, breakdown_labels_latex)):
        if "iso1g" in breakdown_label:
            if iso1g_norm_factor == None:
                continue
            breakdown_count = breakdown_count * iso1g_norm_factor
        elif "del1g" in breakdown_label:
            if del1g_norm_factor == None:
                continue
            breakdown_count = breakdown_count * del1g_norm_factor
        elif "data" in breakdown_label:
            continue
        elif "fullosc" in breakdown_label:
            continue
        curr_breakdown_label = f"{breakdown_label_latex}, {np.sum(breakdown_count):.1f} ({np.sum(unweighted_breakdown_count):.0f})"
        n, _, _ = ax1.hist(display_bin_centers, weights=breakdown_count, bins=display_bins, bottom=bottom if breakdown_i > 0 else None, 
                            color=breakdown_color, hatch=breakdown_hatch, label=curr_breakdown_label)
        ax1.hist(display_bin_centers, weights=breakdown_count, bins=display_bins, bottom=bottom if breakdown_i > 0 else None, histtype="step", color="k", lw=0.5)
        tot_pred += np.sum(breakdown_count)
        tot_unweighted_pred += np.sum(unweighted_breakdown_count)
        if breakdown_i == 0:
            bottom = n
        else:
            bottom += n

    pred_counts = np.histogram(get_vals(pred_sel_df, var), weights=get_vals(pred_sel_df, net_weight_var)*additional_scaling_factor, bins=bins)[0]
    mc_pred_df = pred_sel_df.filter(pl.col("filetype") != "ext")
    mc_pred_counts = np.histogram(get_vals(mc_pred_df, var), weights=get_vals(mc_pred_df, net_weight_var)*additional_scaling_factor, bins=bins)[0]
    
    max_y = np.max(pred_counts)
    ax1.plot([], [], c="k", lw=0.5, label=f"Total Pred: {tot_pred:.1f} ({tot_unweighted_pred:.0f})")

    # POT used for the prediction y-axis label; may be overridden by a known
    # data_type below.  None -> the y-axis label omits the POT.
    data_pot = pred_normalizing_POT

    # optionally including data points
    if include_data:
        data_counts = np.histogram(get_vals(data_sel_df, var), bins=bins)[0]
        max_y = max(max_y, np.max(data_counts))

        # data_type is a free-form descriptive label (e.g. "Runs 1-5 Open Data");
        # the POT is taken from data_pot (derived from the df above), so no POT
        # numbers are hardcoded here.
        data_label = f"{data_pot:.2e} POT {data_type} ({np.sum(data_counts)})"

        ax1.errorbar(display_bin_centers, data_counts, yerr=np.sqrt(data_counts), fmt="o", color="k", lw=0.5, 
                    capsize=2, capthick=1, markersize=2, label=data_label)

        diff = data_counts - pred_counts

    if use_detvar_systematics and not use_rw_systematics:
        raise ValueError("use_detvar_systematics requires use_rw_systematics to be True")

    # optionally including rw systematic uncertainties
    if use_rw_systematics:
        
        if selname is None:
            raise ValueError("selname must be provided if use_rw_systematics is True")

        rw_sys_frac_cov_dic = get_rw_sys_frac_cov_matrices(
            pred_sel_df.filter(pl.col("filetype") != "ext"), selname, var, bins, 
            dont_load_rw_from_systematic_cache=dont_load_rw_from_systematic_cache, weights_df=weights_df,
            net_weight_var=net_weight_var, require_all_events=require_all_rw_events,
        )
        combined_rw_sys_frac_cov = np.zeros((len(bins)-1, len(bins)-1))
        for rw_sys_frac_cov_name, rw_sys_frac_cov in rw_sys_frac_cov_dic.items():
            combined_rw_sys_frac_cov += rw_sys_frac_cov
        combined_rw_sys_cov = combined_rw_sys_frac_cov * np.outer(mc_pred_counts, mc_pred_counts) # fractional uncertainty on the MC pred, not including EXT
        # prediction-only plots (include_data=False) have no data, hence no data
        # statistical term -- data_counts is undefined there, so use a zero matrix
        data_stat_cov = get_data_stat_cov(data_counts, pred_counts) if include_data else np.zeros_like(combined_rw_sys_cov)
        pred_stat_cov = get_pred_stat_cov(get_vals(pred_sel_df, var), get_vals(pred_sel_df, net_weight_var), bins)
        nodetvar_sys_cov = combined_rw_sys_cov + data_stat_cov + pred_stat_cov
        denom = np.outer(pred_counts, pred_counts)
        nodetvar_sys_frac_cov = np.divide(nodetvar_sys_cov, denom, out=np.zeros_like(nodetvar_sys_cov), where=(denom != 0))
        nodetvar_sys_frac_cov = np.nan_to_num(nodetvar_sys_frac_cov, nan=0, posinf=0, neginf=0)
        nodetvar_pred_sys_cov = combined_rw_sys_cov + pred_stat_cov
        nodetvar_pred_sys_frac_cov = np.divide(nodetvar_pred_sys_cov, denom, out=np.zeros_like(nodetvar_pred_sys_cov), where=(denom != 0))
        nodetvar_pred_sys_frac_cov = np.nan_to_num(nodetvar_pred_sys_frac_cov, nan=0, posinf=0, neginf=0)
        nodetvar_pred_sys_frac_errors = np.sqrt(np.diag(nodetvar_pred_sys_frac_cov))
        for i in range(len(pred_counts)):
            abs_err = nodetvar_pred_sys_frac_errors[i] * pred_counts[i]
            left = display_bins[i]
            width = display_bins[i+1] - display_bins[i]
            bottom_y = pred_counts[i] - abs_err
            rect = Rectangle(
                (left, bottom_y),
                width,
                2 * abs_err,
                hatch="/////",
                fill=False,
                edgecolor="k",
                linewidth=0,
                label="No-DetVar. Syst. Uncert." if i == 0 else None,
            )
            ax1.add_patch(rect)

        # optionally including detvar systematic uncertainties
        if use_detvar_systematics:
            if detvar_df is None:
                raise ValueError("detvar_df must be provided if use_detvar_systematics is True")

            if detvar_sys_frac_cov_dic_override is not None:
                detvar_sys_frac_cov_dic = detvar_sys_frac_cov_dic_override
            else:
                detvar_sys_frac_cov_dic = get_detvar_sys_frac_cov_matrices(
                    detvar_df, selname, var, bins,
                    dont_load_detvar_from_systematic_cache=dont_load_detvar_from_systematic_cache,
                    use_detvar_bootstrapping=use_detvar_bootstrapping, num_bootstrap_rounds_detvar=num_bootstrap_rounds_detvar,
                    num_bootstrap_samples_detvar=num_bootstrap_samples_detvar,
                )
            combined_detvar_sys_frac_cov_mc = np.zeros((len(bins)-1, len(bins)-1))
            for detvar_sys_frac_cov_name, detvar_sys_frac_cov in detvar_sys_frac_cov_dic.items():
                combined_detvar_sys_frac_cov_mc += detvar_sys_frac_cov
            combined_detvar_sys_cov = combined_detvar_sys_frac_cov_mc * np.outer(mc_pred_counts, mc_pred_counts) # fractional uncertainty on the MC pred, not including EXT
            denom = np.outer(pred_counts, pred_counts)
            combined_detvar_sys_frac_cov = np.divide(combined_detvar_sys_cov, denom, out=np.zeros_like(combined_detvar_sys_cov), where=(denom != 0))
            combined_detvar_sys_frac_cov = np.nan_to_num(combined_detvar_sys_frac_cov, nan=0, posinf=0, neginf=0)
            tot_sys_cov = combined_detvar_sys_cov + combined_rw_sys_cov + data_stat_cov + pred_stat_cov
            tot_sys_frac_cov = np.divide(tot_sys_cov, denom, out=np.zeros_like(tot_sys_cov), where=(denom != 0))
            tot_sys_frac_cov = np.nan_to_num(tot_sys_frac_cov, nan=0, posinf=0, neginf=0)
            tot_pred_sys_cov = combined_detvar_sys_cov + combined_rw_sys_cov + pred_stat_cov
            tot_pred_sys_frac_cov = np.divide(tot_pred_sys_cov, denom, out=np.zeros_like(tot_pred_sys_cov), where=(denom != 0))
            tot_pred_sys_frac_cov = np.nan_to_num(tot_pred_sys_frac_cov, nan=0, posinf=0, neginf=0)
            tot_pred_sys_frac_errors = np.sqrt(np.diag(tot_pred_sys_frac_cov))

            for i in range(len(pred_counts)):
                abs_err = tot_pred_sys_frac_errors[i] * pred_counts[i]
                left = display_bins[i]
                width = display_bins[i+1] - display_bins[i]
                bottom_y = pred_counts[i] - abs_err
                rect = Rectangle(
                    (left, bottom_y),
                    width,
                    2 * abs_err,
                    hatch=r"\\\\\\",
                    fill=False,
                    edgecolor="k",
                    linewidth=0,
                    label="Tot. Syst. Uncert." if i == 0 else None,
                )
                ax1.add_patch(rect)

        if include_data:
            empty_indices = np.where(data_counts <= 1)[0] # removing bins with low data counts for the chi2 calculation
            if len(empty_indices) > 0:
                #print("removing bins with 0 or 1 data counts at indices:", empty_indices)
                diff = np.delete(diff, empty_indices)
                nodetvar_sys_cov = np.delete(nodetvar_sys_cov, empty_indices, axis=0)
                nodetvar_sys_cov = np.delete(nodetvar_sys_cov, empty_indices, axis=1)
            
            try:
                nodetvar_sys_cov_inv = np.linalg.inv(nodetvar_sys_cov)
                nodetvar_inverse_success = True
            except:
                nodetvar_inverse_success = False
                print(f"WARNING: rw_tot_cov is not invertible, using pseudo-inverse")
                nodetvar_sys_cov_inv = np.linalg.pinv(nodetvar_sys_cov)
            nodetvar_chi2 = diff @ nodetvar_sys_cov_inv @ diff
            if np.isnan(nodetvar_chi2):
                raise ValueError("nodetvar_chi2 is nan! nodetvar_sys_cov diagonal is:", np.diag(nodetvar_sys_cov))
            ndf = len(diff) # don't include totally empty bins in the ndf
            nodetvar_p_value, nodetvar_sigma = get_significance(nodetvar_chi2, ndf)
            s = ""
            if not nodetvar_inverse_success:
                s += "WARNING: nodetvar_sys_cov is not invertible, using pseudo-inverse\n"
            s += f"No DetVar: $\chi^2/ndf$ = {nodetvar_chi2:.2f}/{ndf}, p = {nodetvar_p_value:.2e}, $\sigma$ = {nodetvar_sigma:.2f}"

            p_value_info_dic = {}
            p_value_info_dic["var"] = var
            p_value_info_dic["nodetvar_chi2"] = nodetvar_chi2
            p_value_info_dic["nodetvar_p_value"] = nodetvar_p_value
            p_value_info_dic["nodetvar_sigma"] = nodetvar_sigma
            p_value_info_dic["nodetvar_inverse_success"] = nodetvar_inverse_success

            if use_detvar_systematics:

                tot_sys_cov = np.delete(tot_sys_cov, empty_indices, axis=0)
                tot_sys_cov = np.delete(tot_sys_cov, empty_indices, axis=1)
                try:
                    tot_sys_cov_inv = np.linalg.inv(tot_sys_cov)
                    tot_inverse_success = True
                except:
                    tot_inverse_success = False
                    print(f"WARNING: tot_sys_cov is not invertible, using pseudo-inverse")
                    tot_sys_cov_inv = np.linalg.pinv(tot_sys_cov)
                tot_chi2 = diff @ tot_sys_cov_inv @ diff
                if np.isnan(tot_chi2):
                    raise ValueError("tot_chi2 is nan! tot_sys_cov diagonal is:", np.diag(tot_sys_cov))
                ndf = len(diff) # don't include totally empty bins in the ndf
                tot_p_value, tot_sigma = get_significance(tot_chi2, ndf)
                s += "\n"
                if not tot_inverse_success:
                    s += "WARNING: tot_sys_cov is not invertible, using pseudo-inverse\n"
                s += f"$\chi^2/ndf$ = {tot_chi2:.2f}/{ndf}, p = {tot_p_value:.2e}, $\sigma$ = {tot_sigma:.2f}"

                p_value_info_dic["tot_chi2"] = tot_chi2
                p_value_info_dic["tot_p_value"] = tot_p_value
                p_value_info_dic["tot_sigma"] = tot_sigma
                p_value_info_dic["tot_inverse_success"] = tot_inverse_success
                p_value_info_dic["ndf"] = ndf

            ax1.text(0.03, 0.97, s, transform=ax1.transAxes, fontsize=8, ha="left", va="top")

    if display_var is None:
        display_var = var
    
    if additional_scaling_factor != 1.0:
        ax1.set_ylabel(f"Counts (weighted\nto {additional_scaling_factor*data_pot:.2e} POT)")
    else:
        ax1.set_ylabel(f"Counts (weighted\nto {data_pot:.2e} POT)")
    ax1.set_title(title)
    ax1.set_xlim(display_bins[0], display_bins[-1])
    if log_x:
        ax1.set_xscale("log")
    if log_y:
        ax1.set_yscale("log")
        ax1.set_ylim(0.01, max_y * 10)
    else:
        ax1.set_ylim(0, max_y * 1.2)

    if ylim is not None:
        ax1.set_ylim(ylim)
    if yticks is not None:
        ax1.set_yticks(yticks)
    if include_legend:
        ax1.legend(ncol=legend_ncol, loc=legend_loc, fontsize=legend_fontsize)
    
    if include_ratio:
        ax1.set_xticklabels([])
            
        ratio = np.zeros_like(pred_counts)
        ratio_err_data = np.zeros_like(pred_counts)
        
        for i in range(len(pred_counts)):
            if pred_counts[i] > 0:
                ratio[i] = data_counts[i] / pred_counts[i]
                ratio_err_data[i] = np.sqrt(data_counts[i]) / pred_counts[i]
        
        # Plot data points with error bars
        if include_data:
            ax2.errorbar(display_bin_centers, ratio, yerr=ratio_err_data, fmt="o", color="k", lw=0.5,
                        capsize=2, capthick=1, markersize=2, label="Data/Pred")
        
        # Plot prediction uncertainty band if systematics are available
        if use_rw_systematics:
            for i in range(len(pred_counts)):
                if pred_counts[i] > 0:
                    left = display_bins[i]
                    width = display_bins[i+1] - display_bins[i]

                    bottom_y = 1 - nodetvar_pred_sys_frac_errors[i]
                    rect = Rectangle(
                        (left, bottom_y),
                        width,
                        2 * nodetvar_pred_sys_frac_errors[i],
                        hatch="/////",
                        fill=False,
                        edgecolor="k",
                        linewidth=0,
                    )
                    ax2.add_patch(rect)

                    if use_detvar_systematics:
                        bottom_y = 1 - tot_pred_sys_frac_errors[i]
                        rect = Rectangle(
                            (left, bottom_y),
                            width,
                            2 * tot_pred_sys_frac_errors[i],
                            hatch=r"\\\\\\",
                            fill=False,
                            edgecolor="k",
                            linewidth=0,
                        )
                        ax2.add_patch(rect)
        
        # Draw horizontal line at 1
        ax2.axhline(y=1, color='k', linestyle='--', linewidth=1)
        
        ax2.set_xlabel(display_var)
        ax2.set_ylabel("Data/Pred")
        ax2.set_xlim(display_bins[0], display_bins[-1])
        ax2.set_ylim(0, 2)
        if log_x:
            ax2.set_xscale("log")

    else:
        # Set x-axis label on main plot when ratio panel is not included
        ax1.set_xlabel(display_var)
        

    if include_decomposition:

        nodetvar_epsilons = chi2_decomposition(diff, nodetvar_sys_cov)
        tot_epsilons = chi2_decomposition(diff, tot_sys_cov)
        num_components = len(nodetvar_epsilons)

        ax3.axhline(y=0, color='grey', linestyle='--', linewidth=1)

        ax3.fill_between([-0.5, num_components - 0.5], -3, -2, color='red', alpha=0.2)
        ax3.fill_between([-0.5, num_components - 0.5], -2, -1, color='gold', alpha=0.2)
        ax3.fill_between([-0.5, num_components - 0.5], -1, 1, color='lime', alpha=0.2)
        ax3.fill_between([-0.5, num_components - 0.5], 1, 2, color='gold', alpha=0.2)
        ax3.fill_between([-0.5, num_components - 0.5], 2, 3, color='red', alpha=0.2)

        ax3.scatter(np.arange(num_components), nodetvar_epsilons, color='b', label="No DetVar")
        ax3.scatter(np.arange(num_components), tot_epsilons, color='k', label="Tot")

        ax3.set_xlabel("Decomposition Index")
        ax3.set_ylabel(r"$\epsilon_i^2$")
        ax3.set_xlim(-0.5, num_components - 0.5)
        ax3.set_ylim(-5, 5)
        ax3.legend()

        nodetvar_max_local_sigma = np.max(np.abs(nodetvar_epsilons))
        tot_max_local_sigma = np.max(np.abs(tot_epsilons))

        nodetvar_max_local_p_value = get_significance(nodetvar_max_local_sigma**2, 1)[0]
        tot_max_local_p_value = get_significance(tot_max_local_sigma**2, 1)[0]

        nodetvar_global_p_value = 1 - (1 - nodetvar_max_local_p_value)**num_components
        tot_global_p_value = 1 - (1 - tot_max_local_p_value)**num_components

        nodetvar_global_sigma = get_significance_from_p_value(nodetvar_global_p_value)
        tot_global_sigma = get_significance_from_p_value(tot_global_p_value)

        #nodetvar_str = f"No DetVar: max local $\sigma$ = {nodetvar_max_local_sigma:.2f}, p = {nodetvar_max_local_p_value:.2e}; global $\sigma$ = {nodetvar_global_sigma:.2f}, p = {nodetvar_global_p_value:.2e}"
        #tot_str = f"Tot: max local $\sigma$ = {tot_max_local_sigma:.2f}, p = {tot_max_local_p_value:.2e}; global $\sigma$ = {tot_global_sigma:.2f}, p = {tot_global_p_value:.2e}"

        nodetvar_str = f"No DetVar: max local $\sigma$ = {nodetvar_max_local_sigma:.2f}, global $\sigma$ = {nodetvar_global_sigma:.2f}"
        tot_str = f"Tot: max local $\sigma$ = {tot_max_local_sigma:.2f}, global $\sigma$ = {tot_global_sigma:.2f}"

        p_value_info_dic["nodetvar_max_local_sigma"] = nodetvar_max_local_sigma
        p_value_info_dic["nodetvar_global_sigma"] = nodetvar_global_sigma
        p_value_info_dic["tot_max_local_sigma"] = tot_max_local_sigma
        p_value_info_dic["tot_global_sigma"] = tot_global_sigma
        p_value_info_dic["nodetvar_max_local_p_value"] = nodetvar_max_local_p_value
        p_value_info_dic["nodetvar_global_p_value"] = nodetvar_global_p_value
        p_value_info_dic["tot_max_local_p_value"] = tot_max_local_p_value
        p_value_info_dic["tot_global_p_value"] = tot_global_p_value

        ax3.text(0.03, 0.97, nodetvar_str + "\n" + tot_str, transform=ax3.transAxes, fontsize=8, ha="left", va="top")

    if page_num is not None:
        if include_ratio and not include_decomposition:
            ax2.text(-0.1, -0.3, f"{page_num}", transform=ax2.transAxes, fontsize=8, ha="left", va="bottom")
        elif include_decomposition:
            ax3.text(-0.1, -0.3, f"{page_num}", transform=ax3.transAxes, fontsize=8, ha="left", va="bottom")
        else:
            ax1.text(-0.1, -0.3, f"{page_num}", transform=ax1.transAxes, fontsize=8, ha="left", va="bottom")
    if include_sys_breakdown_panels:
        make_sys_frac_error_plot(tot_sys_frac_cov, tot_pred_sys_frac_cov, rw_sys_frac_cov_dic, detvar_sys_frac_cov_dic, pred_stat_cov, data_stat_cov,
            mc_pred_counts, pred_counts, display_var, display_bins, log_x,
            include_total=True, include_pred_stat=True, include_data_stat=False,
            include_rw=True, just_genie_breakdown=False,
            include_detvar=True, just_detvar_breakdown=False, detvar_df=detvar_df,
            ax=ax_sys_breakdown, title="Systematic Breakdown", legend_fontsize=8)
        make_sys_frac_error_plot(tot_sys_frac_cov, tot_pred_sys_frac_cov, rw_sys_frac_cov_dic, detvar_sys_frac_cov_dic, pred_stat_cov, data_stat_cov,
            mc_pred_counts, pred_counts, display_var, display_bins, log_x,
            include_total=False, include_pred_stat=False, include_data_stat=False,
            include_rw=False, just_genie_breakdown=False,
            include_detvar=True, just_detvar_breakdown=True, detvar_df=detvar_df,
            ax=ax_detvar_breakdown, title="DetVar Breakdown", legend_fontsize=8)

    if include_detvar_variation_panels:
        make_det_variation_histogram(var, display_var, bins, display_bins, display_bin_centers, log_x, log_y,
            additional_scaling_factor, detvar_df=detvar_df,
            axes=(ax_variation_spectra, ax_variation_frac_diff), fractional_difference=True, legend_fontsize=8)
        ax_variation_spectra.set_title("DetVar Variations")
        annotate_sentinel_bins([ax_variation_spectra, ax_variation_frac_diff], sentinel_bins, label_ax=ax_variation_frac_diff)
        ax_variation_spectra.tick_params(axis="x", which="both", labelbottom=False)

    annotate_sentinel_bins([ax1, ax2] if include_ratio else [ax1], sentinel_bins, label_ax=ax2 if include_ratio else ax1)
    if include_ratio:
        ax1.set_xticklabels([])
    if include_decomposition and sentinel_bins:
        widen_spacer_for_xlabel(fig, gs, spacer_row=2, upper_ax=ax2, upper_row=1, lower_ax=ax3)
    if include_sys_breakdown_panels:
        for breakdown_ax in (ax_sys_breakdown, ax_detvar_breakdown):
            annotate_sentinel_bins([breakdown_ax], sentinel_bins, label_ax=breakdown_ax)
        if sentinel_bins:
            widen_spacer_for_xlabel(fig, breakdown_gs, spacer_row=1, upper_ax=ax_sys_breakdown, upper_row=0, lower_ax=ax_detvar_breakdown,
                                    min_gap_px=60)  # leave room for the lower panel's title

    if xtick_labels is not None:
        tick_centers = display_bin_centers[:len(xtick_labels)]
        label_ax = ax2 if include_ratio else ax1
        for ax in ([ax1, ax2] if include_ratio else [ax1]):
            ax.set_xticks(tick_centers, xtick_labels if ax is label_ax else [""] * len(xtick_labels))
            ax.tick_params(axis="x", which="minor", bottom=False)
        label_ax.tick_params(axis="x", labelrotation=90, labelsize=8)

    if vertical_lines is not None:
        for x_line in vertical_lines:
            ax1.axvline(x_line, color="k", ls="--", lw=1)
            if include_ratio:
                ax2.axvline(x_line, color="k", ls="--", lw=1)

    if savename is not None:
        # rotated categorical tick labels can extend below the figure, so those plots are saved with a tight bbox
        bbox = "tight" if xtick_labels is not None else None
        plt.savefig(f"../plots/{savename}.pdf", bbox_inches=bbox)
        plt.savefig(f"../plots/{savename}.png", bbox_inches=bbox)

    if show: plt.show()

    if plot_det_variations:
        make_det_variation_histogram(var, display_var, bins, display_bins, display_bin_centers, log_x, log_y, 
        additional_scaling_factor, data_pot, 
        page_num, savename, show, detvar_df)


    if plot_sys_breakdown:
        if not use_rw_systematics or not use_detvar_systematics:
            raise ValueError("plot_sys_breakdown requires use_rw_systematics and use_detvar_systematics to be True")

        make_sys_frac_error_plot(tot_sys_frac_cov, tot_pred_sys_frac_cov, rw_sys_frac_cov_dic, detvar_sys_frac_cov_dic, pred_stat_cov, data_stat_cov,
            mc_pred_counts, pred_counts, display_var, display_bins, log_x, savename, show,
            include_total, include_pred_stat, include_data_stat,
            include_rw, just_genie_breakdown,
            include_detvar, just_detvar_breakdown, detvar_df,
            print_sys_breakdown)

    if plot_detvar_breakdown:
        if not use_detvar_systematics:
            raise ValueError("plot_detvar_breakdown requires use_detvar_systematics to be True")

        make_sys_frac_error_plot(tot_sys_frac_cov, tot_pred_sys_frac_cov, rw_sys_frac_cov_dic, detvar_sys_frac_cov_dic, pred_stat_cov, data_stat_cov,
            mc_pred_counts, pred_counts, display_var, display_bins, log_x, savename, show,
            include_total=False, include_pred_stat=False, include_data_stat=False,
            include_rw=False, just_genie_breakdown=False,
            include_detvar=True, just_detvar_breakdown=True, detvar_df=detvar_df,
            print_sys_breakdown=print_sys_breakdown)

    if save_pred_cov_matrix:
        if savename is None:
            raise ValueError("savename must be provided if save_pred_cov_matrix is True")
        if use_detvar_systematics:
            np.savetxt(f"../plots/{savename}_pred_cov_matrix_with_detvar.csv", tot_pred_sys_cov, delimiter=",")
            np.savetxt(f"../plots/{savename}_pred_cov_matrix_no_detvar.csv", nodetvar_pred_sys_cov, delimiter=",")
            np.savetxt(f"../plots/{savename}_pred_frac_cov_matrix_with_detvar.csv", tot_pred_sys_frac_cov, delimiter=",")
            np.savetxt(f"../plots/{savename}_pred_frac_cov_matrix_no_detvar.csv", nodetvar_pred_sys_frac_cov, delimiter=",")
        elif use_rw_systematics:
            np.savetxt(f"../plots/{savename}_pred_cov_matrix_no_detvar.csv", nodetvar_pred_sys_cov, delimiter=",")
            np.savetxt(f"../plots/{savename}_pred_frac_cov_matrix_no_detvar.csv", nodetvar_pred_sys_frac_cov, delimiter=",")
        else:
            pred_stat_cov = get_pred_stat_cov(get_vals(pred_sel_df, var), get_vals(pred_sel_df, net_weight_var), bins)
            denom = np.outer(pred_counts, pred_counts)
            pred_stat_frac_cov = np.divide(pred_stat_cov, denom, out=np.zeros_like(pred_stat_cov), where=(denom != 0))
            np.savetxt(f"../plots/{savename}_pred_cov_matrix.csv", pred_stat_cov, delimiter=",")
            np.savetxt(f"../plots/{savename}_pred_frac_cov_matrix.csv", pred_stat_frac_cov, delimiter=",")

    if return_p_value_info:
        return p_value_info_dic
    
