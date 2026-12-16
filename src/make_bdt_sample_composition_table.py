"""Print the LaTeX table of BDT training / validation / test event counts per truth category
(tab:bdt_sample_composition in the internal note), using the same event selection as train.py
(add_bdt_role_columns + select_training_events, del1g_simple categories).

Usage:
    python src/make_bdt_sample_composition_table.py [> table.tex]
"""
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from file_locations import intermediate_files_location
from bdt_training_setup import add_bdt_role_columns, select_training_events, get_signal_categories
from signal_categories import train_category_labels_latex

# short names for the "Source samples" column (every sample in a category is listed, largest first)
SOURCE_NAMES = {
    "isotropic_one_gamma_overlay": "iso1g",
    "delete_one_gamma_overlay": "del1g",
    "ncdeltarad_overlay": r"NC$\Delta$rad",
    "nc_pi0_overlay": r"NC$\pi^0$",
    "nu_overlay": r"$\nu$",
    "numucc_pi0_overlay": r"$\nu_\mu$CC$\pi^0$",
    "nue_overlay": r"$\nu_e$",
    "dirt_overlay": "dirt",
    "ext": "EXT",
}

def fmt(n):
    return f"{n:,}".replace(",", r"\,")


if __name__ == "__main__":
    labels, cat_var = get_signal_categories("del1g_simple")
    lf = add_bdt_role_columns(pl.scan_parquet(f"{intermediate_files_location}/presel_df_train_vars.parquet"))
    df = select_training_events(lf, "del1g_simple").select(cat_var, "bdt_role", "filetype").collect()

    counts = df.group_by(cat_var, "bdt_role").len()
    sources = df.group_by(cat_var, "filetype").len()
    unknown = set(sources["filetype"]) - set(SOURCE_NAMES)
    if unknown:
        raise ValueError(f"no short name for filetypes {sorted(unknown)}; add them to SOURCE_NAMES")

    def n(cat, role):
        r = counts.filter((pl.col(cat_var) == cat) & (pl.col("bdt_role") == role))["len"]
        return int(r[0]) if len(r) else 0

    rows, totals = [], {"train": 0, "validation": 0, "test": 0}
    for cat, label in enumerate(train_category_labels_latex):
        cat_sources = sources.filter(pl.col(cat_var) == cat).sort("len", descending=True)
        names = [SOURCE_NAMES[ft] for ft in cat_sources["filetype"]]
        vals = [n(cat, role) for role in totals]
        for role, v in zip(totals, vals):
            totals[role] += v
        rows.append(f"{cat:<2} & {label:<28} & {fmt(vals[0]):>11} & {fmt(vals[1]):>10} & {fmt(vals[2]):>11} & {', '.join(names)} \\\\")

    n_outside = df.filter(~pl.col(cat_var).is_between(0, len(labels) - 1)).height
    if n_outside:
        raise ValueError(f"{n_outside} events have a category outside 0..{len(labels) - 1}")

    print(r"""\begin{table}[H]
\centering
\caption{Number of events in the training, validation, and test samples for each BDT truth category.
Events are assigned by \texttt{train\_test\_score}: [0, 0.4) training, [0.4, 0.5) validation
(early stopping), and [0.5, 1) test. Events from real data, NuWro and GiBUU fake data, the
fullosc sample, and the dedicated $\nu_\mu$CC radiative-correction sample are never trained on.
True NC and $\nu_\mu$CC $\Delta$ radiative events and NC coherent 1$\gamma$ events are also left out.
All events pass the WC generic neutrino preselection.}
\label{tab:bdt_sample_composition}
\begin{tabular}{rlrrrl}
\toprule
& Truth category & Train & Validation & Test & Source samples \\
\midrule""")
    print("\n".join(rows))
    print(r"\midrule")
    print(f"   & Total & {fmt(totals['train'])} & {fmt(totals['validation'])} & {fmt(totals['test'])} & \\\\")
    print(r"""\bottomrule
\end{tabular}
\end{table}""")
