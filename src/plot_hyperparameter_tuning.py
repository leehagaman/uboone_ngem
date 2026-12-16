"""Plots explaining an Optuna hyperparameter-tuning study (hyperparameter_tuning.py), for the internal note.

Writes to plots/hyperparameter_tuning/:
    hp_optimization_history   validation log loss of every trial vs trial number, with the running best
    hp_learning_curves        validation log loss vs boosting round for every trial (pruned trials stop early)
    hp_parameter_scans        validation log loss vs each tuned hyperparameter (completed trials)
    hp_param_importances      fANOVA importance of each hyperparameter for the validation log loss
and prints the default / tuned hyperparameter LaTeX table.

Usage:
    python src/plot_hyperparameter_tuning.py [--study_name hp_2026_11_29]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HP_DIR = os.path.join(REPO, "hyperparameter_tuning_outputs")
PLOT_DIR = os.path.join(REPO, "plots", "hyperparameter_tuning")

# same as hyperparameter_tuning.py (search ranges of make_objective, defaults of DEFAULT_PARAMS)
SEARCH_SPACE = {
    # name: (low, high, log, LaTeX label)
    "max_depth": (2, 20, False, "Maximum tree depth"),
    "subsample": (0.5, 1.0, False, "Row subsampling"),
    "colsample_bytree": (0.2, 1.0, False, "Column subsampling per tree"),
    "min_child_weight": (0.1, 1e4, True, "Minimum child weight"),
    "reg_lambda": (1e-3, 1e4, True, r"L2 regularization $\lambda$"),
    "reg_alpha": (1e-4, 1e3, True, r"L1 regularization $\alpha$"),
}
XGB_DEFAULTS = {"max_depth": 6, "subsample": 1.0, "colsample_bytree": 1.0,
                "min_child_weight": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0}

COMPLETE_COLOR = "#2a6fdb"
PRUNED_COLOR = "#9aa0a6"
BEST_COLOR = "#d1495b"
DEFAULT_COLOR = "#222222"

plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PLOT_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"saved {PLOT_DIR}/{name}.pdf/png")


def last_value(trial):
    """Final validation log loss of a trial: its objective if complete, else its last reported round."""
    if trial.state == optuna.trial.TrialState.COMPLETE:
        return trial.value
    steps = sorted(trial.intermediate_values)
    return trial.intermediate_values[steps[-1]] if steps else np.nan


def plot_history(complete, pruned, best, default, seeded, ylim):
    fig, ax = plt.subplots(figsize=(9, 5))
    # pruned trials stopped after ~50-100 rounds at a loss far above the plotted range, so they are
    # marked in a strip along the top instead of at their (not comparable) stopping loss
    strip_y = ylim[1] - 0.006 * (ylim[1] - ylim[0]) / 0.1
    ax.scatter([t.number for t in pruned], [strip_y] * len(pruned), marker="x", s=40, clip_on=False,
               color=PRUNED_COLOR, lw=1.5, label=f"Pruned ({len(pruned)}; stopped early, drawn at top)")
    ax.scatter([t.number for t in complete], [t.value for t in complete], s=40,
               color=COMPLETE_COLOR, label=f"Completed ({len(complete)})", zorder=3)
    order = sorted(complete, key=lambda t: t.number)
    running = np.minimum.accumulate([t.value for t in order])
    ax.step([t.number for t in order], running, where="post", color=BEST_COLOR, lw=2, label="Best so far")
    for t, text, dy in [(default, "XGBoost defaults", 12), (seeded, "previous study's best", 12),
                        (best, f"best (trial {best.number})", -22)]:
        if t is None:
            continue
        ax.annotate(text, (t.number, t.value), xytext=(8, dy), textcoords="offset points", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8))
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Validation multiclass log loss")
    ax.set_ylim(*ylim)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, fontsize=10, handletextpad=0.3)
    save(fig, "hp_optimization_history")


def plot_learning_curves(complete, pruned, best, default, ylim):
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in pruned:
        steps = sorted(t.intermediate_values)
        ax.plot(steps, [t.intermediate_values[s] for s in steps], color=PRUNED_COLOR, lw=0.8, alpha=0.6)
    for t in complete:
        if t in (best, default):
            continue
        steps = sorted(t.intermediate_values)
        ax.plot(steps, [t.intermediate_values[s] for s in steps], color=COMPLETE_COLOR, lw=0.8, alpha=0.5)
    for t, color, label in [(default, DEFAULT_COLOR, "XGBoost defaults"), (best, BEST_COLOR, f"Best (trial {best.number})")]:
        if t is None:
            continue
        steps = sorted(t.intermediate_values)
        ax.plot(steps, [t.intermediate_values[s] for s in steps], color=color, lw=2, label=label)
    ax.plot([], [], color=COMPLETE_COLOR, lw=1, label="Other completed trials")
    ax.plot([], [], color=PRUNED_COLOR, lw=1, label="Pruned trials")
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Validation multiclass log loss")
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right")
    save(fig, "hp_learning_curves")


def plot_scans(complete, best, default, ylim):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, (name, (lo, hi, log, label)) in zip(axes.flat, SEARCH_SPACE.items()):
        x = [t.params[name] for t in complete]
        y = [t.value for t in complete]
        ax.scatter(x, y, s=30, color=COMPLETE_COLOR, label="Completed trials")
        if default is not None:
            ax.scatter([default.params[name]], [default.value], s=90, marker="s", facecolor="none",
                       edgecolor=DEFAULT_COLOR, lw=1.5, label="XGBoost defaults", zorder=4)
        ax.scatter([best.params[name]], [best.value], s=160, marker="*", color=BEST_COLOR,
                   edgecolor="white", lw=0.8, label="Best", zorder=5)
        if log:
            ax.set_xscale("log")
        pad = (np.log10(hi) - np.log10(lo)) * 0.03 if log else (hi - lo) * 0.03
        ax.set_xlim((lo / 10**pad, hi * 10**pad) if log else (lo - pad, hi + pad))
        ax.set_xlabel(f"{label}\n(search range {lo:g} to {hi:g})")
        ax.set_ylim(*ylim)
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation multiclass log loss")
    axes.flat[0].legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    save(fig, "hp_parameter_scans")


def plot_importances(study):
    importances = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    names = list(importances)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([SEARCH_SPACE[n][3] for n in names], [importances[n] for n in names], color=COMPLETE_COLOR, height=0.6)
    for i, n in enumerate(names):
        ax.text(importances[n] + 0.005, i, f"{importances[n]:.2f}", va="center", fontsize=10)
    ax.set_xlabel("fANOVA importance (fraction of the log-loss variance over completed trials)")
    ax.grid(axis="y", visible=False)
    save(fig, "hp_param_importances")
    return importances


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(v)
    if v == 0:
        return "0"
    if abs(v) >= 1000 or abs(v) < 0.01:
        m, e = f"{v:.2e}".split("e")
        return rf"${m} \times 10^{{{int(e)}}}$"
    return f"{v:.3g}"


def print_table(best_params_json, default, best, n_complete, n_pruned):
    with open(best_params_json) as f:
        final = json.load(f)
    p = final["xgb_params"]
    fixed_rows = [
        (r"Booster / tree method", r"\texttt{gbtree} / \texttt{hist}", r"\texttt{gbtree} / \texttt{hist}"),
        (r"Learning rate ($\eta$)", "0.3", f"{p['learning_rate']:g}"),
        ("Tree growth policy", "depthwise", "depthwise"),
        (r"Minimum split loss ($\gamma$)", "0", "0"),
        ("Column subsampling (per level / node)", "1.0 / 1.0", "1.0 / 1.0"),
        ("Maximum histogram bins", "256", "256"),
        ("Maximum boosting rounds", "5000", "5000"),
        ("Early stopping (rounds without improvement)", "50", "50"),
    ]
    tuned_rows = [
        ("Maximum tree depth", "6", str(p["max_depth"])),
        ("Minimum child weight", "1", fmt(p["min_child_weight"])),
        (r"L2 regularization ($\lambda$)", "1", fmt(p["reg_lambda"])),
        (r"L1 regularization ($\alpha$)", "0", fmt(p["reg_alpha"])),
        ("Row subsampling", "1.0", fmt(p["subsample"])),
        ("Column subsampling (per tree)", "1.0", fmt(p["colsample_bytree"])),
    ]
    result_rows = [
        ("Boosting rounds used (best iteration)", str(default.user_attrs["best_iteration"] + 1) if default else "--",
         str(final["best_iteration"] + 1)),
        ("Validation multiclass log loss", f"{default.value:.4f}" if default else "--", f"{final['val_logloss']:.4f}"),
    ]
    print(r"""\begin{table}[H]
\centering
\caption{XGBoost (v""" + __import__("xgboost").__version__ + r""") hyperparameters for the 20-class BDT: the XGBoost defaults and the
values chosen by the hyperparameter tuning (study \texttt{""" + final["study_name"].replace("_", r"\_") + r"""}, """
          + f"{n_complete} completed and {n_pruned} pruned trials" + r"""). Only the six tuned parameters differ;
the learning rate was fixed at 0.3 during tuning and training. The default-parameter rounds and log loss are from the
tuning trial with the default values (at most 1500 rounds); the log loss is the unweighted multiclass log loss on the
validation sample. Top: fixed settings; middle: tuned parameters; bottom: training results.}
\label{tab:bdt_hyperparameters}
\begin{tabular}{lll}
\toprule
Hyperparameter & Default & Tuned \\
\midrule""")
    for i, group in enumerate([fixed_rows, tuned_rows, result_rows]):
        if i > 0:
            print(r"\midrule")
        for r in group:
            print(f"{r[0]} & {r[1]} & {r[2]} \\\\")
    print(r"""\bottomrule
\end{tabular}
\end{table}""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study_name", default="hp_2026_11_29")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=args.study_name,
                              storage=f"sqlite:///{HP_DIR}/{args.study_name}.db")
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    best = study.best_trial
    # trial 0 is the enqueued XGBoost defaults, trial 1 the previous study's best (see hyperparameter_tuning.py)
    default = study.trials[0] if study.trials[0].params.get("max_depth") == 6 and study.trials[0].params.get("reg_lambda") == 1.0 else None
    seeded = study.trials[1] if len(study.trials) > 1 and study.trials[1].state == optuna.trial.TrialState.COMPLETE else None
    print(f"{len(complete)} completed, {len(pruned)} pruned; best trial {best.number}: {best.value:.5f}")

    values = [t.value for t in complete]
    ylim = (min(values) - 0.01, (default.value if default else max(values)) + 0.04)

    plot_history(complete, pruned, best, default, seeded, ylim)
    plot_learning_curves(complete, pruned, best, default, (ylim[0], ylim[1] + 0.15))
    plot_scans(complete, best, default, ylim)
    importances = plot_importances(study)
    print("fANOVA importances:", {k: round(v, 3) for k, v in importances.items()})
    print_table(f"{HP_DIR}/{args.study_name}_best_params.json", default, best, len(complete), len(pruned))
