# MicroBooNE Next-Gen Electromagnetic Shower Search (NGEM)

Some overview slides are available on the MicroBooNE DocDB [here](https://microboone-docdb.fnal.gov/cgi-bin/sso/ShowDocument?docid=46041).


## Downloading Input Files
```
# kinit -f {YOUR_USERNAME}@FNAL.GOV

source download_input_files.sh {YOUR_USERNAME} {LOCATION_WHERE_YOU_WANT_DATA_FILES}
nohup bash download_input_files.sh lhagaman /nevis/riverside/data/leehagaman/ngem/data_files > download_nohup.out &
```


## Python environment
```
uv pip install ipykernel numpy pandas matplotlib uproot umap-learn tqdm xgboost nbconvert polars root
```

To avoid making ipynb plots visible on github:

```
git config --global filter.strip-notebook-output.clean 'jupyter nbconvert --ClearOutputPreprocessor.enabled=True --to=notebook --stdin --stdout --log-level=ERROR'
```

To set up your input and output paths, edit this file to point towards your own directories. If you're using Nevis servers, you can leave the read-only data_files_location as it is.
```
src/file_locations.py
```


## Full Re-processing
To run everything in one go (stops at the first failure in steps 1-4; each step logs to its usual
`*_nohup.out` file):
1. create_df
2. the rw and detvar systematics, in parallel
3. hyperparameter tuning: a new study `hp_<YYYY_MM_DD>` starting from the newest
   `hyperparameter_tuning_outputs/hp_*_best_params.json` (~1 day for 100 trials, `hp_nohup.out`)
4. BDT training with the tuned hyperparameters; then `most_recent_bdt_training_run` in
   `src/file_locations.py` (the training that notebooks and `save_PROfit_rootfiles.py` load by
   default) is set to the new training, and `visualize_multiclass_probs.ipynb` is run on it
5. clear the systematics cache, then the open data / NuWro / GiBUU distribution notebooks,
   `efficiencies.ipynb`, `plot_many_variables.py`, and the p-value summary notebook `plot_all_bdt_vars.ipynb`
   (a failure here is reported and the remaining steps still run)

```
nohup bash run_full_reprocessing.sh > reprocess_nohup.out 2>&1 &
```

The optional argument is the training name (default `all_vars_<YYYY_MM_DD>`). The script checks
at the start that the training name and the tuning study are new. Close the distribution notebooks
(and `visualize_multiclass_probs.ipynb`, `efficiencies.ipynb`) in Jupyter before it reaches them. Flags (they can be combined):
- `--no_create_df` / `--no_rw`: skip `create_df.py` / `create_rw_syst_df.py` and use their existing outputs
  (e.g. `--no_create_df --no_rw` restarts after a failed detvar step)
- `--no_detvar`: skip `create_detvar_df.py` (the existing detvar df is left untouched)
- `--no_hp`: skip the tuning; train with the newest existing `hp_*_best_params.json`
- `--no_train`: skip the tuning and the training (the notebooks/plots then use the existing training)
- `--no_plots`: skip step 5

```
nohup bash run_full_reprocessing.sh --no_detvar --no_hp all_vars_2026_11_04 > reprocess_nohup.out 2>&1 &
```

After it finishes, still to run by hand: the selection overlap plots (`selection_overlaps.ipynb`),
the blip plots (`deexcitation_blip_checks.ipynb`, `erin_blip_studies.ipynb`), and the PROfit
workflows (`run_profit.sh`).

```
find . -path ./.git -prune -o -type f \( -name "*.png" -o -name "*.pdf" \) -newermt "2026-12-01" -printf '%TY-%Tm-%Td %TH:%TM  %p\n' | sort
```


## Creating Dataframes
You can add --frac_events (-f) 0.01 to load only 1% of the events from each file, making this faster (and less RAM consuming) for small tests. You can also add --just_one_file to only process one file for small tests.

You can also add -m to add memory logging printouts, to check if you're running out of memory.

This takes a bit of time, might want to run it in the background with nohup or tmux.

```
python src/create_df.py -f 0.01 --create_file_dfs --merge_file_dfs

nohup python -u src/create_df.py -m --create_file_dfs --merge_file_dfs > create_file_dfs_nohup.out 2>&1 &
nohup python -u src/create_df.py -m --merge_file_dfs > merge_file_dfs_nohup.out 2>&1 &

```


## Creating Systematic Dataframes
Similar as above, but now we only load systematic files after WC generic neutrino preselection.

```
python src/create_rw_syst_df.py -f 0.01 --just_one_file
nohup python -u src/create_rw_syst_df.py -m > weights_nohup.out 2>&1 &

python src/create_detvar_df.py -f 0.01
nohup python -u src/create_detvar_df.py -m > detvar_nohup.out 2>&1 &
```

`create_rw_syst_df.py` also writes `spline_weights_df.parquet` (the per-knob spline
weights), read in the same pass from each overlay file's `spline_weights` tree -- this
replaces the old standalone `create_splines_df.py`.


## Training Multi-Class BDT

```
nohup python -u src/train.py --name all_vars_2026_11_04 > train_nohup.out 2>&1 &

# hyperparameter tuning at a fixed learning rate (outputs in hyperparameter_tuning_outputs/; analyze a study with
# ipynb_notebooks/hyperparameter_tuning_analysis.ipynb). A new study first tries the XGBoost defaults, then the
# best hyperparameters of the studies given with --start_from.

nohup python -u src/hyperparameter_tuning.py --study_name hp_2026_11_23 --start_from hyperparameter_tuning_outputs/hp_2026_10_25_best_params.json --nthread 64 --learning_rate 0.3 --max_boost_rounds 1500 --n_trials 100 > hp_nohup.out 2>&1 &

# learning rate scan with the tuned hyperparameters (it prints the src/compare_bdt_trainings.py command to compare them)
nohup bash run_learning_rate_scan.sh hyperparameter_tuning_outputs/hp_2026_10_26_best_params.json > lr_scan_nohup.out 2>&1 &

# train with the tuned hyperparameters (unit event weights by default; add --weighted for the physics
# weights, with hyperparameters tuned with --weighted); --learning_rate overrides the tuned one
nohup python -u src/train.py --name tuned_2026_10_25 --params_json hyperparameter_tuning_outputs/hp_2026_10_25_best_params.json > train_nohup.out 2>&1 &
```

Training uses the `train_test_score` split [0, 0.4) train | [0.4, 0.5) validation (early stopping and
tuning) | [0.5, 1) test. Events never trained on (data, NuWro fake data, fullosc, the rad. corr. sim,
and true NC/numuCC Delta radiative events) are `not_trained`. This `bdt_role` is decided only in
`add_bdt_role_columns` (`src/bdt_training_setup.py`) and written to `predictions.parquet` together with
`bdt_prediction_weight_factor` (0 for train/validation, 2 for test, 1 for not_trained); predictions that
use BDT scores just apply it with `df_helpers.select_bdt_test_events`.
To compare weight modes, use the physics-weighted log loss: `val_physics_weighted_logloss_raw` / `val_physics_weighted_logloss`
(after moving the class priors to the physics priors) of each study's best trial, and for trainings
`physics_weighted_loss_curves.png/.csv` and `physics_weighted_logloss_at_best_iteration` in `training_config.json`.

## Creating PROfit root file
```
python src/save_PROfit_rootfiles.py            # runs 1-5 open data: minimal_withspline_df.root + minimal_detvar_<vartype>_df.root
python src/save_PROfit_rootfiles.py --nuwro    # NuWro fake-data study: minimal_withspline_nuwro_df.root + minimal_detvar_nuwro_<vartype>_df.root
```

## Running PROfit
The PROfit XMLs live in `profit_xmls/` and read the root files above by absolute path (in
`intermediate_files_location`):

```
cd /nevis/manannan/share/leehagaman/PROfit/PROfit/build;
cmake ..;
make -j 30;
cd /nevis/manannan/share/leehagaman/PROfit/ngem/outputs;
```

`run_profit.sh` runs every study in one go (open data, runs 1-5 full-prediction Asimov, NuWro and
GiBUU fake data): it writes the nominal PROfit input files (`save_PROfit_rootfiles.py`), regenerates the
derived XMLs (`profit_xmls/make_derived_xmls.py`: flat-prior Delta-chi2 tests, NC Delta radiative 0p/Np
split, fake-data and Asimov variants), runs PROfit on each XML with the compiled binary in
`<profit_location>/build/bin` (`process`, then `plot` + `profile` + legacy-error `profile` for the
baselines, `profile` for the flat-prior tests, `profile` + 2D `surface` for the 0p/Np split), and makes
the final plots (`src/plot_profit_results.py`). All outputs go to `<profit_output_location>/<run tag>/`:
one directory per XML (binary caches, root/text outputs, PROfit PDFs, JPEG grids of the histograms from
`src/pdf_grid.py`, the XML used, per-step logs). The final Delta-chi2 and contour plots and `summary.txt` go to
`plots/profit/<run tag>/` in this repo, together with a copy (per XML) of the merged histogram arrays and the
pull-ordered vertical pull plots. See the header of `run_profit.sh` for the options (`--studies`, `--no_rootfiles`,
`--with_detvar`, `--force`, `--plots_only`, `--only <xml name substrings>`). It takes a few hours, so run it in the background:
```
nohup bash run_profit.sh profit_2026_12_17 > run_profit_nohup.out 2>&1 &
```
`NTHREAD` (default 40) can be set in the environment. `process` saves the processed inputs as `<tag>_*.bin` caches, which `plot` and
`profile` load (refusing them if the XML hash changed), so use a new tag for each new XML or set of
root files to keep older results.

The individual commands, e.g. for running with other options (`--shapeonly`,
`--use-fake-data --inject-systs MACCQE 3`, other `-p` presets, ...), from inside the output directory:
```
PROfit -x <repo>/profit_xmls/bagels_full_open_data.xml -t <tag> -v3 --log process.log process
PROfit -x <repo>/profit_xmls/bagels_full_open_data.xml -t <tag> -v3 --seed 404 --log plot.log \
    --plot-bounds ratmin 0 ratmax 2 --scale-by-width plot
PROfit -x <repo>/profit_xmls/bagels_full_open_data.xml -t <tag> -v2 -n40 --seed 404 -p grad-deep --log profile.log \
    --syst-only --plot-bounds ratmin 0 ratmax 2 --scale-by-width --progress profile
python <repo>/src/pdf_grid.py <tag>_v1_PROplot_Variable_0_ErrorBand.pdf merged_plots_<tag>.pdf --trim 20,0,20,0
python <repo>/src/pdf_grid.py <tag>_v1_PROfile_hists.pdf merged_hist_plots_<tag>.pdf --trim 20,0,20,0
```
`-p grad-deep` matters: the default preset gave very large post-fit errors. Add `-o <name>` to
write a second set of outputs under the same tag (e.g. a different `profile` option) without
re-running `process`.

## Creating Many Plots

```
python src/plot_many_variables.py --num_plots 3

nohup python -u src/plot_many_variables.py > many_plots_nohup.out 2>&1 &

nohup python -u src/plot_many_detvar_variables.py --clear-prev > many_detvar_plots_nohup.out 2>&1 &

# Sometimes polars causes segfaults? Can check using dmesg.
```

