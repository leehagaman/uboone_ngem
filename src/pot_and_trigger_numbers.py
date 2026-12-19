"""Per-run-period POT and trigger reference numbers.

These are the "POT/triggers of this file" numbers (getDataInfo.py -v3 over each
file's SubRun list) listed for our exact files on
https://cdcvs.fnal.gov/redmine/projects/uboone-physics-analysis/wiki/MCC910_Samples
    beam-on data POT          = tor860_wcut
    beam-on data num triggers = E1DCNT_wcut
    EXT num triggers          = EXT

create_df.py imports these dicts to assign each file's POT in _get_file_metadata
and to build the weighting configs in get_weight_configs.
"""

# beam-on (open data) POT and trigger counts, by detailed_run_period, for the
# trim_checkout_*_v2.root open data files (runs 4a/4b: the retuple versions)
open_data_POT = {
    "1":  2.780e19,
    "3":  9.377e18,
    "4a": 1.836e19,
    "4b": 3.731e19,
}
open_data_num_triggers = {
    "1":  6179866,
    "3":  2283661,
    "4a": 4281435,
    "4b": 8523063,
}

# beam-off (EXT) trigger counts, by detailed_run_period, for the "wc processed"
# checkout_*.root EXT files (runs 4a-5: the retuple versions)
ext_num_triggers = {
    "1":  49551151,
    "2":  152116269,
    "3":  143426455,
    "4a": 25415200,
    "4b": 84966908,
    "4c": 52102363,
    "4d": 73918592,
    "5":  105586073,
}

# Full beam-on data POT and trigger counts, by detailed_run_period, for
# "retuple, wc processed" / "wc processed" trim_checkout_*_v2.root full data files
full_data_POT = {
    "1":  1.414e20 + 1.176e20,  # regular + open trigger
    "2":  2.571e20,
    "3":  2.522e20,
    "4a": 4.260e19,
    "4b": 1.311e20,
    "4c": 8.898e19,
    "4d": 4.874e19,
    "5":  1.411e20,
}
full_data_num_triggers = {
    "1":  31463613 + 27689199,  # regular + open trigger
    "2":  60859702,
    "3":  60580567,
    "4a": 9379988,
    "4b": 31123617,
    "4c": 20172488,
    "4d": 11077476,
    "5":  33739188,
}

# Which beam-on data period's POT/trigger ratio to use to convert each EXT
# period's trigger count into a POT-equivalent.  Run 2 has no open data (its EXT
# is paired with run 3 open data); runs 4c/4d/5 are paired with run 4b open data.
# will change when we have full data files
ext_pot_normalizing_period = {
    "1": "1", 
    "2": "3",
    "3": "3", 
    "4a": "4a",
    "4b": "4b", 
    "4c": "4b", 
    "4d": "4b", 
    "5": "4b",
}

# With full data, every EXT period is normalized by its own beam-on POT/trigger ratio.
ext_pot_normalizing_period_full_data = {k: k for k in ext_num_triggers}

# Full runs 1-5 dataset POT per run period, used for the "full prediction"
# weighting config (overlays normalized to the full data POT in each period rather
# than to the small open-data subset).
# Keys of expected_full_dataset_data_POT are the normalizing_run_periods of the full_pred
# config: "1", "2", "3", "4a", "4nota" (runs 4b/4c/4d/4bcd combined), "5".
# These are now the actual full-data POTs above (they used to be the DocDB 41725
# projections).  Run 1 includes the open trigger stream.
# The name is kept because other modules import it.
expected_full_dataset_data_POT_by_detailed_period = full_data_POT
_full = expected_full_dataset_data_POT_by_detailed_period
expected_full_dataset_data_POT = {
    "1": _full["1"], "2": _full["2"], "3": _full["3"], "4a": _full["4a"],
    "4nota": _full["4b"] + _full["4c"] + _full["4d"],
    "5": _full["5"],
}
del _full

# Fullosc (numu->nue full-oscillation) sample POT, by detailed_run_period.  This
# sample was created by matching numu and nue events from different files, so its
# T_pot tree does not reflect the effective POT and cannot be used; the number
# below is provided externally with the sample.
fullosc_sample_POT = {
    "4c": 7.6704e20,
}
