#!/bin/bash

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 <username> [local_dest]"
    exit 1
fi


USERNAME="$1"

# Destination directory (optional positional arg, defaults to current directory)
if [ -n "$2" ]; then
    LOCAL_DEST="$2"
else
    LOCAL_DEST="."
fi

# Ensure destination directory exists
mkdir -p "$LOCAL_DEST"

REMOTE_HOST="uboonegpvm02.fnal.gov"

# From https://cdcvs.fnal.gov/redmine/projects/uboone-physics-analysis/wiki/MCC910_Samples
# Using BNB WC processed files with all trees
FILES_TO_COPY=(

    # nu overlay files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_nu_overlay_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_nu_overlay_surprise_reco2_hist_2_v3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_nu_overlay_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_nu_overlay_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4b_v10_04_07_20_BNB_nu_overlay_retuple_retuple_hist.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_nu_overlay_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_nu_overlay_retuple_retuple_hist_4d.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_nu_overlay_retuple_retuple_hist_5.root"

    # nue overlay files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_surprise_reco2_hist_2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_intrinsic_nue_overlay_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4b_v10_04_07_20_BNB_intrinsic_nue_overlay_retuple_retuple_hist.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_intrinsic_nue_overlay_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_intrinsic_nue_overlay_retuple_retuple_hist_4d.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_intrinsic_nue_overlay_retuple_retuple_hist_5.root"

    # NCpi0 overlay files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_NCpi0_overlay_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_NCpi0_overlay_surprise_reco2_hist_2_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_NCpi0_overlay_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_24_BNB_NCpi0_overlay_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4b_v10_04_07_24_BNB_NCpi0_overlay_retuple_retuple_hist.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_24_BNB_NCpi0_overlay_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_24_BNB_NCpi0_overlay_retuple_retuple_hist_4d.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_24_BNB_NCpi0_overlay_retuple_retuple_hist_5.root"

    # numuCCpi0 overlay files, runs 4-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4abcd5_v10_04_07_24_BNB_CCpi0_overlay_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4abcd5_v10_04_07_24_BNB_CCpi0_overlay_retuple_retuple_hist_4b.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4abcd5_v10_04_07_24_BNB_CCpi0_overlay_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4abcd5_v10_04_07_24_BNB_CCpi0_overlay_retuple_retuple_hist_5.root"

    # dirt overlay files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_dirt_overlay_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_dirt_overlay_surprise_reco2_hist_2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_dirt_overlay_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_dirt_overlay_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4b_v10_04_07_20_BNB_dirt_overlay_retuple_retuple_hist.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_dirt_overlay_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_dirt_overlay_retuple_retuple_hist_4d.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_20_BNB_dirt_overlay_retuple_retuple_hist_5.root"

    # Del1g overlay files, runs 1-5
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/1/checkout_delete_one_gamma_run123_reco2_prod_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/2/checkout_delete_one_gamma_run123_reco2_prod_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/3/checkout_delete_one_gamma_run123_reco2_prod_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/4a/checkout_MCC9.10_Run4abcd5_v10_04_07_26_del1g_retuple_retuple_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/4bcd/checkout_MCC9.10_Run4abcd5_v10_04_07_26_del1g_retuple_retuple_hist_4.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/delete_one_gamma/5/checkout_MCC9.10_Run4abcd5_v10_04_07_26_del1g_retuple_retuple_hist_5.root"

    # Iso1g overlay files, runs 1-5
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/1/checkout_isotropic_one_gamma_run123_reco2_prod_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/2/checkout_isotropic_one_gamma_run123_reco2_prod_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/3/checkout_isotropic_one_gamma_run123_reco2_prod_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/4a/checkout_MCC9.10_Run4abcd5_v10_04_07_26_iso1g_retuple_retuple_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/4bcd/checkout_MCC9.10_Run4abcd5_v10_04_07_26_iso1g_retuple_retuple_hist_4.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/isotropic_one_gamma/5/checkout_MCC9.10_Run4abcd5_v10_04_07_26_iso1g_retuple_retuple_hist_5.root"

    # NC Delta radiative overlay files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_4b.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_26_BNB_NCDelta_overlay_surprise_reco2_hist_4d.root"

    # numuCC rad. corr. overlay files, a portion of run 4
    "/exp/uboone/data/users/uboonepro/SURPRISE/checkout_numucc_radcorr_1g_v01_splines.root"

    # EXT files, runs 1-5
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_off_data_surprise_reco2_hist_1.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_off_data_surprise_reco2_hist_2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_off_data_surprise_reco2_hist_3.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_off_retuple_retuple_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/checkout_MCC9.10_Run4b_v10_04_07_20_BNB_beam_off_metapatch_retuple_retuple_hist.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_off_retuple_retuple_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_off_retuple_retuple_hist_4d.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_off_retuple_retuple_hist_5.root"

    # Data files (open data only for now!), runs 1-5 (no run 2)
    # (_v2 trimmed checkouts, which fix the POT/trigger counting of the original _v1 files)
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/trim_checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_on_data_surprise_reco2_hist_1_5e19opendata_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/trim_checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_on_data_surprise_reco2_hist_3_1e19opendata_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/trim_checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_on_retuple_retuple_hist_opendata_19550_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/trim_checkout_MCC9.10_Run4b_v10_04_07_20_BNB_beam_on_metapatch_retuple_retuple_hist_opendata_20700_v2.root"

    # Full data files, runs 1-5 (run 1 has two files: open trigger and regular)
    # (_v2 trimmed checkouts, as above)
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/trim_checkout_MCC9.10_Run1_OpenTrig_v10_04_07_26_BNB_beam_on_data_surprise_reco2_hist_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run1_full_samples/BNB/trim_checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_on_data_surprise_reco2_hist_1_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run2_full_samples/BNB/trim_checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_on_data_surprise_reco2_hist_2_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run3_full_samples/BNB/trim_checkout_MCC9.10_Run123_v10_04_07_20_BNB_beam_on_data_surprise_reco2_hist_3_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/trim_checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_on_retuple_retuple_hist_4a_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4b_full_samples/BNB/trim_checkout_MCC9.10_Run4b_v10_04_07_20_BNB_beam_on_metapatch_retuple_retuple_hist_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/trim_checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_on_retuple_retuple_hist_4c_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4d_full_samples/BNB/trim_checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_on_retuple_retuple_hist_4d_v2.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/trim_checkout_MCC9.10_Run4acd5_v10_04_07_23_BNB_beam_on_retuple_retuple_hist_5_v2.root"

    # NuWro fake data files, runs 1-5
    "/pnfs/uboone/persistent/users/uboonepro/surprise/run1_full_samples/wc_processed/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_1_filtered.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/run2_full_samples/wc_processed/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_2_filtered.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/run3_full_samples/wc_processed/BNB/checkout_MCC9.10_Run123_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_3_filtered.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4a_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_4a.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run4c_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_4c.root"
    "/exp/uboone/data/users/uboonepro/SURPRISE/run5_full_samples/BNB/checkout_MCC9.10_Run45_v10_04_07_23_BNB_nuwro_overlay_surprise_reco2_hist_5.root"

    # GiBUU fake data file, run 4c
    "/exp/uboone/data/users/bbogart/v08_00_00_98/checkout_extgen_gibuu_bnb_run4c_reco2_24000_final_redo.root"

    # DetVar files

    # nu_overlay DetVar, runs 1-5 (no run 2)
    # CV
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_cv_13a_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_cv_13a_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_cv_3b_1mil_surprise_reco2_hist.root" # used for all variations except SCE and Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_cv_3b_500k_surprise_reco2_hist.root" # used for SCE and Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_cv_surprise_reco2_hist_4d.root" # this one used to have a vertex_tree alignment issue
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_cv_surprise_reco2_hist_5.root"
    # LYA
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lya_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lya_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lya_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lya_surprise_reco2_hist_5.root"
    # LYD
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lyd_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lyd_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lyd_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lyd_surprise_reco2_hist_5.root"
    # LYR
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lyr_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_23_BNB_nu_overlay_lyr_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lyr_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_lyr_surprise_reco2_hist_5.root"
    # Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_recomb2_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_recomb2_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_recomb2_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_recomb2_surprise_reco2_hist_5.root"
    # SCE
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_sce_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_sce_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_sce_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_sce_surprise_reco2_hist_5.root"
    # WMX
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_nu_overlay_WMX_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_nu_overlay_WMX_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMX_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMX_surprise_reco2_hist_5.root"
    # WMYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_25_BNB_nu_overlay_WMYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_25_BNB_nu_overlay_WMYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMYZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMYZ_surprise_reco2_hist_5.root"
    # WMthetaXZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_nu_overlay_WMthetaXZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_nu_overlay_WMthetaXZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMthetaXZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMthetaXZ_surprise_reco2_hist_5.root"
    # WMthetaYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_WMthetaYZ_surprise_v10_04_07_25_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_24_BNB_nu_overlay_WMthetaYZ_surprise_v10_04_07_25_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMthetaYZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_19_BNB_nu_overlay_WMthetaYZ_surprise_reco2_hist_5.root"

    # nue_overlay DetVar, runs 1-5 (with some missing run 2 files)
    # CV
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_cv_13_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_cv_2_surprise_reco2_hist.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_cv_13_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_cv_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_cv_surprise_reco2_hist_5.root"
    # LYA
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lya_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lya_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lya_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lya_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lya_surprise_reco2_hist_5.root"
    # LYD
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyd_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyd_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyd_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lyd_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lyd_surprise_reco2_hist_5.root"
    # LYR
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyr_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyr_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_lyr_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lyr_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_lyr_surprise_reco2_hist_5.root"
    # Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_recomb2_surprise_reco2_hist_1.root"
        # No run 2, Geant4 stage output wasn't saved
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_recomb2_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_recomb2_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_recomb2_surprise_reco2_hist_5.root"
    # SCE
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_sce_surprise_reco2_hist_1.root"
        # No run 2, Geant4 stage output wasn't saved
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_sce_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_sce_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_sce_surprise_reco2_hist_5.root"
    # WMX
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMX_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMX_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMX_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMX_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMX_surprise_reco2_hist_5.root"
    # WMYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMYZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMYZ_surprise_reco2_hist_5.root"
    # WMthetaXZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaXZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaXZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaXZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMthetaXZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMthetaXZ_surprise_reco2_hist_5.root"
    # WMthetaYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run123_v10_04_07_26_BNB_intrinsic_nue_overlay_WMthetaYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMthetaYZ_surprise_redo_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_25_BNB_intrinsic_nue_overlay_WMthetaYZ_surprise_redo_reco2_hist_5.root"

    # nc_pi0_overlay DetVar, runs 1-5
    # CV
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_cv_surprise_reco2_hist_5.root"
    # LYA
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lya_surprise_reco2_hist_5.root"
    # LYD
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyd_surprise_reco2_hist_5.root"
    # LYR
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_lyr_surprise_reco2_hist_5.root"
    # Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_recomb2_surprise_reco2_hist_5.root"
    # SCE
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_sce_surprise_reco2_hist_5.root"
    # WMX
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMX_surprise_reco2_hist_5.root"
    # WMYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMYZ_surprise_reco2_hist_5.root"
    # WMthetaXZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaXZ_surprise_reco2_hist_5.root"
    # WMthetaYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4d/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_4d.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_NCpi0_overlay_WMthetaYZ_surprise_reco2_hist_5.root"

    # iso1g DetVar, runs 1-5 (no run 4d)
    # CV
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_cv_surprise_reco2_hist_5.root"
    # LYA
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lya_surprise_reco2_hist_5.root"
    # LYD
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyd_surprise_reco2_hist_5.root"
    # LYR
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_lyr_surprise_reco2_hist_5.root"
    # Recomb2
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_recomb2_surprise_reco2_hist_5.root"
    # SCE
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_sce_surprise_reco2_hist_5.root"
    # WMX
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMX_surprise_reco2_hist_5.root"
    # WMYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMYZ_surprise_reco2_hist_5.root"
    # WMthetaXZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaXZ_surprise_reco2_hist_5.root"
    # WMthetaYZ
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run1/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_1.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run2/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_2.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run3/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_3.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4a/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_4a.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4b/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_4b.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run4c/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_4c.root"
    "/pnfs/uboone/persistent/users/uboonepro/surprise/detvar/BNB/run5/checkout_DetVar_Run45_v10_04_07_26_BNB_isotropic_one_gamma_overlay_WMthetaYZ_surprise_reco2_hist_5.root"

)

for FILE in "${FILES_TO_COPY[@]}"; do
    DEST="$LOCAL_DEST/$(basename "$FILE")"
    if [ -f "$DEST" ]; then
        echo "Skipping $DEST (already exists)"
        continue
    fi
    echo "Downloading $FILE..."
    scp "${USERNAME}@${REMOTE_HOST}:${FILE}" "${LOCAL_DEST}/"

done

echo "All files downloaded"
