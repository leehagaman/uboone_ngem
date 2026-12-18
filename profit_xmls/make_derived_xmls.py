#!/usr/bin/env python
"""Write every derived PROfit XML from bagels_full_open_data.xml, so none of them drifts from it.

Do not edit the generated files by hand: edit bagels_full_open_data.xml and rerun this script.
The run scripts rerun it every time.

Flat-prior Delta-chi2 test variants remove the Gaussian prior from one parameter, so its profile
scan shows the constraint from the data alone:
  *_flat_ncdelta.xml : RDecBR1gamma_UBGenie (Delta -> N gamma BR, scale = 1 + 0.5*theta, weights
                       clamped at 0 for theta <= -2), flat over BR scale 0x to 10x
  *_flat_nccoh1g.xml : NormNCCoh1g (scale = 1 + theta), flat over scale 0x to 25x (open data and
                       Asimov only: the NuWro / GiBUU XMLs have no NC coherent 1g prediction)

NC Delta radiative 0p / Np variants (*_ncdelta_0pNp.xml), for the 2D scan of the two NC scalings:
  RDecBR1gamma_UBGenie (NC and CC Delta -> N gamma together) is replaced by three truth-selected
  normalization knobs written by save_PROfit_rootfiles.py (TRUTH_NORM_KNOBS), weights 1 + sigma*theta:
    NormNCDeltaRad0p : true NC Delta radiative, no primary proton above 35 MeV KE; flat prior,
                       theta in [-1, 14] (scale 0x to 15x)
    NormNCDeltaRadNp : true NC Delta radiative, >= 1 such proton; flat prior, same range
    NormCCDeltaRad   : true CC Delta radiative; 50% Gaussian (the old knob's 1 sigma)
  RDecBR1gamma's small compensating weights on non-radiative Delta decays are dropped.

Full-prediction Asimov XML, from save_PROfit_rootfiles.py --full-pred-asimov. Same prediction and
systematics as the open-data XML, but:
  * no <data> section, so PROfit uses the CV prediction as (Asimov) fake data
  * minimal_withspline_full_pred_df.root (full_pred weighting); the open-data DetVar files are reused
    (their weights already target the expected full-dataset POT)
  * the runs 1-5 expected full-dataset data POT (pot_and_trigger_numbers.expected_full_dataset_data_POT)

Fake-data XMLs (NuWro, GiBUU), from save_PROfit_rootfiles.py --nuwro / --gibuu. They differ from the
open-data XML in:
  * no dirt or EXT subchannels or branches (the fake data has neither)
  * no NormNCCoh1g or NormNumuCCRadCorr systematics (no NC coherent 1g or numuCC rad-corr prediction)
  * the *_<study>_* input ROOT files
  * the fake-data POT, the sum over normalizing run periods of norm_goal_pot_<study> on the
    fake-data rows of all_df (as save_PROfit_rootfiles.py prints it)

Outputs (in this directory):
  bagels_full_open_data_flat_ncdelta.xml, bagels_full_open_data_flat_nccoh1g.xml,
  bagels_nuwro_fake_data.xml, bagels_nuwro_fake_data_flat_ncdelta.xml,
  bagels_gibuu_fake_data.xml, bagels_gibuu_fake_data_flat_ncdelta.xml,
  bagels_full_pred_asimov.xml, bagels_full_pred_asimov_flat_ncdelta.xml, bagels_full_pred_asimov_flat_nccoh1g.xml,
  and bagels_<full_open_data|full_pred_asimov|nuwro_fake_data|gibuu_fake_data>_ncdelta_0pNp.xml

Usage:
  python profit_xmls/make_derived_xmls.py
"""

import os
import re
import sys

import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from file_locations import intermediate_files_location  # noqa: E402
from pot_and_trigger_numbers import expected_full_dataset_data_POT  # noqa: E402

MAIN = "bagels_full_open_data.xml"
OPEN_DATA_POT = "9.2847e19"

NCDELTA_OLD = '<systematic type="spline" binning="var0" plotname="RDecBR1gamma" tag="RES"'
NCDELTA_NEW = '<systematic type="spline" binning="var0" plotname="RDecBR1gamma" prior_type="uniform" restrict="-2, 18" tag="RES"'
NCCOH_OLD = '<systematic type="spline" binning="var0" plotname="NormNCCoh1g" knobvals="-1, 0, 1, 2, 3" tag="COH"'
NCCOH_NEW = '<systematic type="spline" binning="var0" plotname="NormNCCoh1g" knobvals="-1, 0, 1, 2, 3" prior_type="uniform" restrict="-1, 24" tag="COH"'

RDECBR_LINE = re.compile(r'\t<systematic type="spline" binning="var0" plotname="RDecBR1gamma" [^\n]*'
                         r'>RDecBR1gamma_UBGenie</systematic>')
NCDELTA_0PNP_LINES = """\t<!-- NC Delta radiative split by true primary protons above 35 MeV KE, replacing RDecBR1gamma_UBGenie.
\t     Truth-selected normalizations from save_PROfit_rootfiles.py (TRUTH_NORM_KNOBS): weights 1 + knob on
\t     the selected events and 1 elsewhere, full weight like NormNCCoh1g. Flat priors over scale 0x to 15x. -->
\t<systematic type="spline" binning="var0" plotname="NormNCDeltaRad0p" knobvals="-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14" prior_type="uniform" restrict="-1, 14" tag="RES" force_0_cv="true">NormNCDeltaRad0p</systematic>
\t<systematic type="spline" binning="var0" plotname="NormNCDeltaRadNp" knobvals="-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14" prior_type="uniform" restrict="-1, 14" tag="RES" force_0_cv="true">NormNCDeltaRadNp</systematic>
\t<!-- CC Delta radiative: 50% Gaussian normalization (the RDecBR1gamma 1 sigma), weights 1 + 0.5 * knob -->
\t<systematic type="spline" binning="var0" plotname="NormCCDeltaRad" knobvals="-2, -1, 0, 1, 2" tag="RES" force_0_cv="true">NormCCDeltaRad</systematic>"""
NCDELTA_0PNP_DESC = ("RDecBR1gamma_UBGenie replaced by NormNCDeltaRad0p / NormNCDeltaRadNp (flat, scale 0x to 15x) "
                     "and NormCCDeltaRad (50% Gaussian)")

FAKE_DATA = {
    # study: (data filetype, output XML)
    "nuwro": ("nuwro_fake_data", "bagels_nuwro_fake_data.xml"),
    "gibuu": ("gibuu_fake_data", "bagels_gibuu_fake_data.xml"),
}


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise ValueError(f"{what}: expected exactly one occurrence, found {n}: {old[:100]}")
    return text.replace(old, new)


def with_header(text, desc):
    first, rest = text.split("\n", 1)
    if not first.startswith("<?xml"):
        raise ValueError(f"{MAIN} does not start with an <?xml ...?> declaration")
    return f"{first}\n<!-- GENERATED by make_derived_xmls.py from {MAIN}: {desc}. Do not edit by hand. -->\n{rest}"


def fake_data_pot(study, data_filetype):
    nrp, goal = f"normalizing_run_period_{study}", f"norm_goal_pot_{study}"
    table = (
        pl.scan_parquet(f"{intermediate_files_location}/all_df.parquet")
        .filter(pl.col("filetype") == data_filetype)
        .group_by(nrp)
        .agg(pl.col(goal).min().alias("mn"), pl.col(goal).max().alias("mx"))
        .collect(engine="streaming")
    )
    if table.height == 0 or (table["mn"] != table["mx"]).any() or table["mn"].is_null().any():
        raise ValueError(f"inconsistent {goal} on the {data_filetype} rows:\n{table}")
    pot = float(table["mn"].sum())
    print(f"{study}: POT {pot:.5e} from {table.height} normalizing run period(s)")
    return f"{pot:.5e}".replace("e+", "e")


def make_fake_data(main, study, pot):
    lines = main.split("\n")
    out = []
    skip_block = False
    n_sub = n_branch = 0
    for line in lines:
        # the NormNCCoh1g / NormNumuCCRadCorr block: comment + systematic, twice
        if "<!-- NC coherent single photon (NC_coherent_1g_reweighted" in line:
            skip_block = True
        if skip_block:
            if 'plotname="NormNumuCCRadCorr"' in line:
                skip_block = False
            continue
        if '<subchannel name="dirt"' in line:
            n_sub += 1
            continue
        if '<subchannel name="ext"' in line:
            n_sub += 1
            line = re.sub(r'<subchannel name="ext"[^>]*/>', "", line)
        if re.search(r'associated_subchannel = "nu_uBooNE_\w+_(dirt|ext)"', line):
            n_branch += 1
            continue
        out.append(line)
    text = "\n".join(out)

    if skip_block or "NormNCCoh1g" in text or "NormNumuCCRadCorr" in text:
        raise ValueError("did not cleanly remove the NormNCCoh1g / NormNumuCCRadCorr block")
    if n_sub != 40 or n_branch != 40:
        raise ValueError(f"expected to remove 40 dirt/ext subchannels and 40 branches, removed {n_sub} and {n_branch}")
    if re.search(r'subchannel name="(dirt|ext)"|_dirt"|_ext"', text):
        raise ValueError("dirt / ext references remain")

    n_pot = text.count(f'pot="{OPEN_DATA_POT}"')
    if n_pot != 3:
        raise ValueError(f'expected 3 pot="{OPEN_DATA_POT}" (detector, MC file, data file), found {n_pot}')
    text = text.replace(f'pot="{OPEN_DATA_POT}"', f'pot="{pot}"')

    n_spline = text.count("/minimal_withspline_df.root")
    n_detvar = text.count("/minimal_detvar_")
    if n_spline != 2 or n_detvar != 11:
        raise ValueError(f"expected 2 withspline and 11 detvar file references, found {n_spline} and {n_detvar}")
    text = text.replace("/minimal_withspline_df.root", f"/minimal_withspline_{study}_df.root")
    text = text.replace("/minimal_detvar_", f"/minimal_detvar_{study}_")
    return text


def make_asimov(main, pot):
    text, n_data = re.subn(r"\n<data>\n.*?\n</data>\n", "\n", main, flags=re.S)
    if n_data != 1 or "<data" in text or "isdata == 1" in text:
        raise ValueError("did not cleanly remove the <data> section")
    n_pot = text.count(f'pot="{OPEN_DATA_POT}"')
    if n_pot != 2:
        raise ValueError(f'expected 2 pot="{OPEN_DATA_POT}" (detector, MC file) after removing <data>, found {n_pot}')
    text = text.replace(f'pot="{OPEN_DATA_POT}"', f'pot="{pot}"')
    return replace_once(text, "/minimal_withspline_df.root", "/minimal_withspline_full_pred_df.root", "withspline file")


def ncdelta_0pNp(text):
    text, n = RDECBR_LINE.subn(NCDELTA_0PNP_LINES, text)
    if n != 1 or ">RDecBR1gamma_UBGenie<" in text:
        raise ValueError(f"expected to replace exactly one RDecBR1gamma_UBGenie systematic, replaced {n}")
    return text


def write(name, text):
    with open(os.path.join(HERE, name), "w") as f:
        f.write(text)
    print(f"wrote {name}")


def main():
    with open(os.path.join(HERE, MAIN)) as f:
        main_text = f.read()

    flat_ncdelta = lambda t: replace_once(t, NCDELTA_OLD, NCDELTA_NEW, "RDecBR1gamma")  # noqa: E731
    ncdelta_desc = "RDecBR1gamma_UBGenie with a flat prior on theta in [-2, 18] (BR scale 0x to 10x)"

    write("bagels_full_open_data_flat_ncdelta.xml", with_header(flat_ncdelta(main_text), ncdelta_desc))
    write("bagels_full_open_data_ncdelta_0pNp.xml", with_header(ncdelta_0pNp(main_text), NCDELTA_0PNP_DESC))
    write("bagels_full_open_data_flat_nccoh1g.xml", with_header(
        replace_once(main_text, NCCOH_OLD, NCCOH_NEW, "NormNCCoh1g"),
        "NormNCCoh1g with a flat prior on theta in [-1, 24] (scale 0x to 25x)"))

    asimov_pot = f"{sum(expected_full_dataset_data_POT.values()):.5e}".replace("e+", "e")
    print(f"full_pred_asimov: POT {asimov_pot}")
    asimov = make_asimov(main_text, asimov_pot)
    asimov_desc = ("runs 1-5 full-prediction Asimov fake data (save_PROfit_rootfiles.py --full-pred-asimov): "
                   "no <data> section, full_pred weighting, open-data DetVar files")
    write("bagels_full_pred_asimov.xml", with_header(asimov, asimov_desc))
    write("bagels_full_pred_asimov_flat_ncdelta.xml", with_header(flat_ncdelta(asimov), f"{asimov_desc}; {ncdelta_desc}"))
    write("bagels_full_pred_asimov_ncdelta_0pNp.xml", with_header(ncdelta_0pNp(asimov), f"{asimov_desc}; {NCDELTA_0PNP_DESC}"))
    write("bagels_full_pred_asimov_flat_nccoh1g.xml", with_header(
        replace_once(asimov, NCCOH_OLD, NCCOH_NEW, "NormNCCoh1g"),
        f"{asimov_desc}; NormNCCoh1g with a flat prior on theta in [-1, 24] (scale 0x to 25x)"))

    for study, (data_filetype, out_name) in FAKE_DATA.items():
        fd = make_fake_data(main_text, study, fake_data_pot(study, data_filetype))
        fd_desc = (f"{study} fake data (save_PROfit_rootfiles.py --{study}): no dirt / EXT, "
                   f"no NC coherent 1g or numuCC rad-corr prediction")
        write(out_name, with_header(fd, fd_desc))
        write(out_name.replace(".xml", "_flat_ncdelta.xml"), with_header(flat_ncdelta(fd), f"{fd_desc}; {ncdelta_desc}"))
        write(out_name.replace(".xml", "_ncdelta_0pNp.xml"), with_header(ncdelta_0pNp(fd), f"{fd_desc}; {NCDELTA_0PNP_DESC}"))


if __name__ == "__main__":
    main()
