#!/bin/bash
# All PROfit studies in one go: open data, runs 1-5 full-prediction Asimov, NuWro and GiBUU fake data, each
# with its flat-prior Delta-chi2 tests and the NC Delta radiative 0p vs Np 2D scan.
#
#   1. PROfit input ROOT files (src/save_PROfit_rootfiles.py), one study after the other (waits while another
#      save_PROfit_rootfiles.py runs). Only the nominal minimal_withspline_*_df.root files by default: the DetVar
#      files do not carry the spline knobs and are reused (--with_detvar rewrites them too, hours per study).
#        open_data -> minimal_withspline_df.root               (+ minimal_detvar_*)
#        asimov    -> minimal_withspline_full_pred_df.root     (reuses the open-data DetVar files)
#        nuwro     -> minimal_withspline_nuwro_df.root         (+ minimal_detvar_nuwro_*)
#        gibuu     -> minimal_withspline_gibuu_df.root         (+ minimal_detvar_gibuu_*)
#   2. regenerates the derived XMLs from profit_xmls/bagels_full_open_data.xml (profit_xmls/make_derived_xmls.py),
#      checks every ROOT file the XMLs read exists, and that the nominal files carry the NC Delta 0p/Np knobs
#   3. PROfit on each XML (in <run dir>/<xml name>/, PROfit tag = xml name), one after the other:
#        baseline XML           process, plot, profile, profile --legacy-postfit-error
#        *_flat_ncdelta / _flat_nccoh1g (RDecBR1gamma / NormNCCoh1g with a flat prior)
#                               process, profile
#        *_ncdelta_0pNp (RDecBR1gamma replaced by true-0p / true-Np NC Delta radiative scalings with flat
#                        priors and a 50% Gaussian CC Delta radiative scaling)
#                               process, profile, surface (2D scan of the 0p and Np scalings)
#      XMLs per study: open_data and asimov: baseline, flat_ncdelta, flat_nccoh1g, ncdelta_0pNp;
#      nuwro and gibuu: baseline, flat_ncdelta, ncdelta_0pNp (no NC coherent 1g prediction).
#      A failed XML is reported and the next one runs. A finished XML leaves a .done file in its directory and is
#      skipped when the same run tag is rerun (to resume after a failure); --force reruns everything.
#   4. final plots (src/plot_profit_results.py) in the repo's plots/profit/<run tag>/: per study and parameter one Delta-chi2 plot
#      with the Gaussian prior alone, the flat-prior posterior and the Gaussian-prior posterior; the 0p vs Np
#      contours per study and overlaid; summary.txt with every interval
#
# Everything goes to <profit_output_location>/<run tag>/ (profit_output_location from src/file_locations.py):
#   <xml name>/                        the XML copy, PROfit binary caches, root/text outputs, PROfit's PDFs
#                                      (+ merged-grid JPEGs), and per step <step>.log (PROfit --log) and <step>.out
#   (the final plots of step 4 go to the repo's plots/profit/<run tag>/ instead)
#   run_profit.log                     a copy of this script's output
#   save_PROfit_rootfiles_<study>.log  step 1 logs
#
# Usage (from anywhere; takes a few hours):
#   nohup bash run_profit.sh [options] [run_tag] > run_profit_nohup.out 2>&1 &
# run_tag defaults to profit_<YYYY_MM_DD>. Options:
#   --studies a,b,...   subset of open_data,asimov,nuwro,gibuu (default: all four)
#   --no_rootfiles      keep the existing PROfit input ROOT files (skip step 1)
#   --with_detvar       also rewrite the DetVar ROOT files in step 1
#   --force             rerun XMLs that already finished under this run tag
#   --plots_only        only step 4, on an existing run tag
#   --only a,b,...      only run the XMLs whose name contains one of these strings (e.g. --only ncdelta_0pNp);
#                       the final plots still use every finished XML of the run tag
# Environment: NTHREAD (default 40). Uses the compiled <profit_location>/build/bin/PROfit (recompile it yourself
# after updating PROfit).

NTHREAD="${NTHREAD:-40}"
SEED=404
ALL_STUDIES="open_data,asimov,nuwro,gibuu"

STUDIES="$ALL_STUDIES"
DO_ROOTFILES=1
WITH_DETVAR=0
FORCE=0
PLOTS_ONLY=0
ONLY=""
RUN_TAG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --studies) STUDIES="$2"; shift ;;
        --studies=*) STUDIES="${1#*=}" ;;
        --no_rootfiles) DO_ROOTFILES=0 ;;
        --with_detvar) WITH_DETVAR=1 ;;
        --force) FORCE=1 ;;
        --plots_only) PLOTS_ONLY=1 ;;
        --only) ONLY="$2"; shift ;;
        --only=*) ONLY="${1#*=}" ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: $1"; exit 1 ;;
        *) [ -z "$RUN_TAG" ] || { echo "more than one run tag given: $RUN_TAG, $1"; exit 1; }; RUN_TAG="$1" ;;
    esac
    shift
done
RUN_TAG="${RUN_TAG:-profit_$(date +%Y_%m_%d)}"
for s in ${STUDIES//,/ }; do
    case ",$ALL_STUDIES," in *",$s,"*) ;; *) echo "unknown study: $s (choose from $ALL_STUDIES)"; exit 1 ;; esac
done

cd "$(dirname "$0")" || exit 1
REPO_DIR="$PWD"
source ../uv_base/bin/activate || exit 1
loc() { (cd "$REPO_DIR/src" && python -c "import file_locations as f; print(f.$1)"); }
PROFIT_DIR=$(loc profit_location) || exit 1
PROFIT_OUTPUT_DIR=$(loc profit_output_location) || exit 1
PROFIT="$PROFIT_DIR/build/bin/PROfit"
RUN_DIR="$PROFIT_OUTPUT_DIR/$RUN_TAG"
mkdir -p "$RUN_DIR" || exit 1
exec > >(tee -a "$RUN_DIR/run_profit.log") 2>&1

stamp() { date '+%F %T'; }
die() { echo "[$(stamp)] FAILED: $*"; exit 1; }
FAILED=()

echo "[$(stamp)] run tag $RUN_TAG, studies $STUDIES, output $RUN_DIR"
echo "PROfit: $PROFIT ($(git -C "$PROFIT_DIR" branch --show-current) @ $(git -C "$PROFIT_DIR" rev-parse --short HEAD))"
echo "repo: $(git -C "$REPO_DIR" rev-parse --short HEAD)$(git -C "$REPO_DIR" diff --quiet HEAD -- src profit_xmls run_profit.sh || echo ' + uncommitted changes')"
[ -x "$PROFIT" ] || die "no PROfit binary at $PROFIT (compile PROfit first)"

# study -> save_PROfit_rootfiles.py flag, baseline XML, test variants
rootfile_flag() { case "$1" in open_data) echo "" ;; asimov) echo "--full-pred-asimov" ;; *) echo "--$1" ;; esac; }
base_xml() { case "$1" in open_data) echo bagels_full_open_data ;; asimov) echo bagels_full_pred_asimov ;; *) echo "bagels_$1_fake_data" ;; esac; }
variants() { case "$1" in open_data|asimov) echo "flat_ncdelta flat_nccoh1g ncdelta_0pNp" ;; *) echo "flat_ncdelta ncdelta_0pNp" ;; esac; }

# merge the per-channel pages of PROfit's error-band / profile PDFs into single-page grids (+ jpgs)
merge_grids() {  # <xml output dir>
    (cd "$1" && for p in "*_v1_PROplot_Variable_0_ErrorBand.pdf:merged_plots" \
                         "*_v1_PROfile_hists.pdf:merged_hist_plots" \
                         "*_legacypostfiterror_PROfile_hists.pdf:merged_hist_plots_legacypostfiterror"; do
        for src in ${p%%:*}; do
            [ -f "$src" ] && [ ! -f "${p##*:}.jpg" ] && \
                python "$REPO_DIR/src/pdf_grid.py" "$src" "${p##*:}.jpg" --jpeg-only --trim 20,0,20,0 > /dev/null 2>&1
        done
    done)
}

# ---------------------------------------------------------------------------------------------------------
# PROfit chain for one XML: run_xml <xml name> <mode: base|flat|2d>; returns non-zero (and records it in
# FAILED) at the first failed step
# ---------------------------------------------------------------------------------------------------------
run_xml() {
    local name="$1" mode="$2"
    local xml="$REPO_DIR/profit_xmls/$name.xml" out="$RUN_DIR/$name"
    if [ -f "$out/.done" ] && [ "$FORCE" != 1 ]; then
        echo "[$(stamp)] $name: already done, skipping (--force to rerun)"
        return 0
    fi
    rm -rf "$out"
    mkdir -p "$out" && cp "$xml" "$out/" || { FAILED+=("$name (setup)"); return 1; }
    local t_all=$SECONDS
    local common=(-x "$xml" -t "$name" -n"$NTHREAD" --seed $SEED)
    local fit=(-v2 -p grad-deep --progress)
    local prof=(--syst-only --plot-bounds ratmin 0 ratmax 2 --scale-by-width)

    step() {  # step <label> <log stem> <PROfit args...>
        local label="$1" log="$2" t0=$SECONDS rc
        shift 2
        echo "[$(stamp)] $name: $label"
        (cd "$out" && "$PROFIT" --log "$log.log" "$@" > "$log.out" 2>&1)
        rc=$?
        merge_grids "$out"
        if [ $rc -ne 0 ]; then
            echo "[$(stamp)] $name: FAILED in $label (see $out/$log.log and $log.out)"
            FAILED+=("$name ($label)")
            return 1
        fi
        echo "[$(stamp)] $name: $label done ($(( (SECONDS - t0) / 60 )) min)"
    }

    step process process "${common[@]}" -v3 process || return 1
    if [ "$mode" = base ]; then
        step plot plot "${common[@]}" -v3 --plot-bounds ratmin 0 ratmax 2 --scale-by-width plot || return 1
    fi
    step profile profile "${common[@]}" "${fit[@]}" "${prof[@]}" profile || return 1
    if [ "$mode" = base ]; then
        step "profile (legacy post-fit error)" profile_legacypostfiterror "${common[@]}" -o legacypostfiterror \
            "${fit[@]}" "${prof[@]}" profile --legacy-postfit-error || return 1
    fi
    if [ "$mode" = 2d ]; then
        # grid points sit at the lower bin edges: 61 x 61 points at theta = -1.0, -0.75, ..., 14.0 (scale 0x to 15x)
        step surface surface "${common[@]}" "${fit[@]}" surface --xvar NormNCDeltaRad0p --yvar NormNCDeltaRadNp \
            --linx --liny --xlo -1 --xhi 14.25 --ylo -1 --yhi 14.25 -g 61 || return 1
    fi
    touch "$out/.done"
    echo "[$(stamp)] $name: all done ($(( (SECONDS - t_all) / 60 )) min)"
}

if [ "$PLOTS_ONLY" != 1 ]; then
    # -----------------------------------------------------------------------------------------------------
    # 1. PROfit input ROOT files
    # -----------------------------------------------------------------------------------------------------
    if [ "$DO_ROOTFILES" = 1 ]; then
        while pgrep -u "$(id -u)" -f save_PROfit_rootfiles > /dev/null; do
            echo "[$(stamp)] another save_PROfit_rootfiles.py is running; waiting"
            sleep 300
        done
        for s in ${STUDIES//,/ }; do
            args=($(rootfile_flag "$s"))
            [ "$WITH_DETVAR" = 1 ] || args+=(--no-detvar)
            log="$RUN_DIR/save_PROfit_rootfiles_$s.log"
            echo "[$(stamp)] save_PROfit_rootfiles.py ${args[*]} (log: $log)"
            python src/save_PROfit_rootfiles.py "${args[@]}" > "$log" 2>&1 || die "save_PROfit_rootfiles.py ${args[*]}, see $log"
            echo "[$(stamp)] save_PROfit_rootfiles.py ${args[*]} done"
        done
    fi

    # -----------------------------------------------------------------------------------------------------
    # 2. derived XMLs and input checks
    # -----------------------------------------------------------------------------------------------------
    python profit_xmls/make_derived_xmls.py || die "make_derived_xmls.py"
    XML_JOBS=()
    for s in ${STUDIES//,/ }; do
        b=$(base_xml "$s")
        XML_JOBS+=("$b:base")
        for v in $(variants "$s"); do
            case "$v" in ncdelta_0pNp) XML_JOBS+=("${b}_$v:2d") ;; *) XML_JOBS+=("${b}_$v:flat") ;; esac
        done
    done
    if [ -n "$ONLY" ]; then
        kept=()
        for job in "${XML_JOBS[@]}"; do
            for pat in ${ONLY//,/ }; do
                case "${job%%:*}" in *"$pat"*) kept+=("$job"); break ;; esac
            done
        done
        [ ${#kept[@]} -gt 0 ] || die "--only $ONLY matches none of: ${XML_JOBS[*]}"
        XML_JOBS=("${kept[@]}")
    fi
    missing=""
    for job in "${XML_JOBS[@]}"; do
        for f in $(grep -o 'filename="[^"]*\.root"' "profit_xmls/${job%%:*}.xml" | sed 's/filename="//; s/"$//' | sort -u); do
            [ -f "$f" ] || missing+="  $f (${job%%:*})"$'\n'
        done
    done
    [ -z "$missing" ] || die "missing PROfit input files (run without --no_rootfiles, or with --with_detvar):
$missing"
    for s in ${STUDIES//,/ }; do
        nominal=$(grep -o 'filename="[^"]*minimal_withspline[^"]*"' "profit_xmls/$(base_xml "$s").xml" | head -1 | sed 's/filename="//; s/"$//')
        nknob=$(grep -o 'plotname="NormNCDeltaRad0p" knobvals="[^"]*"' "profit_xmls/$(base_xml "$s")_ncdelta_0pNp.xml" | sed 's/.*knobvals="//; s/"$//' | tr ',' '\n' | wc -l)
        python - "$nominal" "$nknob" <<'EOF' || die "$nominal has no NormNCDeltaRad0p branch with $nknob knob values (written by an older save_PROfit_rootfiles.py): rerun without --no_rootfiles"
import sys
import ROOT
f = ROOT.TFile.Open(sys.argv[1])
t = f.Get("tree") if f else None
ok = bool(t and t.GetBranch("NormNCDeltaRad0p")) and t.GetEntry(0) > 0 and len(t.NormNCDeltaRad0p) == int(sys.argv[2])
sys.exit(0 if ok else 1)
EOF
    done

    # -----------------------------------------------------------------------------------------------------
    # 3. PROfit
    # -----------------------------------------------------------------------------------------------------
    echo "[$(stamp)] ${#XML_JOBS[@]} XMLs: ${XML_JOBS[*]}"
    for job in "${XML_JOBS[@]}"; do
        run_xml "${job%%:*}" "${job##*:}"
    done
fi

# ---------------------------------------------------------------------------------------------------------
# 4. final plots
# ---------------------------------------------------------------------------------------------------------
echo "[$(stamp)] final plots"
python src/plot_profit_results.py "$RUN_DIR" || FAILED+=("plot_profit_results.py")

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "[$(stamp)] finished with ${#FAILED[@]} failure(s):"
    printf '  %s\n' "${FAILED[@]}"
    exit 1
fi
echo "[$(stamp)] all done: outputs in $RUN_DIR, final plots in plots/profit/$RUN_TAG"
