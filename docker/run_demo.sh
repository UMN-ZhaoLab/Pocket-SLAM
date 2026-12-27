#!/usr/bin/env bash
# Baseline and Pocket-SLAM on one EuRoC sequence, inside the container. Safe to run again: every
# finished part is kept. Settings (environment):
#   SCENE        sequence (default V2_01_easy; the others need <data>/euroc/<SCENE> in ASL format,
#                see bag_to_asl.py)
#   METHODS      default "baseline pocket"
#   TAG          suffix of the work folder, for a second run with other settings
#   PIPELINE     more options of run_pipeline.py, e.g. "--n-tar-ratio 0.4" (value of the paper)
#   CAM1_D4      other 4th distortion coefficient of camera 1, see prepare_euroc.py
#   STEPS        default "fetch cpu gpu slam check"
#   MINUTES      start no new part after this time (exit status 75: run again to continue)
set -euo pipefail
SCENE=${SCENE:-V2_01_easy}
METHODS=${METHODS:-baseline pocket}
STEPS=${STEPS:-fetch cpu gpu slam check}
DATA=${DATA:-/data}
WORK=${WORK:-/work}/$SCENE${TAG:+-$TAG}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MINUTES=${MINUTES:-100000}

# The authors' scripts write into the code folder, so each run gets its own copy.
mkdir -p "$DATA/euroc" "$WORK"
tar -C "$CODE" --exclude=./diff-gaussian-rasterization-w-depth.git --exclude=./euroc \
    --exclude=./docker/__pycache__ -cf - . | tar -C "$WORK" --no-overwrite-dir -xf -
cd "$WORK"
ln -sfn "$DATA/euroc" euroc

for step in $STEPS; do
    case $step in
        fetch) [ "$SCENE" != V2_01_easy ] || python docker/fetch_euroc.py euroc ;;
        cpu|gpu) python docker/prepare_euroc.py "$SCENE" "$step" ;;
        slam)
            for method in $METHODS; do
                # shellcheck disable=SC2086  # PIPELINE holds several words
                python docker/run_pipeline.py --scene "$SCENE" --method "$method" \
                    --minutes "$MINUTES" ${PIPELINE:-}
            done ;;
        check) python docker/check_result.py "$WORK" "$SCENE" ;;
        *) echo "unknown step $step"; exit 2 ;;
    esac
done
