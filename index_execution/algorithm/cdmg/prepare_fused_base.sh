#!/bin/bash
# Usage: prepare_fused_base.sh <config.yaml>  (env ANCHOR_K, default 15)

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <config.yaml>"
    exit 1
fi

config_file="$(realpath "$1")"
if [ ! -f "$config_file" ]; then
    echo "Error: config file not found: $config_file"
    exit 1
fi

if ! command -v yq &>/dev/null; then
    echo "Error: yq not installed."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="/work/index_execution"
CONFIG_DIR="$(dirname "$config_file")"
GT_BIN="$REPO_ROOT/algorithm/diskann/build/compute_groundtruth"

if [ ! -x "$GT_BIN" ]; then
    echo "Error: compute_groundtruth binary not found / not executable at $GT_BIN"
    exit 1
fi

ANCHOR_K="${ANCHOR_K:-15}"

data_rel=$(yq e '.data' "$config_file")
learn_rel=$(yq e '.learn_queries' "$config_file")
fused_rel=$(yq e '.fused_data' "$config_file")

for name in data learn_queries fused_data; do
    val=$(yq e ".${name}" "$config_file")
    if [ -z "$val" ] || [ "$val" = "null" ]; then
        echo "Error: config is missing '${name}'."
        exit 1
    fi
done

xb_path="$CONFIG_DIR/$data_rel"
xt_path="$CONFIG_DIR/$learn_rel"
fused_path="$CONFIG_DIR/$fused_rel"

[ -f "$xb_path" ] || { echo "Error: data file missing: $xb_path"; exit 1; }
[ -f "$xt_path" ] || { echo "Error: learn_queries file missing: $xt_path"; exit 1; }

nn_tmp_dir="$(mktemp -d)"
trap 'rm -rf "$nn_tmp_dir"' EXIT
nn_file="$nn_tmp_dir/xb_in_xt_k${ANCHOR_K}.bin"

echo "[cdmg prepare] config            = $config_file"
echo "[cdmg prepare] xb (data)         = $xb_path"
echo "[cdmg prepare] xt (learn_queries)= $xt_path"
echo "[cdmg prepare] anchor K          = $ANCHOR_K"
echo "[cdmg prepare] fused_data target = $fused_path"

echo "[cdmg prepare] step 1: compute_groundtruth (mips, K=$ANCHOR_K)"
"$GT_BIN" \
    --data_type float \
    --dist_fn mips \
    --base_file "$xt_path" \
    --query_file "$xb_path" \
    --gt_file "$nn_file" \
    --K "$ANCHOR_K"

echo "[cdmg prepare] step 2: build fused base"
python3 "$SCRIPT_DIR/gen_fused_base.py" \
    --config "$config_file" \
    --nn_file "$nn_file" \
    -k "$ANCHOR_K"

echo "[cdmg prepare] done."
