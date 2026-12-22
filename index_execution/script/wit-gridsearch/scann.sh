#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 config.yaml"
  exit 1
fi

config_file="$(realpath "$1")"

if [ ! -f "$config_file" ]; then
  echo "Error: Configuration file '$config_file' does not exist."
  exit 1
fi

if ! command -v yq &> /dev/null; then
  echo "Error: yq is not installed."
  exit 1
fi

require_nonnull() {
  local name="$1"; local val="$2"; local where="$3"
  if [ -z "$val" ] || [ "$val" = "null" ]; then
    echo "Error: missing/null '${name}' at ${where}"
    exit 1
  fi
}

dataset="$(yq e -r '.name' "$config_file")"
data_file="$(yq e -r '.data' "$config_file")"
query_file="$(yq e -r '.queries' "$config_file")"
learn_name="$(yq e -r '.learn_name' "$config_file")"
K_at_p45="$(yq e -r '.K_at_p45' "$config_file")"
K_at_p60="$(yq e -r '.K_at_p60' "$config_file")"
K_at_p70="$(yq e -r '.K_at_p70' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "learn_name" "$learn_name" "${config_file}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${config_file}:.K_at_p45"
require_nonnull "K_at_p60"   "$K_at_p60"   "${config_file}:.K_at_p60"
require_nonnull "K_at_p70"   "$K_at_p70"   "${config_file}:.K_at_p70"

direction="$learn_name"

export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

declare -A leaves_list
leaves_list=(
  ["16"]="1 2 4 8 16"
  ["64"]="1 2 4 8 16 32 64"
  ["256"]="1 2 4 8 16 32 64 128 256"
  ["512"]="1 2 4 8 16 32 64 128 256 512"
  ["1024"]="1 2 4 8 16 32 64 128 256 512 1024"
  ["2048"]="1 2 4 8 16 32 64 128 256 512 1024 2048"
  ["4096"]="1 2 4 8 16 32 64 128 256 512 1024 2048 4096"
)

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

K_list=(1 10 100 "$K_at_p45" "$K_at_p60" "$K_at_p70")
num_leaves_grid=(16 64 256 512 1024 2048 4096)

build_cluster_spec() {
  local vals="$1"
  local vals_csv="${vals// /,}"
  local spec=""
  for K in "${K_list[@]}"; do
    if [ -z "$spec" ]; then spec="${K}:${vals_csv}"; else spec="${spec};${K}:${vals_csv}"; fi
  done
  printf '%s' "$spec"
}

mkdir -p "$result_root"
manifest="${result_root}/manifest.log"

{
  echo "timestamp=${timestamp}"
  echo "script=$(realpath "$0" 2>/dev/null || echo "$0")"
  echo "config_file=${config_file}"
  echo "dataset=${dataset}"
  echo "data_file=${data_file}"
  echo "query_file=${query_file}"
  echo "learn_name=${learn_name}"
  echo "direction=${direction}"
  echo "result_root=${result_root}"
  echo "pwd_before_cd=$(pwd)"
  echo "user=$(whoami 2>/dev/null || true)"
  echo "host=$(hostname 2>/dev/null || true)"
  echo "uname=$(uname -a 2>/dev/null || true)"
  echo "yq_version=$(yq --version 2>/dev/null || true)"
  echo "OMP_NUM_THREADS=${OMP_NUM_THREADS}"
  echo "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}"
  echo "MKL_NUM_THREADS=${MKL_NUM_THREADS}"
  echo "MKL_ENABLE_INSTRUCTIONS=${MKL_ENABLE_INSTRUCTIONS}"
  echo "K_list=${K_list[*]}"
  echo "num_leaves_grid=${num_leaves_grid[*]}"
  echo "scann_repo=/work/index_execution/algorithm/scann"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_scann() {
  local num_leaves="$1"

  local lv_list="${leaves_list[$num_leaves]:-}"
  if [ -z "${lv_list}" ]; then
    echo "Error: leaves_list is not defined for num_leaves=${num_leaves}"
    exit 1
  fi
  local leaves_spec="$(build_cluster_spec "$lv_list")"

  local num_leaves_to_search=$(( num_leaves / 16 ))
  if [ "$num_leaves_to_search" -lt 1 ]; then
    num_leaves_to_search=1
  fi

  local outdir="../../${result_path}/${dataset}/scann/${direction}"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${num_leaves}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] num_leaves=${num_leaves} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  num_leaves=${num_leaves} num_leaves_to_search=${num_leaves_to_search} -> ${out_tsv}"
  python3 main.py \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --num_leaves "$num_leaves" \
    --num_leaves_to_search "$num_leaves_to_search" \
    --leaves_spec "$leaves_spec" \
    --anisotropic_threshold 0.2
}

cd /work/index_execution/algorithm/scann

for num_leaves in "${num_leaves_grid[@]}"; do
  run_scann "$num_leaves"
done

echo "Done. Results under: ${result_root}/${dataset}/scann/${direction}/"
