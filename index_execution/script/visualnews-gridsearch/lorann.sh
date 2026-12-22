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
dim="$(yq e -r '.dim' "$config_file")"
learn_name="$(yq e -r '.learn_name' "$config_file")"
learn_queries="$(yq e -r '.learn_queries' "$config_file")"
K_at_p45="$(yq e -r '.K_at_p45' "$config_file")"
K_at_p70="$(yq e -r '.K_at_p70' "$config_file")"
K_at_p95="$(yq e -r '.K_at_p95' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "dim"        "$dim"        "${config_file}:.dim"
require_nonnull "learn_name" "$learn_name" "${config_file}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${config_file}:.K_at_p45"
require_nonnull "K_at_p70"   "$K_at_p70"   "${config_file}:.K_at_p70"
require_nonnull "K_at_p95"   "$K_at_p95"   "${config_file}:.K_at_p95"

direction="$learn_name"

export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "$dim" -lt 200 ]; then
  global_dim=-1
elif [ "$dim" -le 1000 ]; then
  global_dim=128
else
  global_dim=256
fi
rank=32
train_size=5

declare -A cts_list
cts_list=(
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

K_list=(1 10 100 "$K_at_p45" "$K_at_p70" "$K_at_p95")
n_clusters_grid=(16 64 256 512 1024 2048 4096)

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
  echo "learn_queries=${learn_queries}"
  echo "learn_name=${learn_name}"
  echo "direction=${direction}"
  echo "dim=${dim}"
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
  echo "n_clusters_grid=${n_clusters_grid[*]}"
  echo "global_dim=${global_dim}"
  echo "rank=${rank}"
  echo "train_size=${train_size}"
  echo "lorann_repo=/work/index_execution/algorithm/lorann"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_lorann() {
  local n_clusters="$1"

  local cl_list="${cts_list[$n_clusters]:-}"
  if [ -z "${cl_list}" ]; then
    echo "Error: cts_list is not defined for n_clusters=${n_clusters}"
    exit 1
  fi
  local cts_spec="$(build_cluster_spec "$cl_list")"

  local outdir="../../${result_path}/${dataset}/lorann/${direction}"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${n_clusters}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] n_clusters=${n_clusters} -> exists: ${out_tsv}"
    return
  fi

  learn_query_args=""
  if [ -n "$learn_queries" ] && [ "$learn_queries" != "null" ]; then
    learn_query_args="--learn_queries ../../data/${dataset}/${learn_queries}"
  fi

  echo "[RUN]  n_clusters=${n_clusters} global_dim=${global_dim} rank=${rank} -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    $learn_query_args \
    --tsv_out "$out_tsv" \
    --dist ip \
    --n_clusters "$n_clusters" \
    --global_dim "$global_dim" \
    --rank "$rank" \
    --train_size "$train_size" \
    --clusters_to_search_spec "$cts_spec"
}

cd /work/index_execution/algorithm/lorann

for n_clusters in "${n_clusters_grid[@]}"; do
  run_lorann "$n_clusters"
done

echo "Done. Results under: ${result_root}/${dataset}/lorann/${direction}/"
