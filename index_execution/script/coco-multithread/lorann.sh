#!/bin/bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 data.yaml index.yaml"
  exit 1
fi

data_config="$(realpath "$1")"
index_config="$(realpath "$2")"

for f in "$data_config" "$index_config"; do
  if [ ! -f "$f" ]; then
    echo "Error: Configuration file '$f' does not exist."
    exit 1
  fi
done

if ! command -v yq &> /dev/null; then
  echo "Error: yq is not installed."
  exit 1
fi

require_nonnull() {
  local name="$1"
  local val="$2"
  local where="$3"
  if [ -z "$val" ] || [ "$val" = "null" ]; then
    echo "Error: missing/null '${name}' at ${where}"
    exit 1
  fi
}

dataset="$(yq e -r '.name' "$data_config")"
data_file="$(yq e -r '.data' "$data_config")"
query_file="$(yq e -r '.queries' "$data_config")"
learn_name="$(yq e -r '.learn_name' "$data_config")"
learn_queries="$(yq e -r '.learn_queries' "$data_config")"
K_at_p90="$(yq e -r '.K_at_p90' "$data_config")"
K_at_p95="$(yq e -r '.K_at_p95' "$data_config")"
K_at_p99="$(yq e -r '.K_at_p99' "$data_config")"

require_nonnull "dataset"    "$dataset"    "${data_config}:.name"
require_nonnull "data_file"  "$data_file"  "${data_config}:.data"
require_nonnull "query_file" "$query_file" "${data_config}:.queries"
require_nonnull "learn_name" "$learn_name" "${data_config}:.learn_name"
require_nonnull "K_at_p90"   "$K_at_p90"   "${data_config}:.K_at_p90"
require_nonnull "K_at_p95"   "$K_at_p95"   "${data_config}:.K_at_p95"
require_nonnull "K_at_p99"   "$K_at_p99"   "${data_config}:.K_at_p99"

direction="$learn_name"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_ENABLE_INSTRUCTIONS=AVX2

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

K_list=(1 10 100 "$K_at_p90" "$K_at_p95" "$K_at_p99")
thread_list="1,4,8,16,32"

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
  echo "data_config=${data_config}"
  echo "index_config=${index_config}"
  echo "dataset=${dataset}"
  echo "data_file=${data_file}"
  echo "query_file=${query_file}"
  echo "learn_queries=${learn_queries}"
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
  echo "thread_list=${thread_list}"
  echo "K_list=${K_list[*]}"
  echo "lorann_repo=/work/index_execution/algorithm_multithread/lorann"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_lorann() {
  local metric="$1"
  local n_clusters="$2"
  local global_dim="$3"
  local rank="$4"
  local train_size="$5"

  local cl_list="${cts_list[$n_clusters]:-}"
  if [ -z "${cl_list}" ]; then
    echo "Error: cts_list is not defined for n_clusters=${n_clusters}"
    exit 1
  fi
  local cts_spec="$(build_cluster_spec "$cl_list")"

  local outdir="../../${result_path}/${dataset}/lorann/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${n_clusters}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} -> exists: ${out_tsv}"
    return
  fi

  learn_query_args=""
  if [ -n "$learn_queries" ] && [ "$learn_queries" != "null" ]; then
    learn_query_args="--learn_queries ../../data/${dataset}/${learn_queries}"
  fi

  echo "[RUN]  ${direction}/${metric} (lorann n_clusters=${n_clusters} global_dim=${global_dim} rank=${rank}) -> ${out_tsv}"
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
    --clusters_to_search_spec "$cts_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/lorann

for metric in knn_recall label_recall; do
  base=".${direction}.${metric}.lorann"
  n_clusters="$(yq e -r "${base}.n_clusters" "$index_config")"
  global_dim="$(yq e -r "${base}.global_dim" "$index_config")"
  rank="$(yq e -r "${base}.rank" "$index_config")"
  train_size="$(yq e -r "${base}.train_size" "$index_config")"

  require_nonnull "lorann.n_clusters" "$n_clusters" "${index_config}:${base}.n_clusters"
  require_nonnull "lorann.global_dim" "$global_dim" "${index_config}:${base}.global_dim"
  require_nonnull "lorann.rank"       "$rank"       "${index_config}:${base}.rank"
  require_nonnull "lorann.train_size" "$train_size" "${index_config}:${base}.train_size"

  {
    echo "lorann_${direction}_${metric}_n_clusters=${n_clusters}"
    echo "lorann_${direction}_${metric}_global_dim=${global_dim}"
    echo "lorann_${direction}_${metric}_rank=${rank}"
    echo "lorann_${direction}_${metric}_train_size=${train_size}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => lorann n_clusters=${n_clusters} global_dim=${global_dim} rank=${rank} train_size=${train_size}"
  run_group_lorann "$metric" "$n_clusters" "$global_dim" "$rank" "$train_size"
done

echo "Done. Results under: ${result_root}/${dataset}/lorann/${direction}/multi_k/"
