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
  echo "scann_repo=/work/index_execution/algorithm_multithread/scann"
  echo "scann_binary=/work/index_execution/algorithm_multithread/scann/build/main"
  echo "scann_source_version=$(grep -m1 ^version /work/index_execution/algorithm_multithread/scann/include/pyproject.toml 2>/dev/null || echo NA)"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_scann() {
  local metric="$1"
  local num_leaves="$2"
  local num_leaves_to_search="$3"

  local lv_list="${leaves_list[$num_leaves]:-}"
  if [ -z "${lv_list}" ]; then
    echo "Error: leaves_list is not defined for num_leaves=${num_leaves}"
    exit 1
  fi
  local leaves_spec="$(build_cluster_spec "$lv_list")"

  local outdir="../../${result_path}/${dataset}/scann/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${num_leaves}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} (scann num_leaves=${num_leaves}) -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --num_leaves "$num_leaves" \
    --num_leaves_to_search "$num_leaves_to_search" \
    --leaves_spec "$leaves_spec" \
    --num_threads "$thread_list" \
    --anisotropic_threshold 0.2
}

cd /work/index_execution/algorithm_multithread/scann

if [ ! -x build/main ]; then
  echo "Error: build/main not found. Build it first: bash build.sh (inside the experiment-bazel container)"
  exit 1
fi

for metric in knn_recall label_recall; do
  base=".${direction}.${metric}.scann"
  num_leaves="$(yq e -r "${base}.num_leaves" "$index_config")"
  num_leaves_to_search="$(yq e -r "${base}.num_leaves_to_search" "$index_config")"

  require_nonnull "scann.num_leaves"           "$num_leaves"           "${index_config}:${base}.num_leaves"
  require_nonnull "scann.num_leaves_to_search" "$num_leaves_to_search" "${index_config}:${base}.num_leaves_to_search"

  {
    echo "scann_${direction}_${metric}_num_leaves=${num_leaves}"
    echo "scann_${direction}_${metric}_num_leaves_to_search=${num_leaves_to_search}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => scann num_leaves=${num_leaves} num_leaves_to_search=${num_leaves_to_search}"
  run_group_scann "$metric" "$num_leaves" "$num_leaves_to_search"
done

echo "Done. Results under: ${result_root}/${dataset}/scann/${direction}/multi_k/"
