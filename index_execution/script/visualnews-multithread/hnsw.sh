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
K_at_p45="$(yq e -r '.K_at_p45' "$data_config")"
K_at_p70="$(yq e -r '.K_at_p70' "$data_config")"
K_at_p95="$(yq e -r '.K_at_p95' "$data_config")"

require_nonnull "dataset"    "$dataset"    "${data_config}:.name"
require_nonnull "data_file"  "$data_file"  "${data_config}:.data"
require_nonnull "query_file" "$query_file" "${data_config}:.queries"
require_nonnull "learn_name" "$learn_name" "${data_config}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${data_config}:.K_at_p45"
require_nonnull "K_at_p70"   "$K_at_p70"   "${data_config}:.K_at_p70"
require_nonnull "K_at_p95"   "$K_at_p95"   "${data_config}:.K_at_p95"

direction="$learn_name"

export MKL_THREADING_LAYER=GNU
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=${BUILD_THREADS:-32}

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

L_small="10 20 40 80 160 320 640 1280 2560 5120"
L_large="$L_small $K_at_p45 $K_at_p70 $K_at_p95 784 960 1568 1920 3135 3840 7240 10240 20480 40960 81920"

K_list=(1 10 100 "$K_at_p45" "$K_at_p70" "$K_at_p95")
thread_list="1,4,8,16,32"

build_spec() {
  local mode="$1"
  local spec=""
  for K in "${K_list[@]}"; do
    local l_list
    if [ "$K" = "1" ] || [ "$K" = "10" ] || [ "$K" = "100" ]; then
      l_list="$L_small"
    else
      l_list="$L_large"
    fi

    local vals=""
    for L in $l_list; do
      if [ "$mode" = "filter" ] && [ "$L" -lt "$K" ]; then
        continue
      fi
      if [ -z "$vals" ]; then vals="$L"; else vals="${vals},${L}"; fi
    done

    if [ -n "$vals" ]; then
      if [ -z "$spec" ]; then spec="${K}:${vals}"; else spec="${spec};${K}:${vals}"; fi
    fi
  done
  printf '%s' "$spec"
}

ef_search_spec="$(build_spec filter)"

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
  echo "ef_search_spec=${ef_search_spec}"
  echo "hnsw_repo=/work/index_execution/algorithm_multithread/hnsw"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_hnsw() {
  local metric="$1"
  local M="$2"
  local ef_construction="$3"

  local outdir="../../${result_path}/${dataset}/hnsw/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${M}_${ef_construction}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --M "$M" \
    --ef_construction "$ef_construction" \
    --ef_search_spec "$ef_search_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/hnsw

for metric in knn_recall label_recall; do
  base=".${direction}.${metric}.hnsw"

  M="$(yq e -r "${base}.M" "$index_config")"
  ef_construction="$(yq e -r "${base}.ef_construction" "$index_config")"

  require_nonnull "M"               "$M"               "${index_config}:${base}.M"
  require_nonnull "ef_construction" "$ef_construction" "${index_config}:${base}.ef_construction"

  {
    echo "hnsw_${direction}_${metric}_M=${M}"
    echo "hnsw_${direction}_${metric}_ef_construction=${ef_construction}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => M=${M} efC=${ef_construction}"
  run_group_hnsw "$metric" "$M" "$ef_construction"
done

echo "Done. Results under: ${result_root}/${dataset}/hnsw/${direction}/multi_k/"
