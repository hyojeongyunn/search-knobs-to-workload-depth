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
learn_query_file="$(yq e -r '.learn_queries' "$data_config")"
K_at_p45="$(yq e -r '.K_at_p45' "$data_config")"
K_at_p70="$(yq e -r '.K_at_p70' "$data_config")"
K_at_p95="$(yq e -r '.K_at_p95' "$data_config")"

require_nonnull "dataset"          "$dataset"          "${data_config}:.name"
require_nonnull "data_file"        "$data_file"        "${data_config}:.data"
require_nonnull "query_file"       "$query_file"       "${data_config}:.queries"
require_nonnull "learn_name"       "$learn_name"       "${data_config}:.learn_name"
require_nonnull "learn_query_file" "$learn_query_file" "${data_config}:.learn_queries"
require_nonnull "K_at_p45"         "$K_at_p45"         "${data_config}:.K_at_p45"
require_nonnull "K_at_p70"         "$K_at_p70"         "${data_config}:.K_at_p70"
require_nonnull "K_at_p95"         "$K_at_p95"         "${data_config}:.K_at_p95"

direction="$learn_name"

export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_ENABLE_INSTRUCTIONS=AVX2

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

L_search_spec="$(build_spec filter)"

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
  echo "learn_query_file=${learn_query_file}"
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
  echo "L_search_spec=${L_search_spec}"
  echo "ood_diskann_repo=/work/index_execution/algorithm_multithread/ood_diskann"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_ood_diskann() {
  local metric="$1"
  local R="$2"
  local L_build="$3"
  local alpha="$4"

  local outdir="../../${result_path}/${dataset}/ood_diskann/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${R}_${L_build}_${alpha}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --learn_query "../../data/${dataset}/${learn_query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --R "$R" \
    --L_build "$L_build" \
    --alpha "$alpha" \
    --L_search_spec "$L_search_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/ood_diskann

for metric in knn_recall label_recall; do
  base=".${direction}.${metric}.ood_diskann"

  R="$(yq e -r "${base}.R" "$index_config")"
  L_build="$(yq e -r "${base}.L_build" "$index_config")"
  alpha="$(yq e -r "${base}.alpha" "$index_config")"

  require_nonnull "R"       "$R"       "${index_config}:${base}.R"
  require_nonnull "L_build" "$L_build" "${index_config}:${base}.L_build"
  require_nonnull "alpha"   "$alpha"   "${index_config}:${base}.alpha"

  {
    echo "ood_diskann_${direction}_${metric}_R=${R}"
    echo "ood_diskann_${direction}_${metric}_L_build=${L_build}"
    echo "ood_diskann_${direction}_${metric}_alpha=${alpha}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => R=${R}, L_build=${L_build}, alpha=${alpha}"
  run_group_ood_diskann "$metric" "$R" "$L_build" "$alpha"
done

echo "Done. Results under: ${result_root}/${dataset}/ood_diskann/${direction}/multi_k/"
