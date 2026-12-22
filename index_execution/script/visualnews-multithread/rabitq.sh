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
  local name="$1"; local val="$2"; local where="$3"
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

export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

declare -A nprobes
nprobes=(
  ["16"]="1 2 4 8 16"
  ["64"]="1 2 4 8 16 32 64"
  ["256"]="1 2 4 8 16 32 64 128 256"
  ["512"]="1 2 4 8 16 32 64 128 256 512"
  ["1024"]="1 2 4 8 16 32 64 128 256 512 1024"
  ["2048"]="1 2 4 8 16 32 64 128 256 512 1024 2048"
  ["4096"]="1 2 4 8 16 32 64 128 256 512 1024 2048 4096"
)

K_list=(1 10 100 "$K_at_p45" "$K_at_p70" "$K_at_p95")
thread_list="1,4,8,16,32"

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

build_nprobe_spec() {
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
  echo "rabitq_repo=/work/index_execution/algorithm_multithread/rabitq"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_rabitq() {
  local metric="$1"
  local nlist="$2"
  local total_bits="$3"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_nprobe_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/rabitq/${direction}/multi_k"
  mkdir -p "$outdir"
  local out_tsv="${outdir}/${nlist}_b${total_bits}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${metric} nlist=${nlist} bits=${total_bits} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${metric} nlist=${nlist} bits=${total_bits} -> ${out_tsv}"
  ./build/rabitq \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out_template "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --total_bits "$total_bits" \
    --nprobe_spec "$nprobe_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/rabitq

for metric in knn_recall label_recall; do
  base=".${direction}.${metric}.rabitq"
  nlist="$(yq e -r "${base}.nlist" "$index_config")"
  total_bits="$(yq e -r "${base}.total_bits" "$index_config")"

  require_nonnull "rabitq.nlist"       "$nlist"       "${index_config}:${base}.nlist"
  require_nonnull "rabitq.total_bits"  "$total_bits"  "${index_config}:${base}.total_bits"

  {
    echo "rabitq_${direction}_${metric}_nlist=${nlist}"
    echo "rabitq_${direction}_${metric}_total_bits=${total_bits}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => rabitq nlist=${nlist} total_bits=${total_bits}"
  run_rabitq "$metric" "$nlist" "$total_bits"
done

echo "Done. Results under: ${result_root}/${dataset}/rabitq/${direction}/multi_k/"
