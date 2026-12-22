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

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

K_list=(1 10 100 "$K_at_p90" "$K_at_p95" "$K_at_p99")
thread_list="1,4,8,16,32"
default_qtype="8bit"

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
  echo "K_list=${K_list[*]}"
  echo "thread_list=${thread_list}"
  echo "faiss_repo=/work/index_execution/algorithm_multithread/faiss"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_faiss_ivfsq() {
  local metric="$1"
  local nlist="$2"
  local qtype="$3"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes list is not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_cluster_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/faiss_ivfsq/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${nlist}_${qtype}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} (faiss_ivfsq nlist=${nlist} qtype=${qtype}) -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} (faiss_ivfsq nlist=${nlist} qtype=${qtype}) -> ${out_tsv}"
  ./build/ivfsq \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --qtype "$qtype" \
    --nprobe_spec "$nprobe_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/faiss

for metric in knn_recall label_recall; do
  base_sq=".${direction}.${metric}.faiss_ivfsq"
  base_ivf=".${direction}.${metric}.faiss_ivf"

  nlist_sq="$(yq e -r "${base_sq}.nlist" "$index_config")"
  nlist_src="${base_sq}.nlist"
  if [ -z "$nlist_sq" ] || [ "$nlist_sq" = "null" ]; then
    nlist_sq="$(yq e -r "${base_ivf}.nlist" "$index_config")"
    nlist_src="${base_ivf}.nlist (fallback)"
  fi
  require_nonnull "faiss_ivfsq.nlist" "$nlist_sq" "${index_config}:${base_sq}.nlist or ${base_ivf}.nlist"

  qtype_sq="$(yq e -r "${base_sq}.qtype" "$index_config")"
  qtype_src="${base_sq}.qtype"
  if [ -z "$qtype_sq" ] || [ "$qtype_sq" = "null" ]; then
    qtype_sq="$default_qtype"
    qtype_src="default"
  fi

  {
    echo "faiss_ivfsq_${direction}_${metric}_nlist=${nlist_sq}"
    echo "faiss_ivfsq_${direction}_${metric}_nlist_source=${nlist_src}"
    echo "faiss_ivfsq_${direction}_${metric}_qtype=${qtype_sq}"
    echo "faiss_ivfsq_${direction}_${metric}_qtype_source=${qtype_src}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => faiss_ivfsq nlist=${nlist_sq} (${nlist_src}) qtype=${qtype_sq} (${qtype_src})"
  run_group_faiss_ivfsq "$metric" "$nlist_sq" "$qtype_sq"
done

echo "Done. Results under: ${result_root}/${dataset}/faiss_ivfsq/${direction}/multi_k/"
