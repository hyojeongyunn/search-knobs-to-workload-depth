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
K_at_p60="$(yq e -r '.K_at_p60' "$data_config")"
K_at_p70="$(yq e -r '.K_at_p70' "$data_config")"

require_nonnull "dataset"    "$dataset"    "${data_config}:.name"
require_nonnull "data_file"  "$data_file"  "${data_config}:.data"
require_nonnull "query_file" "$query_file" "${data_config}:.queries"
require_nonnull "learn_name" "$learn_name" "${data_config}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${data_config}:.K_at_p45"
require_nonnull "K_at_p60"   "$K_at_p60"   "${data_config}:.K_at_p60"
require_nonnull "K_at_p70"   "$K_at_p70"   "${data_config}:.K_at_p70"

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

K_list=(1 10 100 "$K_at_p45" "$K_at_p60" "$K_at_p70")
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
  echo "faiss_repo=/work/index_execution/algorithm_multithread/faiss"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_faiss_ivf() {
  local metric="$1"
  local nlist="$2"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes list is not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_cluster_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/faiss_ivf/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${nlist}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} (faiss_ivf nlist=${nlist}) -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} (faiss_ivf nlist=${nlist}) -> ${out_tsv}"
  ./build/ivf \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --nprobe_spec "$nprobe_spec" \
    --num_threads "$thread_list"
}

run_group_faiss_ivfpqfs() {
  local metric="$1"
  local nlist="$2"
  local m="$3"
  local nbits="$4"
  local bbs="$5"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes list is not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_cluster_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/faiss_ivfpqfs/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${nlist}_${m}_${nbits}_${bbs}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction}/${metric} (faiss_ivfpqfs nlist=${nlist}) -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction}/${metric} (faiss_ivfpqfs nlist=${nlist} m=${m} nbits=${nbits} bbs=${bbs}) -> ${out_tsv}"
  ./build/ivfpqfs \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --m "$m" \
    --nbits "$nbits" \
    --bbs "$bbs" \
    --nprobe_spec "$nprobe_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/faiss

for metric in knn_recall label_recall; do
  base_ivf=".${direction}.${metric}.faiss_ivf"
  nlist_ivf="$(yq e -r "${base_ivf}.nlist" "$index_config")"
  require_nonnull "faiss_ivf.nlist" "$nlist_ivf" "${index_config}:${base_ivf}.nlist"

  {
    echo "faiss_ivf_${direction}_${metric}_nlist=${nlist_ivf}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => faiss_ivf nlist=${nlist_ivf}"
  run_group_faiss_ivf "$metric" "$nlist_ivf"

  base_pq=".${direction}.${metric}.faiss_ivfpqfs"
  nlist_pq="$(yq e -r "${base_pq}.nlist" "$index_config")"
  m_pq="$(yq e -r "${base_pq}.m" "$index_config")"
  nbits_pq="$(yq e -r "${base_pq}.nbits" "$index_config")"
  bbs_pq="$(yq e -r "${base_pq}.bbs" "$index_config")"

  require_nonnull "faiss_ivfpqfs.nlist" "$nlist_pq" "${index_config}:${base_pq}.nlist"
  require_nonnull "faiss_ivfpqfs.m"     "$m_pq"     "${index_config}:${base_pq}.m"
  require_nonnull "faiss_ivfpqfs.nbits" "$nbits_pq" "${index_config}:${base_pq}.nbits"
  require_nonnull "faiss_ivfpqfs.bbs"   "$bbs_pq"   "${index_config}:${base_pq}.bbs"

  {
    echo "faiss_ivfpqfs_${direction}_${metric}_nlist=${nlist_pq}"
    echo "faiss_ivfpqfs_${direction}_${metric}_m=${m_pq}"
    echo "faiss_ivfpqfs_${direction}_${metric}_nbits=${nbits_pq}"
    echo "faiss_ivfpqfs_${direction}_${metric}_bbs=${bbs_pq}"
  } >> "$manifest"

  echo "[RUN] ${direction}/${metric} => faiss_ivfpqfs nlist=${nlist_pq} m=${m_pq} nbits=${nbits_pq} bbs=${bbs_pq}"
  run_group_faiss_ivfpqfs "$metric" "$nlist_pq" "$m_pq" "$nbits_pq" "$bbs_pq"
done

echo "Done. Results under: ${result_root}/${dataset}/faiss_*/${direction}/multi_k/"
