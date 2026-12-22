#!/usr/bin/env bash
set -e
for model in "clip_laion_vitb_32" "clip_laion_vitl_14" "clip_laion_vitG_14" "siglip2_vitb_32" "siglip2_vitl_16" \
  "qwen3_vl_embedding_2b" "colpali_v1.3" "ops_colqwen3_4b"; do
  mrl=""
  [ $model = qwen3_vl_embedding_2b ] && mrl="--mrl_dims 1024,512,256,128,64"
  CUDA_VISIBLE_DEVICES=0 python encoders.py \
    --dataset wit \
    --dataset_dir "/path/to/dataset/wit/hf_cache" \
    --image_dir "/path/to/dataset/wit/images" \
    --model $model $mrl \
    --wit_test_ratio 0.005 \
    --output_dir "../index_execution/data/wit/$model"
done
