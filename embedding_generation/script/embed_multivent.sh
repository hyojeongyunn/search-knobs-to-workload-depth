#!/usr/bin/env bash
set -e
CUDA_VISIBLE_DEVICES=0 python encoders.py \
    --dataset multivent \
    --dataset_dir "/path/to/dataset/multivent2" \
    --model qwen3_vl_embedding_2b \
    --mrl_dims 1024,512,256,128,64 \
    --num_workers 12 \
    --output_dir "../index_execution/data/multivent/qwen3_vl_embedding_2b"
