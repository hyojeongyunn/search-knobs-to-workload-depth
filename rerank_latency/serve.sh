#!/usr/bin/env bash
set -e
dir=$(realpath "$1")
gpus=${@:2}
gpus=${gpus:-0 1 2 3}
find "$dir/images" -type f -print0 | xargs -0 -P 8 cat > /dev/null
for g in $gpus; do
  docker run -d --name rerank$g --gpus device=$g --ipc=host -p $((8000 + g)):8000 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -v "$dir:$dir:ro" \
    -v "$(realpath "$(dirname "$0")")/qwen3vl_chat.jinja:/qwen3vl_chat.jinja:ro" \
    vllm/vllm-openai:v0.30.0 Qwen/Qwen3-VL-Reranker-8B --served-model-name qwen3-vl-reranker \
    --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.92 \
    --max-num-seqs 256 --max-num-batched-tokens 32768 \
    --limit-mm-per-prompt '{"image":1}' --allowed-local-media-path "$dir" \
    --max-logprobs 20 --logprobs-mode processed_logprobs --api-server-count 2 \
    --chat-template /qwen3vl_chat.jinja
done
for g in $gpus; do
  until curl -sf localhost:$((8000 + g))/health > /dev/null; do sleep 10; done
done
