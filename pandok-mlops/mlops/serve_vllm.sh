#!/usr/bin/env bash
# 주기 정규화용 Qwen3-VL-8B 서버 (폐쇄망, 반입한 vLLM 이미지 + 로컬 가중치)
MODEL_ROOT=${PANDOK_MODEL_ROOT:-/opt/pandok/models}
IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:latest}   # docker load 로 들여온 태그
docker run --gpus all --rm -p 8100:8000 --ipc=host \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -v "$MODEL_ROOT/qwen3-vl/Qwen3-VL-8B-Instruct:/model:ro" \
  "$IMAGE" --model /model --served-model-name qwen3-vl \
  --max-model-len 8192 --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85
