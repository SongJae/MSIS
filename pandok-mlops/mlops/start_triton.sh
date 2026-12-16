#!/usr/bin/env bash
# Triton 추론 서버 — model_repository 의 rfdetr 최신 2개 버전을 서빙 (새 버전 폴더가 생기면 자동 반영)
REPO=${TRITON_REPO:-$(cd "$(dirname "$0")" && pwd)/triton/model_repository}
IMAGE=${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.08-py3}
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$REPO:/models" "$IMAGE" \
  tritonserver --model-repository=/models --model-control-mode=poll --repository-poll-secs=60
