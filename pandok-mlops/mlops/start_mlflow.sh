#!/usr/bin/env bash
# MLflow 추적 서버 (폐쇄망 내부) — 실험 기록 + 모델 레지스트리
DATA=${MLFLOW_DATA:-/data/mlflow}
mkdir -p "$DATA/artifacts"
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri "sqlite:///$DATA/mlflow.db" \
  --artifacts-destination "$DATA/artifacts"
