#!/usr/bin/env bash
# ============================================================================
# [인터넷 PC에서 실행] 폐쇄망 반입 번들 만들기
#   패키지(휠) · 모델 가중치 · 소스 저장소 · 도커 이미지를 한 폴더(bundle/)에 모으고 SHA-256 목록을 만든다.
#   ※ 폐쇄망 서버와 같은 OS · 파이썬 · CUDA 버전에서 실행해야 휠이 맞는다(같은 베이스 컨테이너 안에서 실행 권장).
#
#   bash offline/download_online.sh            # 전체
#   SKIP_DOCKER=1 bash offline/download_online.sh   # 도커 이미지 제외
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
B=${BUNDLE:-bundle}
mkdir -p "$B"/{wheels/{core,torch,ocr,mmrotate,mlops},models,src,docker}

# ---- 버전·인덱스 (폐쇄망 서버 GPU 드라이버에 맞게 조정) ---------------------------
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}
PADDLE_INDEX=${PADDLE_INDEX:-https://www.paddlepaddle.org.cn/packages/stable/cu126/}
MMCV_INDEX=${MMCV_INDEX:-https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html}
MMROTATE_TAG=${MMROTATE_TAG:-v1.0.0rc1}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:latest}                   # 받은 뒤 실제 태그로 고정해 기록하세요
TRITON_IMAGE=${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.08-py3}
MLFLOW_IMAGE=${MLFLOW_IMAGE:-ghcr.io/mlflow/mlflow:latest}
CVAT_TAG=${CVAT_TAG:-v2.20.0}

echo "== 1) 파이썬 패키지(휠) =="
pip download -r requirements/core.txt -d "$B/wheels/core"
pip download -r requirements/torch.txt -d "$B/wheels/torch" --extra-index-url "$TORCH_INDEX"
SAM2_BUILD_CUDA=0 pip wheel --no-deps "git+https://github.com/facebookresearch/sam2.git" -w "$B/wheels/torch"
pip download -r requirements/ocr.txt -d "$B/wheels/ocr" --extra-index-url "$PADDLE_INDEX"
pip download "torch==2.0.1" "torchvision==0.15.2" -d "$B/wheels/mmrotate" --extra-index-url https://download.pytorch.org/whl/cu118
pip download -r requirements/mmrotate.txt -d "$B/wheels/mmrotate" -f "$MMCV_INDEX"
pip download -r requirements/mlops.txt -d "$B/wheels/mlops"

echo "== 2) 소스 저장소 =="
[ -d "$B/src/mmrotate" ] || git clone --depth 1 -b "$MMROTATE_TAG" https://github.com/open-mmlab/mmrotate.git "$B/src/mmrotate"
[ -d "$B/src/cvat" ] || git clone --depth 1 -b "$CVAT_TAG" https://github.com/cvat-ai/cvat.git "$B/src/cvat"
pip download --no-deps -d "$B/wheels/mmrotate" "git+https://github.com/open-mmlab/mmrotate.git@$MMROTATE_TAG" || \
  (cd "$B/src/mmrotate" && pip wheel --no-deps . -w "../../wheels/mmrotate")

echo "== 3) 모델 가중치 (offline/weights_manifest.yaml 목록) =="
# 받은 커밋 해시·파일별 SHA-256 을 bundle/models/weights_lock.json 에 기록하고 공급처 해시와 대조한다.
pip install -q huggingface_hub pyyaml rfdetr
HF_HOME="$PWD/$B/models/hf_cache" python offline/fetch_weights.py --bundle "$B" --all

if [ "${SKIP_DOCKER:-0}" != "1" ]; then
  echo "== 4) 도커 이미지 =="
  for IMG in "$VLLM_IMAGE" "$TRITON_IMAGE" "$MLFLOW_IMAGE"; do
    docker pull "$IMG"
    docker save "$IMG" | gzip > "$B/docker/$(echo "$IMG" | tr '/:' '__').tar.gz"
  done
  # CVAT: 저장소의 docker-compose 가 쓰는 이미지 전체
  (cd "$B/src/cvat" && CVAT_VERSION="$CVAT_TAG" docker compose pull && \
   docker compose config --images | sort -u > ../../docker/cvat_images.txt)
  while read -r IMG; do docker save "$IMG" | gzip > "$B/docker/$(echo "$IMG" | tr '/:' '__').tar.gz"; done < "$B/docker/cvat_images.txt"
fi

echo "== 5) 이 저장소(코드) 사본 + SHA-256 목록 =="
git archive --format=tar.gz -o "$B/src/pandok-mlops.tar.gz" HEAD 2>/dev/null || \
  tar --exclude="./$B" -czf "$B/src/pandok-mlops.tar.gz" .
python offline/manifest.py make "$B"
echo "완료: $B/ (반입 신청 시 $B/MANIFEST.sha256 를 함께 제출)"
du -sh "$B"
