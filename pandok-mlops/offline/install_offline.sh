#!/usr/bin/env bash
# ============================================================================
# [폐쇄망 서버에서 실행] 반입 번들 설치 — 인터넷 연결 없이 설치·실행
#   BUNDLE=/media/usb/bundle bash offline/install_offline.sh
# ============================================================================
set -euo pipefail
B=${BUNDLE:?반입 번들 경로를 BUNDLE 로 지정하세요}
MODEL_ROOT=${PANDOK_MODEL_ROOT:-/opt/pandok/models}
VENV_ROOT=${VENV_ROOT:-/opt/pandok/venvs}

echo "== 0) 무결성 확인 =="
python3 "$(dirname "$0")/manifest.py" verify "$B"

echo "== 1) 모델 가중치 → $MODEL_ROOT =="
mkdir -p "$MODEL_ROOT"
cp -rn "$B/models/." "$MODEL_ROOT/"
python3 "$(dirname "$0")/fetch_weights.py" --verify "$MODEL_ROOT"   # weights_lock.json 과 대조

echo "== 2) 가상환경 (인덱스 없이 반입 휠만 사용) =="
mk() {  # $1 = 환경 이름, $2 = 휠 폴더, $3 = requirements
  python3 -m venv "$VENV_ROOT/$1"
  "$VENV_ROOT/$1/bin/pip" install --no-index --find-links "$B/wheels/$2" -r "$3"
}
mk core core requirements/core.txt
mk torch torch requirements/torch.txt
"$VENV_ROOT/torch/bin/pip" install --no-index --find-links "$B/wheels/torch" sam2
mk ocr ocr requirements/ocr.txt
# MMRotate 는 구버전 torch 조합이라 별도 환경
python3 -m venv "$VENV_ROOT/mmrotate"
"$VENV_ROOT/mmrotate/bin/pip" install --no-index --find-links "$B/wheels/mmrotate" torch torchvision
"$VENV_ROOT/mmrotate/bin/pip" install --no-index --find-links "$B/wheels/mmrotate" -r requirements/mmrotate.txt mmrotate
mk mlops mlops requirements/mlops.txt

echo "== 3) 도커 이미지 =="
for f in "$B"/docker/*.tar.gz; do gunzip -c "$f" | docker load; done

echo "== 4) 환경변수 =="
cat > /etc/profile.d/pandok.sh <<EOF
export PANDOK_MODEL_ROOT=$MODEL_ROOT
export HF_HOME=$MODEL_ROOT/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
EOF
echo "설치 완료. 새 셸에서 'source /etc/profile.d/pandok.sh' 후 사용하세요."
echo "점검: $VENV_ROOT/core/bin/python tests/test_extract_demo.py"
