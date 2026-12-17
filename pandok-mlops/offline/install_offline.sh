#!/usr/bin/env bash
# ============================================================================
# [폐쇄망 서버에서 실행] 반입 번들 설치 — 인터넷 연결 없이 설치·실행
#   BUNDLE=/media/usb/bundle bash offline/install_offline.sh
#   관리자 권한이 없으면 경로를 홈 폴더로:
#   BUNDLE=~/bundle PANDOK_MODEL_ROOT=~/pandok/models VENV_ROOT=~/pandok/venvs bash offline/install_offline.sh
#
#   BUNDLE 폴더 구성: models/ (가중치) · wheels/{core,torch,ocr,mlops}/ · docker/*.tar.gz · src/{mmrotate,cvat}/
#   (GitHub 브랜치 zip 으로 받은 경우 offline/BUNDLE.md 대로 assemble_weights.py 로 만든 폴더)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
B=${BUNDLE:?반입 번들 경로를 BUNDLE 로 지정하세요}
MODEL_ROOT=${PANDOK_MODEL_ROOT:-/opt/pandok/models}
VENV_ROOT=${VENV_ROOT:-/opt/pandok/venvs}
PY=${PYTHON:-python3}   # 대상: Python 3.12

echo "== 0) 무결성 확인 =="
if [ -f "$B/MANIFEST.sha256" ]; then
  $PY offline/manifest.py verify "$B"
else
  echo "MANIFEST.sha256 없음 → 건너뜀 (브랜치 zip 으로 받았다면 assemble_weights.py 가 이미 SHA-256 을 검증함)"
fi

echo "== 1) 모델 가중치 → $MODEL_ROOT =="
mkdir -p "$MODEL_ROOT"
cp -rn "$B/models/." "$MODEL_ROOT/"
$PY offline/fetch_weights.py --verify "$MODEL_ROOT"   # weights_lock.json 과 대조

echo "== 2) 가상환경 (인덱스 없이 반입 휠만 사용) =="
mk() {  # $1 = 환경 이름, $2 = 휠 폴더, $3 = requirements
  $PY -m venv "$VENV_ROOT/$1"
  "$VENV_ROOT/$1/bin/pip" install -q --no-index --find-links "$B/wheels/$2" -U pip setuptools wheel || true
  "$VENV_ROOT/$1/bin/pip" install --no-index --find-links "$B/wheels/$2" -r "$3"
}
mk core core requirements/core.txt
mk torch torch requirements/torch.txt
"$VENV_ROOT/torch/bin/pip" install --no-index --find-links "$B/wheels/torch" sam2
mk ocr ocr requirements/ocr.txt
# MMRotate 는 torch 2.0.1 이 필요한데 Python 3.12 용 휠이 없어 도커 이미지(pandok/mmrotate:1.0.0rc1)로 반입
$PY -m venv "$VENV_ROOT/mlops"
"$VENV_ROOT/mlops/bin/pip" install --no-index --find-links "$B/wheels/mlops" apache-airflow==2.10.5 mlflow "tritonclient[http]" cvat-sdk

echo "== 3) 도커 이미지 =="
for f in "$B"/docker/*.tar.gz; do echo "load $f"; docker load -i "$f"; done
docker images --format '{{.Repository}}:{{.Tag}}' | grep -E "vllm|tritonserver|mlflow|cvat|mmrotate" || true

echo "== 4) 환경변수 =="
ENVF=/etc/profile.d/pandok.sh
[ -w /etc/profile.d ] || ENVF="$HOME/.pandok_env"   # 관리자 권한이 없으면 홈 폴더에
cat > "$ENVF" <<EOF
export PANDOK_MODEL_ROOT=$MODEL_ROOT
export HF_HOME=$MODEL_ROOT/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
EOF
echo "설치 완료. 새 셸에서 'source $ENVF' 후 사용하세요."
echo "점검: $VENV_ROOT/core/bin/python tests/test_extract_demo.py"
