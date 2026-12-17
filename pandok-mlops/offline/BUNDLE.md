# 폐쇄망 반입 번들 받기 (브라우저 zip)

대상 서버: x86_64 · Python 3.12 · NVIDIA 드라이버 CUDA 13.x · docker 사용 가능

| 구성품 | 브랜치 | 복원 위치 (bundle/ 기준) | 내용 |
|---|---|---|---|
| 가중치 | `weights-01` … `weights-12` | `models/` | 9개 모델 (MODEL_WEIGHTS.md) |
| 휠 core | `bundle-wheels-core-NN` | `wheels/core/` | 역추출·데이터셋·DVC |
| 휠 torch | `bundle-wheels-torch-NN` | `wheels/torch/` | torch(cu128)·SAM 2·RF-DETR·ONNX |
| 휠 ocr | `bundle-wheels-ocr-NN` | `wheels/ocr/` | PaddlePaddle GPU(cu126)·PaddleOCR |
| 휠 mlops | `bundle-wheels-mlops-NN` | `wheels/mlops/` | Airflow 2.10.5·MLflow·Triton·CVAT 클라이언트 |
| 소스 | `bundle-src-NN` | `src/` | MMRotate v1.0.0rc1 설정, CVAT v2.20.0 docker-compose |
| 도커 vLLM | `bundle-docker-vllm-NN` | `docker/vllm.tar.gz` | Qwen3-VL 서빙 |
| 도커 Triton | `bundle-docker-triton-NN` | `docker/triton.tar.gz` | 탐지 모델 서빙 (24.08) |
| 도커 MLflow | `bundle-docker-mlflow-NN` | `docker/mlflow.tar.gz` | 실험 관리 |
| 도커 CVAT | `bundle-docker-cvat-NN` | `docker/cvat.tar.gz` | 라벨 검수 (compose 이미지 전체) |
| 도커 MMRotate | `bundle-docker-mmrotate-NN` | `docker/mmrotate.tar.gz` | torch 2.0.1 + MMRotate 학습 환경 |

브랜치 하나 = zip 하나. 링크 형식: `https://github.com/SongJae/MSIS/archive/refs/heads/<브랜치>.zip`
전체 링크 목록은 [BUNDLE_LINKS.md](BUNDLE_LINKS.md).

## 순서
1. 모든 zip 을 한 폴더(예: `dl/`)에 풉니다 → `dl/MSIS-weights-01`, `dl/MSIS-bundle-wheels-core-01` …
2. 합치기 + SHA-256 검증 (인터넷 PC 또는 폐쇄망 어디서나, 표준 라이브러리만 사용):
```bash
python pandok-mlops/offline/assemble_weights.py --assets dl/MSIS-weights-*  --out bundle/models
python pandok-mlops/offline/assemble_weights.py --assets dl/MSIS-bundle-*   --out bundle --lock 'bundle_lock_*.json'
python pandok-mlops/offline/manifest.py make bundle          # 반입 신청용 bundle/MANIFEST.sha256
```
3. `bundle/` 을 반입한 뒤 폐쇄망에서 설치:
```bash
BUNDLE=/경로/bundle bash pandok-mlops/offline/install_offline.sh
# 관리자 권한이 없으면: BUNDLE=~/bundle PANDOK_MODEL_ROOT=~/pandok/models VENV_ROOT=~/pandok/venvs bash ...
```
zip 을 다 풀고 나면 `dl/` 은 지워도 됩니다(합친 뒤 bundle 만 반입).
