# 판독영상 기반 객체탐지 MLOps 파이프라인 (KSIS-MIFS 연동장비 추가 제안 코드)

판독관이 그림판으로 표기한 판독영상과 원본영상을 짝지어 **라벨을 자동 복원**하고,
그 라벨로 객체탐지 모델을 학습해 **새 영상의 사전 탐지 후보**를 판독 도구에 제공하는 파이프라인이다.
**완전 폐쇄망 운용을 전제로** 모든 모델·패키지·컨테이너를 반입해 로컬에서만 실행한다.

> 상태 표시: ✅ 이 패키지의 시연 영상으로 실제 실행해 검증함 / 🔶 코드 작성 완료, GPU·가중치가 있는 환경에서 첫 실행 확인 필요

---

## 1. 폴더 구조와 PPT 대응

| PPT 단계 | 코드 | 모델·도구 (라이선스) | 상태 |
|---|---|---|---|
| ① 위치 찾기 | `pandok/extract/align.py` | OpenCV SIFT + RANSAC (Apache 2.0) | ✅ |
| ② 원본 맞추기 · ③ 빼기 | `pandok/extract/align.py`, `mask.py` | OpenCV | ✅ |
| ④ 나누기 · 연결 | `pandok/extract/classify.py`, `link.py` | OpenCV | ✅ |
| ⑤ 되돌리기 · 분기 | `pandok/extract/pipeline.py`, `scripts/run_extract.py` | — | ✅ |
| 박스 보정 / 묶음 분할 | `pandok/refine/sam2_refine.py` | SAM 2.1 (Apache 2.0) | 🔶 |
| 주기 글자 인식 | `pandok/ocr/paddle_ocr.py` | PP-OCRv5 한국어 (Apache 2.0) | 🔶 |
| 주기 정규화 | `pandok/normalize/qwen_vl.py` | Qwen3-VL-8B-Instruct (Apache 2.0) via vLLM / 규칙 기반 대체 | 규칙 ✅ · VLM 🔶 |
| 학습 데이터 변환 | `pandok/dataset/build.py` | COCO(RF-DETR) · DOTA(MMRotate), 타일링 | ✅ |
| 탐지 학습 (수평) | `pandok/detect/train_rfdetr.py` | RF-DETR Medium/Large (Apache 2.0) | 🔶 |
| 탐지 학습 (회전) | `pandok/detect/mmrotate_config.py` | MMRotate RTMDet-R (Apache 2.0) | 🔶 |
| 사전 탐지 (대형 영상) | `pandok/detect/predict_tiled.py` | RF-DETR + 타일 NMS | 🔶 |
| 성능 게이트 | `pandok/detect/evaluate_gate.py` | pycocotools | 🔶 |
| 검수 | `mlops/cvat/to_cvat.py`, `from_cvat.py` | CVAT (MIT) | 변환 ✅ |
| 데이터 버전 | `dvc.yaml` | DVC (Apache 2.0) | 🔶 |
| 실험·모델 관리 | `train_rfdetr.py --mlflow`, `mlops/start_mlflow.sh` | MLflow (Apache 2.0) | 🔶 |
| 재학습 자동화 | `mlops/airflow/dags/pandok_retrain.py` | Airflow (Apache 2.0) | 🔶 |
| 서빙 | `pandok/detect/export_onnx.py`, `mlops/triton/` | Triton (BSD-3) | 🔶 |
| **폐쇄망 반입** | `offline/` | — | 🔶 |

**사용하지 않는 모델(라이선스):** SAM 3·DINOv3(군사 용도 금지), YOLO26(AGPL — 상용 라이선스 구매 시에만),
RF-DETR XL·2XL(플랫폼 라이선스), SuperPoint(비상업). 공개 데이터셋(DOTA 등)으로 사전학습할 경우 데이터 라이선스도 확인할 것.

---

## 2. 바로 해보기 (GPU·인터넷 불필요, ✅ 검증됨)

```bash
pip install -r requirements/core.txt          # 폐쇄망이면 offline/install_offline.sh 의 core 환경 사용
python tests/test_extract_demo.py             # 시연 영상 쌍 역추출 → 정답과 비교 (박스 IoU 0.96~0.98)

# 전체 흐름 시연: 역추출 → (시연용) 주기 채움·검수 흉내 → 규칙 정규화 → 학습 데이터 생성
python scripts/run_extract.py --pairs demo/pairs.csv --out /tmp/ext
python scripts/demo_fill_text_from_gt.py --labels /tmp/ext/demo_0001/labels.json --gt demo/gt.json --simulate-review
python scripts/run_ocr_normalize.py --extracted /tmp/ext --skip-ocr --normalizer rule
python -m pandok.dataset.build --extracted /tmp/ext --pairs demo/pairs.csv --out /tmp/ds
```
`/tmp/ext/demo_0001/` 의 `dbg_*.jpg` 로 단계별 결과(맞춘 원본, 표기 마스크, 분류, 복원 박스)를 볼 수 있다.
시연 영상은 공개 DOTA 샘플(MMRotate 저장소 데모 영상)에 판독 표기를 합성한 것이다(`demo/make_pandok.py`).
`demo_fill_text_from_gt.py` 는 OCR·사람 검수 대신 정답을 채우는 **시연 전용** 스크립트다.

---

## 3. 완전 폐쇄망 반입·설치

모든 코드는 **로컬 경로에서만 모델을 읽고**, 자동 다운로드를 막는다(`pandok/offline.py`).
가중치가 없으면 어떤 파일을 반입해야 하는지 알려주고 바로 멈춘다.

### 3-0. 가중치만 빠르게: GitHub 릴리스
가중치는 저장소 릴리스 `weights-v1` 에 조각으로 올라가 있다(Actions 워크플로 `weights-release` 가 생성).
```bash
gh release download weights-v1 -R SongJae/msis -D weights_release
python pandok-mlops/offline/assemble_weights.py --assets weights_release --out bundle/models
```

### 3-1. 인터넷 PC (폐쇄망 서버와 같은 OS·파이썬·CUDA, 같은 베이스 컨테이너 권장)
```bash
bash offline/download_online.sh      # → bundle/ (휠, 가중치, 소스, 도커 이미지, MANIFEST.sha256)
```
모든 모델 가중치의 출처·파일·크기·라이선스·반입 위치는 **`offline/MODEL_WEIGHTS.md`** (사람용)와
`offline/weights_manifest.yaml` (스크립트용)에 정리되어 있다. 요약:

| 모델 | 크기 | 비고 |
|---|---|---|
| Qwen3-VL-8B-Instruct | 약 17.5 GB | 필수 |
| SAM 2.1 Hiera-Large / Small | 898 MB / 184 MB | Large 필수, Small 은 CVAT 보조용 선택 |
| DINOv2-Small (RF-DETR 백본 참조) | 88 MB | 필수 |
| PP-OCRv5 한국어 인식 | 13 MB | 필수 |
| RF-DETR Medium / Large | 받은 뒤 확인 | Medium 필수 |
| RTMDet-R L(DOTA) + CSPNeXt-L 백본 | 받은 뒤 확인 | 필수 |
| 파이썬 휠 · 도커 이미지(vLLM, Triton, MLflow, CVAT) | 수~수십 GB | |

`offline/fetch_weights.py` 가 가중치를 받으면서 커밋 해시를 고정하고, 파일별 SHA-256 을 공급처 해시와 대조해
`bundle/models/weights_lock.json` 을 만든다.

> 주의 ① MMRotate 기본 설정의 백본 `init_cfg` 는 **인터넷 URL**을 가리킨다. `mmrotate_config.py` 가 로컬 파일로 바꿔 쓴다.
> 주의 ② RF-DETR·transformers 계열은 처음 실행 때 보조 파일을 받기도 한다. `fetch_weights.py` 를 `HF_HOME=bundle/models/hf_cache` 로 실행해 그 캐시까지 함께 반입한다.
> 주의 ③ 도커 이미지 태그(`latest`)는 받은 뒤 실제 버전으로 고정해 반입 문서에 적는다.

### 3-2. 반입 신청
`offline/MODEL_WEIGHTS.md`, `bundle/models/weights_lock.json`(가중치별 커밋·SHA-256), `bundle/MANIFEST.sha256`(번들 전체 파일 SHA-256)을 보안 반입 문서에 첨부한다.

### 3-3. 폐쇄망 서버
```bash
BUNDLE=/media/usb/bundle bash offline/install_offline.sh   # 무결성 검증 → 모델 복사 → 가상환경 → docker load
source /etc/profile.d/pandok.sh                            # PANDOK_MODEL_ROOT, HF_HOME, 오프라인 플래그
```
가상환경은 충돌을 피하려고 나눈다: `core`(역추출·데이터) · `torch`(SAM 2, RF-DETR) · `ocr`(Paddle) · `mmrotate`(구버전 torch) · `mlops`.
Qwen3-VL(vLLM)·Triton·MLflow·CVAT 는 컨테이너로 띄운다.

---

## 4. 운용 흐름 (실데이터)

```bash
# 0) 데이터 준비: data/pairs.csv (pair_id, orig_image, pandok_image, region, date)
dvc init && dvc remote add -d nas /mnt/nas/pandok-dvc && dvc add data/raw

# 1) 역추출 (CPU)
python scripts/run_extract.py --pairs data/pairs.csv --out data/extracted       # summary.csv 에 auto/review/reject

# 2) (선택) SAM 2 박스 보정 — torch 환경
python -m pandok.refine.sam2_refine data/extracted/<pair_id>/labels.json

# 3) 주기 OCR + 정규화 — ocr 환경 + vLLM 서버
bash mlops/serve_vllm.sh &
python scripts/run_ocr_normalize.py --extracted data/extracted

# 4) 검수 — CVAT
python mlops/cvat/to_cvat.py --extracted data/extracted --out data/cvat_inbox      # CVAT에 올림
python mlops/cvat/from_cvat.py --extracted data/extracted --export-dir data/cvat_exports

# 5) 데이터셋 (DVC로 버전 기록)
dvc repro build_dataset && git add dvc.lock && git commit -m "dataset v1"

# 6) 학습 — torch 환경 + MLflow
bash mlops/start_mlflow.sh &
python -m pandok.detect.train_rfdetr --dataset data/dataset/rfdetr --data-version $(git rev-parse --short HEAD) --mlflow http://localhost:5000
#    회전 박스: mmrotate 환경
python -m pandok.detect.mmrotate_config --mmrotate /opt/mmrotate --dataset data/dataset/dota --out runs/mmrotate/cfg.py
python /opt/mmrotate/tools/train.py runs/mmrotate/cfg.py --work-dir runs/mmrotate

# 7) 성능 게이트 → 배포
python -m pandok.detect.evaluate_gate --dataset data/dataset/rfdetr --candidate runs/rfdetr/checkpoint_best_total.pth --champion /opt/pandok/serving/current.pth --priority bus
python -m pandok.detect.export_onnx --weights runs/rfdetr/checkpoint_best_total.pth --triton-repo mlops/triton/model_repository --version 2
bash mlops/start_triton.sh

# 8) 사전 탐지 (판독 도구 연동)
python -m pandok.detect.predict_tiled --weights /opt/pandok/serving/current.pth --image new_scene.tif --out candidates.json
```
6~7단계는 `mlops/airflow/dags/pandok_retrain.py` 로 매주 자동 실행되고, 운영 반영 직전에 **사람 승인** 단계가 있다.

---

## 5. 첫 실행 때 확인할 것 (🔶 항목)

- **RF-DETR 가중치 파일명**: `fetch_weights.py` 가 받은 실제 파일명으로 `configs/pipeline.yaml` 의 `models.rfdetr_pretrain` 을 맞춘다.
- **RF-DETR 체크포인트 이름**: 학습 출력 폴더의 `checkpoint_best*.pth` 를 패턴으로 찾는다. 버전에 따라 다르면 DAG·명령의 경로를 고친다.
- **Triton 입출력 이름·해상도**: `export_onnx.py` 가 출력하는 텐서 이름/모양으로 `config.pbtxt`·`client_example.py` 를 맞춘다.
- **PaddleOCR 결과 형식**: 3.x 기준(`rec_text`, `rec_score`). 다른 버전이면 `KoreanOCR._parse` 를 맞춘다.
- **MMRotate 설정 파일명**: `mmrotate_config.py` 가 `configs/rotated_rtmdet/` 에서 L·3x·DOTA 설정을 찾는다. 못 찾으면 `--mmrotate` 경로와 태그를 확인한다.
- **역추출 임계값**: `configs/pipeline.yaml` 의 값은 시연 영상 기준이다. 실제 판독영상 표본 50~100쌍으로 1단계에서 재조정한다(표기 색·선 두께·캡처 배율이 다를 수 있음).
- **분류표**: `configs/classes.yaml` 을 사업의 표준 판독 분류체계로 교체하고, 묶음 박스 정책(`group_policy`)을 정한다.
