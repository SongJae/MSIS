# 모델 가중치 반입 목록 (완전 폐쇄망)

이 파이프라인이 쓰는 **모든 모델 가중치**의 출처·파일·크기·라이선스·반입 위치입니다.
보안 반입 신청서에는 이 문서와 함께, 인터넷 PC에서 받은 뒤 자동 생성되는
`bundle/models/weights_lock.json`(파일별 SHA-256·커밋 해시)과 `bundle/MANIFEST.sha256` 을 첨부하세요.

- 크기는 공급처(Hugging Face 등)에 표시된 값으로, 2026-12-16에 확인했습니다.
- RF-DETR·MMRotate 크기는 2026-12-16 실제로 받아 확인한 값입니다. 모든 파일의 정확한 크기·SHA-256 은 `weights_lock.json` 에 있습니다.
- 반입 위치는 `PANDOK_MODEL_ROOT`(기본 `/opt/pandok/models`) 기준입니다.

## 1. 반입 목록

| # | 모델 | 용도 | 출처 | 파일 | 크기 | 라이선스 | 반입 위치 | 필수 |
|---|---|---|---|---|---|---|---|---|
| 1 | SAM 2.1 Hiera-Large | 박스 보정·묶음 분할 | HF `facebook/sam2.1-hiera-large` | `sam2.1_hiera_large.pt`, `sam2.1_hiera_l.yaml` | 898.1 MB | Apache 2.0 | `sam2/` | ✔ |
| 2 | SAM 2.1 Hiera-Small | CVAT 검수 화면 클릭 보조 | HF `facebook/sam2.1-hiera-small` | `sam2.1_hiera_small.pt`, `sam2.1_hiera_s.yaml` | 184.4 MB | Apache 2.0 | `sam2-small/` | 선택 |
| 3 | PP-OCRv5 한국어 인식 | 주기 글자 인식 | HF `PaddlePaddle/korean_PP-OCRv5_mobile_rec` | `inference.pdiparams`, `inference.json`, `inference.yml`, `config.json` | 13.3 MB (+0.5 MB) | Apache 2.0 | `paddleocr/korean_PP-OCRv5_mobile_rec/` | ✔ |
| 4 | Qwen3-VL-8B-Instruct | 주기 정규화(VLM) | HF `Qwen/Qwen3-VL-8B-Instruct` | safetensors 4개 + 설정·토크나이저 10개 | 4.9 + 4.9 + 5.0 + 2.7 GB ≈ **17.5 GB** | Apache 2.0 | `qwen3-vl/Qwen3-VL-8B-Instruct/` | ✔ |
| 5 | DINOv2-Small | RF-DETR 백본 구성 참조 | HF `facebook/dinov2-small` | `config.json`, `model.safetensors`, `preprocessor_config.json` | 88.2 MB | Apache 2.0 | `hf_cache/` (HF 캐시 형식) | ✔ |
| 6 | RF-DETR Medium | 수평 박스 탐지 사전학습 | rfdetr 패키지 공식 배포 (rfdetr 1.13.2) | `rf-detr-medium.pth` | 405.0 MB | Apache 2.0 | `rfdetr/` | ✔ |
| 7 | RF-DETR Large | 수평 박스 탐지(대형) | rfdetr 패키지 공식 배포 (rfdetr 1.13.2) | `rf-detr-large-2026.pth` | 136.0 MB | Apache 2.0 | `rfdetr/` | 선택 |
| 8 | RTMDet-R L (DOTA, 3x) | 회전 박스 탐지 사전학습 | OpenMMLab (MMRotate `metafile.yml` 의 URL) | `rotated_rtmdet_l-3x-dota.pth` | 444.5 MB | Apache 2.0 ※ | `mmrotate/` | ✔ |
| 9 | CSPNeXt-L (ImageNet) | RTMDet-R 백본 초기화 | OpenMMLab (설정 파일 `init_cfg` 의 URL) | `cspnext-l_imagenet.pth` | 109.0 MB | Apache 2.0 | `mmrotate/` | ✔ |

※ RTMDet-R 가중치는 DOTA 데이터(학술 목적 조건)로 학습된 것입니다. 코드·가중치 라이선스와 별도로 사업 사용 가능 여부를 법무에 확인하세요.
필요 없다면 `load_from` 을 빼고 CSPNeXt 백본에서 바로 학습할 수 있습니다(정확도는 다소 낮아질 수 있음).

**필수 합계 약 19.5 GB**(Qwen3-VL 17.5 GB가 대부분), 선택 모델(SAM 2.1 Small, RF-DETR Large) 포함 **릴리스 전체 19.82 GB**(37개 파일).

## 1-1. 브라우저로 zip 받기 (권장 — 회사 프록시에서도 "Source code (zip)" 처럼 받아짐)

가중치를 90 MiB 조각으로 잘라 저장소 브랜치 `weights-01` … `weights-12` 에 넣어 두었습니다.
GitHub 에 로그인한 브라우저에서 아래 링크를 누르면 브랜치 전체가 zip 으로 받아집니다 (각 약 1.5 GB).

  - [weights-01.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-01.zip)
  - [weights-02.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-02.zip)
  - [weights-03.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-03.zip)
  - [weights-04.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-04.zip)
  - [weights-05.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-05.zip)
  - [weights-06.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-06.zip)
  - [weights-07.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-07.zip)
  - [weights-08.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-08.zip)
  - [weights-09.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-09.zip)
  - [weights-10.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-10.zip)
  - [weights-11.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-11.zip)
  - [weights-12.zip](https://github.com/SongJae/MSIS/archive/refs/heads/weights-12.zip)

1. 12개를 모두 같은 폴더(예: `weights_zip`)에 풉니다 → `MSIS-weights-01` … `MSIS-weights-12`
2. 합치기 + SHA-256 검증 (표준 라이브러리만 사용, 폐쇄망에서 실행해도 됨):
```bash
python weights_zip/MSIS-weights-01/assemble_weights.py --assets weights_zip/MSIS-weights-* --out /opt/pandok/models
```
Windows PowerShell: `python weights_zip\MSIS-weights-01\assemble_weights.py --assets (Get-ChildItem weights_zip -Directory).FullName --out D:\pandok\models`

> git 으로 받을 때는 코드 저장소를 `git clone --single-branch` 로 받아야 가중치 브랜치(약 20 GB)까지 받지 않습니다.

## 1-1b. 릴리스 `weights-zip-v1` (같은 내용을 zip 12개로, 릴리스 다운로드 주소가 열려 있을 때)

## 1-2. 원본 파일 릴리스에서 받기 (릴리스 `weights-v1`, gh CLI 사용)

모든 가중치가 이 저장소의 릴리스에 올라가 있습니다. 2GB를 넘는 파일(Qwen3-VL 샤드)은 `.part000`… 조각으로 나뉘어 있습니다.

```bash
gh auth login                                                  # 비공개 저장소라 로그인 필요
gh release download weights-v1 -R SongJae/MSIS -D weights_release
python offline/assemble_weights.py --assets weights_release --out /opt/pandok/models   # 조각 합치기 + SHA-256 검증
```
`assemble_weights.py` 는 표준 라이브러리만 쓰므로, 조각째로 반입해 폐쇄망에서 합쳐도 됩니다.

## 2. 가중치 외에 함께 반입해야 하는 것

| 항목 | 이유 |
|---|---|
| `sam2` 파이썬 패키지(소스에서 빌드한 휠) | SAM 2 설정 파일(`configs/sam2.1/*.yaml`)이 패키지 안에 있음 |
| MMRotate 저장소(`src/mmrotate`) | 기본 설정 파일을 상속해 학습 설정을 만듦 |
| `hf_cache/` 폴더 전체 | RF-DETR·transformers 가 실행 중 찾는 보조 파일 |
| vLLM 도커 이미지 | Qwen3-VL 서빙 |
| Triton 도커 이미지 | 학습한 탐지 모델 서빙 |
| CVAT 도커 이미지 일체 | 검수 화면 |

## 3. 받는 방법 (인터넷 PC)

### 방법 A — 이 저장소의 GitHub 릴리스에서 받기 (권장, 단일 창구)
가중치는 GitHub Actions 워크플로 `weights-release` 가 공급처에서 받아 해시를 대조한 뒤 릴리스 `weights-v1` 에 올려 둡니다.
2GB 가 넘는 파일(Qwen3-VL 샤드 등)은 `.part000`, `.part001` … 조각으로 나뉘어 있습니다.

```bash
gh auth login                                                   # 비공개 저장소라 로그인 필요
gh release download weights-v1 -R SongJae/MSIS -D weights_release   # 조각·weights_lock.json·SHA256SUMS.txt
python pandok-mlops/offline/assemble_weights.py --assets weights_release --out bundle/models
```
`assemble_weights.py` 는 조각을 합치고 원본 SHA-256 을 확인한 뒤 `sam2/`, `qwen3-vl/…` 같은 반입 위치 구조로 풀어 줍니다.
조각 상태 그대로 반입하고 폐쇄망에서 합쳐도 됩니다(표준 라이브러리만 사용).

### 방법 B — 공급처에서 직접 받기

```bash
bash offline/download_online.sh          # 패키지·가중치·소스·도커 일괄
# 또는 가중치만:
python offline/fetch_weights.py --bundle bundle --all
```
`fetch_weights.py` 가 하는 일:
1. **버전 고정**: Hugging Face 모델은 받는 순간의 커밋 해시를 기록합니다. 다음 반입 때 같은 커밋을 받을 수 있습니다.
2. **변조·손상 확인**: 받은 파일의 SHA-256 을 직접 계산하고, 공급처가 공개한 해시와 대조합니다(HF의 LFS SHA-256, OpenMMLab 파일명의 해시 앞 8자리).
3. **잠금 파일 생성**: 결과를 `models/weights_lock.json` 으로 남깁니다.

## 4. 폐쇄망에서 확인

```bash
python offline/fetch_weights.py --verify /opt/pandok/models   # 반입본이 잠금 파일과 같은지
```
코드는 모든 모델을 로컬 경로에서만 읽습니다(`pandok/offline.py` 가 `HF_HUB_OFFLINE=1` 등 자동 다운로드 차단).
파일이 없으면 어떤 파일을 반입해야 하는지 알려주고 바로 멈춥니다.

## 5. 반입하지 않는 모델 (라이선스 사유)

| 모델 | 사유 |
|---|---|
| SAM 3 | SAM License — 군사·전쟁 용도 금지 |
| DINOv3 (위성 백본 포함) | DINOv3 License — ITAR 대상·군사 관련 최종 용도 금지 |
| YOLO26 | AGPL-3.0 — 상용(Enterprise) 라이선스 구매 시에만 |
| RF-DETR XL / 2XL | Roboflow Platform Model License 1.0 |
| SuperPoint | 가중치 비상업 조건 |

## 6. 학습 후 생기는 자체 가중치

| 파일 | 생성 위치 | 관리 |
|---|---|---|
| RF-DETR 미세조정 체크포인트 | `runs/rfdetr*/checkpoint_best*.pth` | MLflow 아티팩트, 운영본은 `/opt/pandok/serving/current.pth` |
| ONNX 배포본 | `mlops/triton/model_repository/rfdetr/<버전>/model.onnx` | Triton 버전 폴더(직전 버전 유지) |
| RTMDet-R 미세조정 체크포인트 | `runs/mmrotate/best_*.pth` | MLflow 아티팩트 |
| PP-OCRv5 미세조정본(선택) | 사용자 지정 | `models.paddleocr_rec_dir` 를 교체 |

자체 학습 가중치는 사업 데이터로 만들어지므로 **반출 금지** 대상으로 관리하세요.
