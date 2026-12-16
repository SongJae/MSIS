# MSIS

## pandok-mlops — 판독영상 기반 객체탐지 MLOps 파이프라인
KSIS-MIFS 연동장비 추가 제안용 코드. 판독관이 그림판으로 표기한 판독영상과 원본영상에서 라벨을 자동 복원하고,
객체탐지 모델 학습·사전 탐지·재학습 루프를 완전 폐쇄망에서 운용한다.

- 코드·사용법: [`pandok-mlops/README.md`](pandok-mlops/README.md)
- 모델 가중치 목록·반입 절차: [`pandok-mlops/offline/MODEL_WEIGHTS.md`](pandok-mlops/offline/MODEL_WEIGHTS.md)
- 모델 가중치 파일: 두 가지 경로로 올라가 있음 (같은 파일, 같은 SHA-256)
  - **git 브랜치 `weights-01` … `weights-12`** — 90 MiB 조각. `github.com` 주소만 쓰므로 회사 프록시가 릴리스 다운로드 주소를 막아도 받을 수 있음
  - 릴리스 **weights-v1** — 2GB 초과 파일만 조각

> 코드만 받을 때는 가중치 브랜치(약 20GB)까지 받지 않도록 **`--single-branch`** 를 꼭 붙이세요.

```bash
# 1) 코드
git clone --single-branch https://github.com/SongJae/MSIS.git
cd MSIS
# 2) 가중치 (git 만 사용, 끊기면 다시 실행하면 이어 받음) → 합치기 + SHA-256 검증
python pandok-mlops/offline/download_weights_git.py --out weights_git --assemble bundle/models
```
