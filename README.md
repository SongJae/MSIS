# MSIS

## pandok-mlops — 판독영상 기반 객체탐지 MLOps 파이프라인
KSIS-MIFS 연동장비 추가 제안용 코드. 판독관이 그림판으로 표기한 판독영상과 원본영상에서 라벨을 자동 복원하고,
객체탐지 모델 학습·사전 탐지·재학습 루프를 완전 폐쇄망에서 운용한다.

- 코드·사용법: [`pandok-mlops/README.md`](pandok-mlops/README.md)
- 모델 가중치 목록·반입 절차: [`pandok-mlops/offline/MODEL_WEIGHTS.md`](pandok-mlops/offline/MODEL_WEIGHTS.md)
- 모델 가중치·코드 zip: 릴리스 **weights-zip-v1** — 브라우저에서 파일을 눌러 받으면 됩니다
  - `pandok-weights-01-of-12.zip` … `12-of-12.zip` (각 약 1.8 GB, 전체 19.8 GB), `pandok-mlops-code.zip`
  - 12개를 모두 같은 폴더에 푼 뒤 합치기 + SHA-256 검증:

```bash
python weights_zip/weights-01/assemble_weights.py --assets weights_zip/weights-* --out bundle/models
```
