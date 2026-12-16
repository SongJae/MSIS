# MSIS

## pandok-mlops — 판독영상 기반 객체탐지 MLOps 파이프라인
KSIS-MIFS 연동장비 추가 제안용 코드. 판독관이 그림판으로 표기한 판독영상과 원본영상에서 라벨을 자동 복원하고,
객체탐지 모델 학습·사전 탐지·재학습 루프를 완전 폐쇄망에서 운용한다.

- 코드·사용법: [`pandok-mlops/README.md`](pandok-mlops/README.md)
- 모델 가중치 목록·반입 절차: [`pandok-mlops/offline/MODEL_WEIGHTS.md`](pandok-mlops/offline/MODEL_WEIGHTS.md)
- 모델 가중치 파일: 릴리스 **weights-v1** (Actions → `weights-release` 워크플로가 생성, 2GB 초과 파일은 조각)

```bash
gh release download weights-v1 -R SongJae/msis -D weights_release
python pandok-mlops/offline/assemble_weights.py --assets weights_release --out bundle/models
```
