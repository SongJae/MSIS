# MSIS

## pandok-mlops — 판독영상 기반 객체탐지 MLOps 파이프라인
KSIS-MIFS 연동장비 추가 제안용 코드. 판독관이 그림판으로 표기한 판독영상과 원본영상에서 라벨을 자동 복원하고,
객체탐지 모델 학습·사전 탐지·재학습 루프를 완전 폐쇄망에서 운용한다.

- 코드·사용법: [`pandok-mlops/README.md`](pandok-mlops/README.md)
- 모델 가중치 목록·반입 절차: [`pandok-mlops/offline/MODEL_WEIGHTS.md`](pandok-mlops/offline/MODEL_WEIGHTS.md)
- 모델 가중치: 아래 링크를 브라우저에서 누르면 "Source code (zip)" 과 같은 방식(`codeload.github.com`)으로 바로 받아집니다 (각 약 1.5 GB, 12개)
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
- 코드: 저장소 첫 화면 **Code → Download ZIP** (가중치 브랜치는 포함되지 않음)

12개 zip 을 모두 같은 폴더(예: `weights_zip`)에 풀면 `MSIS-weights-01` … `MSIS-weights-12` 폴더가 생깁니다. 합치기 + SHA-256 검증:
```bash
python weights_zip/MSIS-weights-01/assemble_weights.py --assets weights_zip/MSIS-weights-* --out bundle/models
```
