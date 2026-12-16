"""Airflow DAG — 주기적 재학습 루프 (폐쇄망 내부 Airflow).

CVAT 검수본 가져오기 → 데이터셋 재생성(DVC) → 학습(MLflow 기록) → 성능 게이트 → (사람 승인) → Triton 배포

환경변수
  PANDOK_HOME       이 저장소 경로
  PANDOK_PY         학습 환경 파이썬 (예: /opt/conda/envs/pandok-torch/bin/python)
  MLFLOW_URI        http://mlflow.local:5000
  TRITON_REPO       Triton 모델 저장소 경로 (Triton 컨테이너에 마운트된 경로)
  CVAT_URL / CVAT_USER / CVAT_PASS  (Airflow Connection/Variable 사용 권장)
"""
import os
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator

HOME = os.environ.get("PANDOK_HOME", "/opt/pandok-mlops")
PY = os.environ.get("PANDOK_PY", "python")
MLFLOW = os.environ.get("MLFLOW_URI", "http://mlflow.local:5000")
TRITON = os.environ.get("TRITON_REPO", "/opt/triton/model_repository")

with DAG(
    dag_id="pandok_retrain",
    start_date=datetime(2027, 1, 1),
    schedule="0 2 * * 1",          # 매주 월요일 02:00 (판독 수정 이력 누적분 반영)
    catchup=False,
    tags=["pandok", "mlops"],
) as dag:
    pull_reviews = BashOperator(
        task_id="pull_cvat_reviews",
        bash_command=f"cd {HOME} && {PY} mlops/cvat/from_cvat.py --extracted data/extracted --export-dir data/cvat_exports",
    )
    rebuild = BashOperator(
        task_id="dvc_repro",
        bash_command=f"cd {HOME} && dvc repro build_dataset && git add dvc.lock && "
                     f"git commit -m 'dataset {{{{ ds }}}}' || true",
    )
    train = BashOperator(
        task_id="train_rfdetr",
        bash_command=f"cd {HOME} && {PY} -m pandok.detect.train_rfdetr --dataset data/dataset/rfdetr "
                     f"--out runs/rfdetr_{{{{ ds_nodash }}}} --data-version $(git rev-parse --short HEAD) --mlflow {MLFLOW}",
    )
    gate = BashOperator(
        task_id="performance_gate",  # 종료코드 1 이면 실패 → 배포 단계로 넘어가지 않음
        bash_command=f"cd {HOME} && {PY} -m pandok.detect.evaluate_gate --dataset data/dataset/rfdetr "
                     f"--candidate $(ls runs/rfdetr_{{{{ ds_nodash }}}}/checkpoint_best*.pth | head -1) "
                     f"--champion /opt/pandok/serving/current.pth --priority bus vehicle "
                     f"--out runs/rfdetr_{{{{ ds_nodash }}}}/gate.json",
    )
    # 운영 반영은 사람이 승인: Airflow UI에서 이 태스크를 'Mark Success' 하면 배포 진행
    approve = EmptyOperator(task_id="human_approval")
    deploy = BashOperator(
        task_id="deploy_triton",
        bash_command=f"cd {HOME} && V=$(( $(ls {TRITON}/rfdetr | grep -E '^[0-9]+$' | sort -n | tail -1) + 1 )) && "
                     f"{PY} -m pandok.detect.export_onnx --weights $(ls runs/rfdetr_{{{{ ds_nodash }}}}/checkpoint_best*.pth | head -1) "
                     f"--triton-repo {TRITON} --version $V && "
                     f"cp $(ls runs/rfdetr_{{{{ ds_nodash }}}}/checkpoint_best*.pth | head -1) /opt/pandok/serving/current.pth",
    )
    pull_reviews >> rebuild >> train >> gate >> approve >> deploy
