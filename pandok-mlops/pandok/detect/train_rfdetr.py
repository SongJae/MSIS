"""수평 박스 탐지 — RF-DETR Medium/Large (Apache 2.0) 미세조정 + MLflow 기록.
※ XL·2XL 크기는 플랫폼 라이선스(PML)라 사용하지 않음.

폐쇄망: 사전학습 가중치를 models.rfdetr_pretrain 경로에서 읽는다(자동 다운로드 차단).

    python -m pandok.detect.train_rfdetr --dataset data/dataset/rfdetr --size medium --epochs 100 \
        --data-version $(git rev-parse --short HEAD) --mlflow http://mlflow.local:5000
"""
import argparse
import json
from pathlib import Path

from ..config import load_config
from ..offline import enforce_offline, model_path

enforce_offline()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="train/valid/test 폴더를 가진 COCO 데이터셋")
    ap.add_argument("--size", choices=["medium", "large"], default="medium")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="runs/rfdetr")
    ap.add_argument("--data-version", default="unknown", help="DVC/git 데이터 버전(재현용)")
    ap.add_argument("--mlflow", default=None, help="MLflow 추적 서버 URI (폐쇄망 내부)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    from rfdetr import RFDETRLarge, RFDETRMedium

    Model = {"medium": RFDETRMedium, "large": RFDETRLarge}[a.size]
    pre = cfg["models"]["rfdetr_pretrain"]
    if a.size == "large":
        pre = pre.replace("medium", "large")
    model = Model(pretrain_weights=str(model_path(cfg, pre)))

    params = {"size": a.size, "epochs": a.epochs, "batch_size": a.batch_size, "grad_accum": a.grad_accum,
              "lr": a.lr, "dataset": a.dataset, "data_version": a.data_version}
    run = None
    if a.mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow)
        mlflow.set_experiment("pandok-detect-rfdetr")
        run = mlflow.start_run()
        mlflow.log_params(params)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.train(dataset_dir=a.dataset, epochs=a.epochs, batch_size=a.batch_size,
                grad_accum_steps=a.grad_accum, lr=a.lr, output_dir=a.out)

    if run is not None:
        import mlflow
        # RF-DETR 출력 폴더의 지표 파일·체크포인트를 그대로 기록(파일명은 버전에 따라 다를 수 있어 패턴으로 수집)
        for f in Path(a.out).glob("*.json"):
            try:
                d = json.load(open(f))
                if isinstance(d, dict):
                    flat = {k: v for k, v in d.items() if isinstance(v, (int, float))}
                    if flat:
                        mlflow.log_metrics(flat)
            except Exception:
                pass
            mlflow.log_artifact(str(f))
        best = sorted(Path(a.out).glob("checkpoint_best*.pth")) or sorted(Path(a.out).glob("*.pth"))
        if best:
            mlflow.log_artifact(str(best[0]), artifact_path="weights")
        mlflow.end_run()
    print("학습 완료:", a.out)


if __name__ == "__main__":
    main()
