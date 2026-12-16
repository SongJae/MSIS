"""폐쇄망 실행 보장: 모든 라이브러리의 자동 다운로드를 끄고, 모델 경로를 로컬에서만 찾는다.

모델을 쓰는 모듈은 import 직후 `enforce_offline()`을 호출한다.
경로가 없으면 '어떤 파일을 반입해야 하는지'를 알려주고 즉시 실패한다(조용히 인터넷을 찾지 않음).
"""
import os
from pathlib import Path

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",            # huggingface_hub
    "TRANSFORMERS_OFFLINE": "1",      # transformers (vLLM, SAM2 from_pretrained 등)
    "HF_DATASETS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
    "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING": "false",
    "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",  # PaddleX 모델 소스 연결 확인 끄기
    "YOLO_OFFLINE": "1",
    "WANDB_MODE": "disabled",
}


def enforce_offline() -> None:
    for k, v in _OFFLINE_ENV.items():
        os.environ.setdefault(k, v)


def model_path(cfg: dict, rel: str) -> Path:
    root = Path(os.environ.get("PANDOK_MODEL_ROOT", cfg["models"]["root"]))
    p = (root / rel).resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"[폐쇄망] 모델 파일이 없습니다: {p}\n"
            f"  → 인터넷 PC에서 offline/download_online.sh 로 받은 번들을 반입해 {root} 에 풀어주세요.\n"
            f"  → 경로는 configs/pipeline.yaml 의 models 항목 또는 PANDOK_MODEL_ROOT 환경변수로 바꿀 수 있습니다."
        )
    return p


enforce_offline()
