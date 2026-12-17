# MMRotate 1.x 실행 환경 (torch 2.0.1 + CUDA 11.7, Python 3.10)
# 폐쇄망 서버 파이썬(3.12)용 torch 2.0.1 휠이 없어서 컨테이너로 반입한다. 최신 드라이버(CUDA 13.x)에서도 동작.
#   docker run --gpus all --rm -v $PWD:/work -v $PANDOK_MODEL_ROOT:/opt/pandok/models -w /work pandok/mmrotate:1.0.0rc1 \
#     python -m pandok.detect.mmrotate_config ...
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 DEBIAN_FRONTEND=noninteractive
# mmcv/mmengine 이 끌어오는 opencv-python 이 libGL 을 요구함
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install "numpy<2" opencv-python-headless pyyaml pillow "mmengine==0.10.4" \
 && pip install "mmcv==2.0.1" -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html \
 && pip install "mmdet==3.0.0" \
 && pip install "https://github.com/open-mmlab/mmrotate/archive/refs/tags/v1.0.0rc1.tar.gz" \
 && python -c "import mmcv, mmdet, mmrotate; from mmcv.ops import nms_rotated; print(mmcv.__version__, mmdet.__version__, mmrotate.__version__)"
WORKDIR /work
