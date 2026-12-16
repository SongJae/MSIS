"""회전 박스 탐지 — MMRotate RTMDet-R (Apache 2.0) 설정 파일 생성기.

MMRotate 저장소 안의 RTMDet-R 기본 설정을 찾아 상속하고, 우리 데이터셋·분류표·로컬 가중치로 덮어쓴 설정을 만든다.
폐쇄망 주의: 기본 설정의 backbone init_cfg 는 인터넷 URL을 가리키므로 반드시 로컬 파일로 바꾼다(아래에서 처리).

    python -m pandok.detect.mmrotate_config --mmrotate /opt/mmrotate --dataset data/dataset/dota \
        --out runs/mmrotate/pandok_rtmdet_r.py --epochs 36
    python /opt/mmrotate/tools/train.py runs/mmrotate/pandok_rtmdet_r.py --work-dir runs/mmrotate

MMRotate 1.x 는 mmcv 2.0.x / mmdet 3.0.x / 비교적 오래된 torch 를 요구하므로 별도 환경(컨테이너)을 권장한다.
"""
import argparse
from pathlib import Path

from ..config import load_config, load_taxonomy
from ..offline import model_path

TEMPLATE = """# 자동 생성 — pandok.detect.mmrotate_config
_base_ = '{base}'

classes = {classes}
metainfo = dict(classes=classes)
data_root = '{data_root}/'

model = dict(
    backbone=dict(init_cfg=dict(type='Pretrained', prefix='backbone.', checkpoint='{backbone_ckpt}')),
    bbox_head=dict(num_classes={n}),
)

train_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=metainfo,
    ann_file='train/annfiles/', data_prefix=dict(img_path='train/images/')))
val_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=metainfo,
    ann_file='val/annfiles/', data_prefix=dict(img_path='val/images/')))
test_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=metainfo,
    ann_file='test/annfiles/', data_prefix=dict(img_path='test/images/')))

train_cfg = dict(max_epochs={epochs})
load_from = '{ckpt}'          # DOTA 사전학습 가중치에서 미세조정 시작 (로컬 파일)
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=3, save_best='auto'))
"""


def find_base(mmrotate_root: Path) -> Path:
    cands = sorted((mmrotate_root / "configs").glob("rotated_rtmdet/*rtmdet*l*3x*dota*.py"))
    cands = [c for c in cands if "ms" not in c.name and "coco" not in c.name] or cands
    if not cands:
        raise FileNotFoundError(f"{mmrotate_root}/configs/rotated_rtmdet 에서 RTMDet-R L 3x DOTA 설정을 찾지 못했습니다.")
    return cands[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmrotate", required=True, help="MMRotate 저장소 경로(반입본)")
    ap.add_argument("--dataset", required=True, help="pandok.dataset.build 의 dota 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=36)
    a = ap.parse_args()
    cfg = load_config()
    tax = load_taxonomy(cfg["normalize"]["taxonomy"])
    names = tuple(x["name"] for x in sorted(tax["classes"], key=lambda x: x["id"]))
    base = find_base(Path(a.mmrotate))
    text = TEMPLATE.format(
        base=base.resolve(), classes=names, n=len(names), data_root=Path(a.dataset).resolve(), epochs=a.epochs,
        ckpt=model_path(cfg, cfg["models"]["mmrotate"]["checkpoint"]),
        backbone_ckpt=model_path(cfg, cfg["models"]["mmrotate"]["backbone_pretrain"]),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print("기본 설정:", base)
    print("생성:", a.out)


if __name__ == "__main__":
    main()
