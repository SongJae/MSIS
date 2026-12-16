"""배포용 ONNX 내보내기 → Triton 모델 저장소에 새 버전으로 복사.

    python -m pandok.detect.export_onnx --weights runs/rfdetr/best.pth \
        --triton-repo mlops/triton/model_repository --version 2
내보낸 뒤 입력·출력 텐서 이름/모양을 확인해 config.pbtxt 와 맞추세요(README 참고).
"""
import argparse
import shutil
from pathlib import Path

from ..offline import enforce_offline

enforce_offline()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", choices=["medium", "large"], default="medium")
    ap.add_argument("--out", default="runs/export")
    ap.add_argument("--triton-repo", default=None)
    ap.add_argument("--version", type=int, default=1)
    a = ap.parse_args()
    from rfdetr import RFDETRLarge, RFDETRMedium

    model = {"medium": RFDETRMedium, "large": RFDETRLarge}[a.size](pretrain_weights=a.weights)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    try:
        model.export(output_dir=a.out)
    except TypeError:  # 버전에 따라 인자 없이 'output/' 에 저장
        model.export()
        for f in Path("output").glob("*.onnx"):
            shutil.move(str(f), a.out)
    onnx = sorted(Path(a.out).glob("*.onnx"))
    if not onnx:
        raise SystemExit("ONNX 파일을 찾지 못했습니다.")
    print("ONNX:", onnx[0])
    if a.triton_repo:
        dst = Path(a.triton_repo) / "rfdetr" / str(a.version)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(onnx[0], dst / "model.onnx")
        print("Triton 저장소에 복사:", dst / "model.onnx")
        try:
            import onnx as onnx_lib
            m = onnx_lib.load(str(onnx[0]))
            for t in m.graph.input:
                print("input :", t.name, [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim])
            for t in m.graph.output:
                print("output:", t.name, [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim])
        except ImportError:
            pass


if __name__ == "__main__":
    main()
