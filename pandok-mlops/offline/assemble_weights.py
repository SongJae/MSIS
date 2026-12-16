"""릴리스에서 받은 가중치 조각을 합쳐 모델 폴더 구조로 복원하고 SHA-256 을 검증한다.
인터넷 PC에서 받은 뒤 바로 실행해도 되고, 조각째로 반입해서 폐쇄망에서 실행해도 된다(표준 라이브러리만 사용).

1) 받기 (인터넷 PC, 비공개 저장소라 GitHub 로그인 필요):
     gh release download weights-v1 -R SongJae/msis -D weights_release
2) 합치기·검증:
     python offline/assemble_weights.py --assets weights_release --out /opt/pandok/models
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="릴리스 파일을 받은 폴더")
    ap.add_argument("--out", required=True, help="모델 루트(PANDOK_MODEL_ROOT)")
    ap.add_argument("--keep-parts", action="store_true", help="합친 뒤 조각 파일을 지우지 않음")
    a = ap.parse_args()
    src, out = Path(a.assets), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = json.load(open(src / "weights_lock.json", encoding="utf-8"))
    bad = 0
    for mid, rec in lock["models"].items():
        for f in rec["files"]:
            missing = [x for x in f["assets"] if not (src / x).exists()]
            if missing:
                print(f"!! {mid}/{f['name']}: 조각 없음 {missing}")
                bad += 1
                continue
            tmp = out / ".assemble.tmp"
            with open(tmp, "wb") as w:
                for x in f["assets"]:
                    with open(src / x, "rb") as r:
                        while buf := r.read(1 << 24):
                            w.write(buf)
            ok = sha256(tmp) == f["sha256"]
            if not ok:
                print(f"!! {mid}/{f['name']}: SHA-256 불일치")
                tmp.unlink()
                bad += 1
                continue
            if f.get("extract"):
                dst = out / f["target_path"]
                dst.mkdir(parents=True, exist_ok=True)
                with tarfile.open(tmp) as t:
                    for mem in t.getmembers():   # 경로 탈출 방지
                        if mem.name.startswith("/") or ".." in Path(mem.name).parts:
                            raise SystemExit(f"잘못된 경로: {mem.name}")
                    t.extractall(dst)
                tmp.unlink()
            else:
                dst = out / f["target_path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp.replace(dst)
            if not a.keep_parts:
                for x in f["assets"]:
                    (src / x).unlink()
            print(f"OK {mid}/{f['name']} → {dst}")
    (out / "weights_lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=1), encoding="utf-8")
    print("모두 검증 통과" if bad == 0 else f"문제 {bad}건")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
