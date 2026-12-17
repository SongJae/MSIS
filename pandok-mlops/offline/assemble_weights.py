"""릴리스에서 받은 가중치 조각을 합쳐 모델 폴더 구조로 복원하고 SHA-256 을 검증한다.
인터넷 PC에서 받은 뒤 바로 실행해도 되고, 조각째로 반입해서 폐쇄망에서 실행해도 된다(표준 라이브러리만 사용).

A) 릴리스에서 받은 경우:
     gh release download weights-v1 -R SongJae/MSIS -D weights_release
     python offline/assemble_weights.py --assets weights_release --out /opt/pandok/models
B) git 브랜치(weights-01 …)로 받은 경우 — 폴더를 여러 개 넘기면 된다:
     python offline/assemble_weights.py --assets weights_git/weights-* --out /opt/pandok/models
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
    ap.add_argument("--assets", required=True, nargs="+", help="조각 파일이 있는 폴더(여러 개 가능)")
    ap.add_argument("--out", required=True, help="모델 루트(PANDOK_MODEL_ROOT)")
    ap.add_argument("--keep-parts", action="store_true", help="합친 뒤 조각 파일을 지우지 않음")
    ap.add_argument("--lock", default="weights_lock.json",
                    help="잠금 파일 이름(패턴 가능). 반입 번들은 'bundle_lock_*.json'")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in a.assets if Path(d).is_dir()]
    lock_paths = sorted({p for d in dirs for p in d.glob(a.lock)})
    if not lock_paths:
        raise SystemExit(f"{a.lock} 을 찾지 못함")
    lock = json.load(open(lock_paths[0], encoding="utf-8"))
    for lp in lock_paths[1:]:                       # 여러 구성품 잠금 파일 합치기
        lock["models"].update(json.load(open(lp, encoding="utf-8"))["models"])
    where = {}
    for d in dirs:
        for p in d.iterdir():
            where.setdefault(p.name, p)

    class _Src:                       # src / name → 여러 폴더 중 그 파일이 있는 곳
        def __truediv__(self, n):
            return where.get(n, dirs[0] / n)
    src = _Src()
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
    lock_out = "weights_lock.json" if "*" not in a.lock else "bundle_lock.json"
    (out / lock_out).write_text(json.dumps(lock, ensure_ascii=False, indent=1), encoding="utf-8")
    print("모두 검증 통과" if bad == 0 else f"문제 {bad}건")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
