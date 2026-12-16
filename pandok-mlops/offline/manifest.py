"""반입 번들 SHA-256 목록 만들기/검증 (보안 반입 신청 및 반입 후 무결성 확인용).

    python offline/manifest.py make   bundle      # 인터넷 PC: bundle/MANIFEST.sha256 생성
    python offline/manifest.py verify bundle      # 폐쇄망: 반입본이 목록과 같은지 확인
"""
import hashlib
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make(root: Path):
    lines = [f"{sha256(p)}  {p.relative_to(root).as_posix()}"
             for p in sorted(root.rglob("*")) if p.is_file() and p.name != "MANIFEST.sha256"]
    (root / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)}개 파일 →", root / "MANIFEST.sha256")


def verify(root: Path):
    bad = 0
    for line in (root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        p = root / rel
        if not p.exists() or sha256(p) != digest:
            print("불일치:", rel)
            bad += 1
    print("검증 통과" if bad == 0 else f"불일치 {bad}건")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    {"make": make, "verify": verify}[sys.argv[1]](Path(sys.argv[2]))
