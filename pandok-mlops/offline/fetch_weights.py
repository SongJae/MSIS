"""[인터넷 PC] weights_manifest.yaml 의 모든 모델 가중치를 받아 번들에 넣고, 잠금 파일(weights_lock.json)을 만든다.

잠금 파일에는 모델별로
  - 받은 커밋(revision) 해시      ← 다음 반입 때 같은 버전을 다시 받기 위함
  - 파일별 크기와 SHA-256(직접 계산) ← 반입 신청서·폐쇄망 검증용
  - 공급처가 공개한 SHA-256(HF LFS)  ← 직접 계산한 값과 일치하는지 대조(변조·손상 확인)
가 기록된다.

    python offline/fetch_weights.py --bundle bundle             # 필수 모델만
    python offline/fetch_weights.py --bundle bundle --all       # 선택 모델 포함
    python offline/fetch_weights.py --verify /opt/pandok/models # [폐쇄망] 반입본을 잠금 파일과 대조
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hf(m: dict, models_dir: Path) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    src = m["source"]
    info = api.model_info(src["repo"], revision=src.get("revision", "main"), files_metadata=True)
    commit = info.sha
    wanted = {f["name"] for f in m["files"]}
    meta = {s.rfilename: s for s in info.siblings}
    entries = []
    if m.get("cache_format"):   # HF 캐시 구조로 받기(라이브러리가 repo id 로 찾을 때)
        for name in sorted(wanted):  # HF_HOME/hub 구조로 저장(import 후 HF_HOME 변경은 반영되지 않으므로 cache_dir 지정)
            path = Path(hf_hub_download(src["repo"], name, revision=commit, cache_dir=str(models_dir / "hf_cache" / "hub")))
            entries.append((name, path))
    else:
        dst = models_dir / m["target"]
        dst.mkdir(parents=True, exist_ok=True)
        for name in sorted(wanted):
            path = Path(hf_hub_download(src["repo"], name, revision=commit, local_dir=dst))
            entries.append((name, path))
    files = []
    for name, path in entries:
        s = meta.get(name)
        upstream = s.lfs.sha256 if (s is not None and s.lfs is not None) else None
        local = sha256(path)
        files.append({"name": name, "path": str(path.relative_to(models_dir)), "bytes": path.stat().st_size,
                      "sha256": local, "upstream_sha256": upstream,
                      "match": (upstream == local) if upstream else "n/a(비LFS 소형 파일)"})
        flag = "OK" if (not upstream or upstream == local) else "!! 불일치"
        print(f"  {flag} {name} {path.stat().st_size/1e6:.1f}MB")
    return {"repo": src["repo"], "revision": commit, "files": files}


def fetch_rfdetr(m: dict, models_dir: Path) -> dict:
    """rfdetr 패키지가 공식 저장소에서 받는 사전학습 가중치를 그대로 받아 옮긴다."""
    import rfdetr

    dst = models_dir / m["target"]
    dst.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(models_dir / "hf_cache"))
    cwd = os.getcwd()
    os.chdir(dst)
    try:
        getattr(rfdetr, m["source"]["class"])()
    finally:
        os.chdir(cwd)
    # rfdetr 1.13+ 는 ~/.cache/roboflow/models 에 받는다 → 번들로 복사
    for name in [f["name"] for f in m["files"]]:
        cached = Path.home() / ".cache" / "roboflow" / "models" / name
        if cached.exists() and not (dst / name).exists():
            shutil.copy(cached, dst / name)
    files = []
    for name in [f["name"] for f in m["files"]]:
        p = dst / name
        if not p.exists():
            cands = sorted(dst.glob("*.pth"))
            print(f"  ! {name} 없음 — 실제로 받은 파일: {[c.name for c in cands]} (manifest·pipeline.yaml 파일명 수정 필요)")
            continue
        files.append({"name": name, "path": str(p.relative_to(models_dir)), "bytes": p.stat().st_size,
                      "sha256": sha256(p), "upstream_sha256": None, "match": "n/a(공급처 해시 미공개)"})
        print(f"  OK {name} {p.stat().st_size/1e6:.1f}MB")
    return {"package": f"rfdetr=={getattr(rfdetr, '__version__', '?')}", "files": files}


def fetch_mmrotate(m: dict, models_dir: Path, mmrotate_src: Path) -> dict:
    import re
    import urllib.request

    dst = models_dir / m["target"]
    dst.mkdir(parents=True, exist_ok=True)
    name = m["files"][0]["name"]
    if m["source"]["type"] == "mmrotate-metafile":
        meta = (mmrotate_src / m["source"]["config_dir"] / "metafile.yml").read_text(encoding="utf-8")
        urls = [u for u in re.findall(r"Weights:\s*(\S+\.pth)", meta) if all(k in u for k in m["source"]["match"])]
        urls = [u for u in urls if "ms" not in u.split("/")[-1]] or urls
    else:
        urls = []
        for f in sorted((mmrotate_src / "configs").rglob("*.py")):
            urls += re.findall(r"checkpoint\s*=\s*['\"](https?://[^'\"]*%s[^'\"]*\.pth)['\"]" % m["source"]["pattern"],
                               f.read_text(encoding="utf-8"))
    if not urls:
        print(f"  ! {m['id']}: URL을 찾지 못함 — {mmrotate_src} 확인")
        return {"files": []}
    url = urls[0]
    p = dst / name
    urllib.request.urlretrieve(url, p)
    # OpenMMLab 파일명 끝의 8자리는 SHA-256 앞자리 — 대조
    tag = re.search(r"-([0-9a-f]{8})\.pth$", url)
    local = sha256(p)
    match = (local.startswith(tag.group(1))) if tag else "n/a"
    print(f"  {'OK' if match in (True, 'n/a') else '!! 불일치'} {name} {p.stat().st_size/1e6:.1f}MB ← {url}")
    return {"url": url, "files": [{"name": name, "path": str(p.relative_to(models_dir)), "bytes": p.stat().st_size,
                                   "sha256": local, "upstream_sha256_prefix": tag.group(1) if tag else None,
                                   "match": match}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", help="번들 폴더(모델은 <bundle>/models 에 저장)")
    ap.add_argument("--all", action="store_true", help="required: false 인 선택 모델도 받기")
    ap.add_argument("--mmrotate-src", default=None, help="MMRotate 저장소 경로(기본 <bundle>/src/mmrotate)")
    ap.add_argument("--verify", default=None, help="[폐쇄망] 모델 폴더를 weights_lock.json 과 대조")
    a = ap.parse_args()

    if a.verify:
        lock = json.load(open(Path(a.verify) / "weights_lock.json", encoding="utf-8"))
        bad = 0
        for mid, rec in lock["models"].items():
            for f in rec.get("files", []):
                if f.get("extract"):      # 압축 묶음(hf_cache)은 풀린 뒤라 대조 생략
                    continue
                p = Path(a.verify) / (f.get("path") or f.get("target_path"))
                ok = p.exists() and sha256(p) == f["sha256"]
                bad += not ok
                print(("OK " if ok else "!! ") + mid, f["name"])
        print("검증 통과" if bad == 0 else f"불일치 {bad}건")
        sys.exit(1 if bad else 0)

    import yaml

    manifest = yaml.safe_load(open(HERE / "weights_manifest.yaml", encoding="utf-8"))
    models_dir = Path(a.bundle).resolve() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    mmsrc = Path(a.mmrotate_src) if a.mmrotate_src else Path(a.bundle) / "src" / "mmrotate"
    lock = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}
    for m in manifest["models"]:
        if not m.get("required") and not a.all:
            continue
        print(f"[{m['id']}] {m['role']}")
        t = m["source"]["type"]
        if t == "hf":
            rec = fetch_hf(m, models_dir)
        elif t == "rfdetr-warmup":
            rec = fetch_rfdetr(m, models_dir)
        else:
            rec = fetch_mmrotate(m, models_dir, mmsrc)
        rec.update({"license": m["license"], "target": m["target"], "config_key": m["config_key"]})
        lock["models"][m["id"]] = rec
    out = models_dir / "weights_lock.json"
    json.dump(lock, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.copy(HERE / "weights_manifest.yaml", models_dir / "weights_manifest.yaml")
    total = sum(f["bytes"] for r in lock["models"].values() for f in r.get("files", []))
    print(f"\n잠금 파일: {out}  (총 {total/1e9:.2f} GB)")
    mism = [f["name"] for r in lock["models"].values() for f in r.get("files", []) if f.get("match") is False]
    if mism:
        print("!! 공급처 해시와 불일치:", mism)
        sys.exit(1)


if __name__ == "__main__":
    main()
