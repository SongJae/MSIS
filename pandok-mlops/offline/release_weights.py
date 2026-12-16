"""[GitHub Actions 전용] weights_manifest.yaml 의 모든 가중치를 받아 GitHub 릴리스에 올린다.

- 러너 디스크가 작으므로 파일을 하나씩 받아 → 해시 확인 → 1.9GB 조각으로 나눠 업로드 → 삭제한다.
- GitHub 릴리스는 파일당 2GB 제한이 있어 큰 파일(Qwen3-VL 샤드 4.9GB 등)은 .part000, .part001 … 로 나뉜다.
- 결과로 weights_lock.json(커밋 해시·원본 SHA-256·조각 목록)과 SHA256SUMS.txt 를 함께 올린다.
- 받는 쪽은 offline/assemble_weights.py 로 조각을 합치고 해시를 검증한다.

    python pandok-mlops/offline/release_weights.py --tag weights-v1 [--all]
필요: gh CLI(GH_TOKEN), huggingface_hub, pyyaml, (RF-DETR 용) rfdetr, (MMRotate 용) git
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PART = 1900 * 1024 * 1024  # 1.9 GiB


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def gh_upload(tag: str, paths: list[Path]):
    for p in paths:
        for attempt in range(3):
            r = subprocess.run(["gh", "release", "upload", tag, str(p), "--clobber"], capture_output=True, text=True)
            if r.returncode == 0:
                print("   ↑", p.name, f"{p.stat().st_size/1e6:.0f}MB")
                break
            print("   재시도:", r.stderr.strip()[:200])
        else:
            raise SystemExit(f"업로드 실패: {p}")


def split_and_upload(tag: str, src: Path, asset_base: str, work: Path) -> list[str]:
    size = src.stat().st_size
    if size <= PART:
        dst = work / asset_base
        shutil.move(str(src), dst)
        gh_upload(tag, [dst])
        dst.unlink()
        return [asset_base]
    names = []
    with open(src, "rb") as f:
        i = 0
        while True:
            chunk_path = work / f"{asset_base}.part{i:03d}"
            with open(chunk_path, "wb") as out:
                remaining = PART
                while remaining > 0:
                    buf = f.read(min(1 << 24, remaining))
                    if not buf:
                        break
                    out.write(buf)
                    remaining -= len(buf)
            if chunk_path.stat().st_size == 0:
                chunk_path.unlink()
                break
            gh_upload(tag, [chunk_path])
            names.append(chunk_path.name)
            chunk_path.unlink()
            i += 1
    src.unlink()
    return names


def do_hf(m, tag, work):
    from huggingface_hub import HfApi, hf_hub_download

    src = m["source"]
    info = HfApi().model_info(src["repo"], revision=src.get("revision", "main"), files_metadata=True)
    meta = {s.rfilename: s for s in info.siblings}
    files = []
    for f in m["files"]:
        name = f["name"]
        p = Path(hf_hub_download(src["repo"], name, revision=info.sha, local_dir=work / "dl"))
        digest = sha256(p)
        s = meta.get(name)
        upstream = s.lfs.sha256 if (s is not None and s.lfs is not None) else None
        if upstream and upstream != digest:
            raise SystemExit(f"!! 공급처 해시 불일치: {src['repo']}/{name}")
        n = p.stat().st_size
        target = (m["target"].rstrip("/") + "/" + name) if not m.get("cache_format") else None
        assets = split_and_upload(tag, p, safe(f"{m['id']}--{name}"), work)
        files.append({"name": name, "target_path": target, "bytes": n, "sha256": digest,
                      "upstream_sha256": upstream, "assets": assets})
        print(f"  OK {name} ({n/1e6:.1f}MB, {len(assets)}조각)")
    return {"repo": src["repo"], "revision": info.sha, "files": files}


def do_tar_dir(tag, work, folder: Path, asset: str, target: str):
    tar = work / asset
    with tarfile.open(tar, "w:gz") as t:
        t.add(folder, arcname=".")
    n, digest = tar.stat().st_size, sha256(tar)
    assets = split_and_upload(tag, tar, asset, work)
    return {"name": asset, "target_path": target, "bytes": n, "sha256": digest, "assets": assets, "extract": True}


def do_hf_cache(m, tag, work, cache: Path):
    from huggingface_hub import hf_hub_download

    # HF_HOME 은 huggingface_hub import 시점에 읽히므로 환경변수 대신 cache_dir 를 직접 지정(HF_HOME/hub 구조)
    for f in m["files"]:
        p = hf_hub_download(m["source"]["repo"], f["name"], cache_dir=str(cache / "hub"))
        print(f"  OK {f['name']} → hf_cache ({Path(p).stat().st_size/1e6:.1f}MB)")
    return {"repo": m["source"]["repo"], "files": []}  # hf_cache 폴더는 마지막에 한 번에 묶어 올림


def do_rfdetr(m, tag, work, cache: Path):
    import rfdetr

    os.environ["HF_HOME"] = str(cache)
    d = work / "rfdetr"
    d.mkdir(exist_ok=True)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        getattr(rfdetr, m["source"]["class"])()
    finally:
        os.chdir(cwd)
    # rfdetr 1.13+ 는 작업 폴더가 아니라 ~/.cache/roboflow/models 에 받는다 → 해당 크기 파일을 모아 옴
    key = "medium" if "Medium" in m["source"]["class"] else "large"
    for cand_dir in (d, Path.home() / ".cache" / "roboflow" / "models"):
        for p in sorted(cand_dir.glob("*.pth")):
            if key in p.name and not (d / p.name).exists():
                shutil.copy(p, d / p.name)
    files = []
    for p in sorted(x for x in d.glob("*.pth") if key in x.name):
        n, digest = p.stat().st_size, sha256(p)
        assets = split_and_upload(tag, p, safe(f"{m['id']}--{p.name}"), work)
        files.append({"name": p.name, "target_path": f"{m['target'].rstrip('/')}/{p.name}", "bytes": n,
                      "sha256": digest, "upstream_sha256": None, "assets": assets})
        print(f"  OK {p.name} ({n/1e6:.1f}MB)")
    return {"package": f"rfdetr=={getattr(rfdetr, '__version__', '?')}", "files": files}


def do_mmrotate(m, tag, work, mmsrc: Path):
    s = m["source"]
    if s["type"] == "mmrotate-metafile":
        meta = (mmsrc / s["config_dir"] / "metafile.yml").read_text(encoding="utf-8")
        urls = [u for u in re.findall(r"Weights:\s*(\S+\.pth)", meta) if all(k in u for k in s["match"])]
        urls = [u for u in urls if "ms" not in u.split("/")[-1]] or urls
    else:
        urls = []
        for f in sorted((mmsrc / "configs").rglob("*.py")):
            urls += re.findall(r"checkpoint\s*=\s*['\"](https?://[^'\"]*%s[^'\"]*\.pth)['\"]" % s["pattern"],
                               f.read_text(encoding="utf-8"))
    if not urls:
        raise SystemExit(f"{m['id']}: URL 없음")
    url, name = urls[0], m["files"][0]["name"]
    p = work / name
    urllib.request.urlretrieve(url, p)
    digest = sha256(p)
    tagm = re.search(r"-([0-9a-f]{8})\.pth$", url)
    if tagm and not digest.startswith(tagm.group(1)):
        raise SystemExit(f"!! OpenMMLab 해시 불일치: {url}")
    n = p.stat().st_size
    assets = split_and_upload(tag, p, safe(f"{m['id']}--{name}"), work)
    print(f"  OK {name} ({n/1e6:.1f}MB) ← {url}")
    return {"url": url, "files": [{"name": name, "target_path": f"{m['target'].rstrip('/')}/{name}", "bytes": n,
                                   "sha256": digest, "upstream_sha256_prefix": tagm.group(1) if tagm else None,
                                   "assets": assets}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--mmrotate-tag", default="v1.0.0rc1")
    ap.add_argument("--only", nargs="*", default=None, help="일부 모델 id 만 (재실행용)")
    a = ap.parse_args()

    manifest = yaml.safe_load(open(HERE / "weights_manifest.yaml", encoding="utf-8"))
    work = Path(tempfile.mkdtemp(prefix="w_"))
    cache = work / "hf_cache"
    cache.mkdir()
    mmsrc = work / "mmrotate"
    subprocess.run(["git", "clone", "--depth", "1", "-b", a.mmrotate_tag,
                    "https://github.com/open-mmlab/mmrotate.git", str(mmsrc)], check=True)

    lock = {"tag": a.tag, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "part_size": PART, "models": {}}
    if a.only:  # 일부만 다시 올릴 때는 기존 잠금 파일에 덮어써 나머지 기록을 유지
        r = subprocess.run(["gh", "release", "download", a.tag, "-p", "weights_lock.json", "-D", str(work), "--clobber"])
        if r.returncode == 0:
            old_lock = json.load(open(work / "weights_lock.json", encoding="utf-8"))
            lock["models"] = old_lock.get("models", {})
    for m in manifest["models"]:
        if (not m.get("required") and not a.all) or (a.only and m["id"] not in a.only):
            continue
        print(f"[{m['id']}]")
        t = m["source"]["type"]
        if t == "hf" and m.get("cache_format"):
            rec = do_hf_cache(m, a.tag, work, cache)
        elif t == "hf":
            rec = do_hf(m, a.tag, work)
        elif t == "rfdetr-warmup":
            rec = do_rfdetr(m, a.tag, work, cache)
        else:
            rec = do_mmrotate(m, a.tag, work, mmsrc)
        rec.update({"license": m["license"], "target": m["target"], "role": m["role"]})
        lock["models"][m["id"]] = rec

    # HF 캐시(DINOv2 + RF-DETR 가 내부적으로 받은 보조 파일)를 하나로 묶어 업로드
    if a.only and not any(i in a.only for i in ("dinov2-small", "rf-detr-medium", "rf-detr-large", "hf_cache")):
        pass
    else:
        print("[hf_cache]")
        lock["models"]["hf_cache"] = {"license": "각 모델 라이선스 따름", "target": "hf_cache/",
                                      "files": [do_tar_dir(a.tag, work, cache, "hf_cache.tar.gz", "hf_cache/")]}

    lock_path = work / "weights_lock.json"
    json.dump(lock, open(lock_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sums = work / "SHA256SUMS.txt"
    sums.write_text("".join(f"{f['sha256']}  {f.get('target_path') or f['name']}\n"
                            for r in lock["models"].values() for f in r["files"]), encoding="utf-8")
    shutil.copy(HERE / "weights_manifest.yaml", work / "weights_manifest.yaml")
    gh_upload(a.tag, [lock_path, sums, work / "weights_manifest.yaml"])
    total = sum(f["bytes"] for r in lock["models"].values() for f in r["files"])
    print(f"완료: 총 {total/1e9:.2f} GB → 릴리스 {a.tag}")


if __name__ == "__main__":
    main()
