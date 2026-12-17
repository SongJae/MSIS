"""(GitHub Actions 전용) 표준입력으로 들어오는 파일 하나(tar, docker save 결과 등)를 90 MiB 조각으로 잘라
bundle-<이름>-NN 브랜치에 1.8 GB 씩 나눠 push 한다. 디스크에는 브랜치 1개 분량만 잠깐 쌓인다.
마지막 브랜치에 bundle_lock_<이름>.json(크기·SHA-256·조각 목록)과 assemble_weights.py 를 함께 넣는다.

  docker save IMG | gzip -1 | python stream_to_branches.py --name docker-vllm --target-path docker/vllm.tar.gz --repo O/R
  tar -cf - -C wheels/torch . | python stream_to_branches.py --name wheels-torch --target-path wheels/torch --extract --repo O/R
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--target-path", required=True, help="bundle 폴더 기준 복원 경로")
    ap.add_argument("--extract", action="store_true", help="복원 시 tar 를 target-path 폴더에 풂")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--work", default="/tmp/stb")
    ap.add_argument("--meta", default="{}", help="잠금 파일에 함께 기록할 JSON (이미지 digest 등)")
    ap.add_argument("--chunk", type=int, default=90 * 1024 * 1024)
    ap.add_argument("--branch-max", type=int, default=1_800_000_000)
    a = ap.parse_args()
    url = os.environ.get("STB_REMOTE") or f"https://x-access-token:{os.environ['GH_TOKEN']}@github.com/{a.repo}.git"
    work = Path(a.work) / a.name
    shutil.rmtree(work, ignore_errors=True)
    base = Path(a.target_path).name
    h, total, idx, bidx, bbytes = hashlib.sha256(), 0, 0, 1, 0
    assets, branches = [], {}

    def bdir(i):
        d = work / f"bundle-{a.name}-{i:02d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def push(i, extra=None):
        d = bdir(i)
        if extra:
            extra(d)
        br = d.name
        g = ["git", "-C", str(d)]
        subprocess.run(g + ["init", "-q", "-b", br], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["-c", "user.name=bundle-bot", "-c", "user.email=bundle-bot@users.noreply.github.com",
                            "commit", "-q", "-m", f"Offline bundle part ({br})"], check=True)
        for t in range(3):
            if subprocess.run(g + ["push", "-q", "--force", url, f"HEAD:refs/heads/{br}"]).returncode == 0:
                break
            time.sleep(20)
        else:
            raise SystemExit(f"push 실패: {br}")
        print(f"pushed {br} ({len(branches.get(br, []))} 조각)", flush=True)
        shutil.rmtree(d)

    inp = sys.stdin.buffer
    while True:
        buf = inp.read(a.chunk)
        if not buf:
            break
        # 1 MiB 단위로 끊겨 들어오는 파이프를 조각 크기만큼 채움
        while len(buf) < a.chunk:
            more = inp.read(a.chunk - len(buf))
            if not more:
                break
            buf += more
        if bbytes + len(buf) > a.branch_max:
            push(bidx)
            bidx, bbytes = bidx + 1, 0
        name = f"{a.name}--{base}.c{idx:03d}"
        (bdir(bidx) / name).write_bytes(buf)
        branches.setdefault(f"bundle-{a.name}-{bidx:02d}", []).append(name)
        h.update(buf)
        total += len(buf); bbytes += len(buf); idx += 1
        assets.append(name)
    if not assets:
        raise SystemExit("입력이 비어 있음")
    lock = {"tag": "bundle", "chunk_size": a.chunk, "branches": branches,
            "models": {a.name: {"meta": json.loads(a.meta), "files": [{
                "name": base, "target_path": a.target_path, "bytes": total,
                "sha256": h.hexdigest(), "assets": assets, "extract": a.extract}]}}}

    def finalize(d):
        (d / f"bundle_lock_{a.name}.json").write_text(json.dumps(lock, ensure_ascii=False, indent=1), encoding="utf-8")
        shutil.copy(HERE / "assemble_weights.py", d / "assemble_weights.py")
    push(bidx, finalize)
    print(json.dumps({"name": a.name, "bytes": total, "sha256": h.hexdigest(), "branches": list(branches)}), flush=True)


if __name__ == "__main__":
    main()
