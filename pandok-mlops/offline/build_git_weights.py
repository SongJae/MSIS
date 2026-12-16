"""(GitHub Actions 전용) 릴리스 가중치를 받아 90 MiB 조각으로 다시 자르고 묶음(weights-NN)별 zip 또는 브랜치로 올린다.
브랜치마다 독립된 저장소처럼 만들어(히스토리 1개 커밋) 강제 push 한다.
"""
import argparse, json, os, shutil, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd, **kw):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def asset_ids(repo, tag):
    out = subprocess.run(["gh", "api", "--paginate", f"repos/{repo}/releases/tags/{tag}",
                          "--jq", ".assets[] | \"\\(.id) \\(.name)\""],
                         check=True, capture_output=True, text=True).stdout
    return {n: i for i, n in (l.split(" ", 1) for l in out.split("\n") if l)}


README_ZIP = """판독영상 MLOps 모델 가중치 (zip 묶음)
1) 모든 pandok-weights-NN-of-MM.zip 을 같은 폴더(예: weights_zip)에 풉니다. → weights_zip/weights-01, weights-02 …
2) python weights_zip/weights-01/assemble_weights.py --assets weights_zip/weights-* --out /opt/pandok/models
   (Windows: --assets 뒤에 폴더를 하나씩 나열하거나 PowerShell 에서 (Get-ChildItem weights_zip -Directory).FullName 사용)
   조각을 합치고 파일마다 SHA-256 을 검증합니다. 파이썬 표준 라이브러리만 사용합니다.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--work", default="/mnt/gw")
    ap.add_argument("--only", nargs="*", default=[], help="일부 묶음만 (예: weights-03)")
    ap.add_argument("--mode", choices=["git", "zip"], default="git",
                    help="git: weights-NN 브랜치로 push / zip: 묶음마다 zip 을 만들어 릴리스에 업로드")
    ap.add_argument("--zip-tag", default="weights-zip-v1")
    a = ap.parse_args()
    lock = json.load(open(HERE / "weights_lock_git.json", encoding="utf-8"))
    ids = asset_ids(a.repo, lock["tag"])
    chunk = lock["chunk_size"]
    owner = {c["name"]: b for b, items in lock["branches"].items() for c in items}
    remaining = {b: {c["name"] for c in items} for b, items in lock["branches"].items()}
    wanted = set(a.only) or set(lock["branches"])
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    token = os.environ["GH_TOKEN"]
    url = f"https://x-access-token:{token}@github.com/{a.repo}.git"

    def push(b):
        if a.mode == "zip":
            return upload_zip(b)
        push_git(b)

    def upload_zip(b):
        import zipfile
        d = work / b
        shutil.copy(HERE / "weights_lock_git.json", d / "weights_lock.json")
        shutil.copy(HERE / "assemble_weights.py", d / "assemble_weights.py")
        (d / "README.txt").write_text(README_ZIP, encoding="utf-8")
        total = len(lock["branches"])
        z = work / f"pandok-weights-{b.split('-')[1]}-of-{total:02d}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:   # 가중치는 압축 효과가 없어 무압축 보관
            for p in sorted(d.iterdir()):
                zf.write(p, f"{b}/{p.name}")
        shutil.rmtree(d)
        run(["gh", "release", "upload", a.zip_tag, str(z), "--clobber", "-R", a.repo])
        z.unlink()

    def push_git(b):
        d = work / b
        shutil.copy(HERE / "weights_lock_git.json", d / "weights_lock.json")
        shutil.copy(HERE / "assemble_weights.py", d / "assemble_weights.py")
        (d / "README.md").write_text(
            f"# {b}\n모델 가중치 조각 브랜치입니다. 받는 법은 main 브랜치의 "
            "pandok-mlops/offline/MODEL_WEIGHTS.md (1-2절) 참고.\n", encoding="utf-8")
        run(["git", "init", "-q", "-b", b], cwd=d)
        run(["git", "add", "-A"], cwd=d)
        run(["git", "-c", "user.name=weights-bot", "-c", "user.email=weights-bot@users.noreply.github.com",
             "commit", "-q", "-m", f"Model weight chunks ({b})"], cwd=d)
        subprocess.run(["git", "push", "-q", "--force", url, f"HEAD:refs/heads/{b}"], cwd=d, check=True)
        print(f"pushed {b}", flush=True)
        shutil.rmtree(d)

    for mid, rec in lock["models"].items():
        for f in rec["files"]:
            if not any(owner[c] in wanted for c in f["assets"]):
                continue
            src = work / "_src"; src.mkdir(exist_ok=True)
            for n in f["release_assets"]:          # 릴리스 조각 받기
                with open(src / n, "wb") as w:
                    subprocess.run(["gh", "api", "-H", "Accept: application/octet-stream",
                                    f"repos/{a.repo}/releases/assets/{ids[n]}"], stdout=w, check=True)
            parts = [open(src / n, "rb") for n in f["release_assets"]]

            def read(k):
                buf = b""
                while len(buf) < k and parts:
                    got = parts[0].read(k - len(buf))
                    if not got:
                        parts.pop(0).close(); continue
                    buf += got
                return buf

            for c in f["assets"]:                  # 90 MiB 조각으로 다시 자르기
                data = read(chunk)
                b = owner[c]
                if b in wanted:
                    (work / b).mkdir(exist_ok=True)
                    (work / b / c).write_bytes(data)
                remaining[b].discard(c)
                if b in wanted and not remaining[b]:
                    push(b)
            shutil.rmtree(src)


if __name__ == "__main__":
    main()
