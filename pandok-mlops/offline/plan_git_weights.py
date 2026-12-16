"""릴리스 잠금(weights_lock.json)을 git 브랜치 배포용 잠금(weights_lock_git.json)으로 바꾼다.
- 파일을 90 MiB 조각(.cNNN)으로 나눈다 (GitHub 파일당 100 MB 제한)
- 조각을 브랜치(weights-01, weights-02 …)에 1.8 GB 이하로 나눠 담는다 (GitHub push 당 2 GB 제한)
"""
import argparse, json, math

CHUNK = 90 * 1024 * 1024
BRANCH_MAX = 1_800_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-lock", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lock = json.load(open(a.release_lock, encoding="utf-8"))
    branches, cur, cur_bytes, n = {}, [], 0, 1

    def flush():
        nonlocal cur, cur_bytes, n
        if cur:
            branches[f"weights-{n:02d}"] = cur
            n += 1
        cur, cur_bytes = [], 0

    for mid, rec in lock["models"].items():
        for f in rec["files"]:
            f["release_assets"] = f.pop("assets")
            base = f["release_assets"][0].rsplit(".part", 1)[0]
            k = max(1, math.ceil(f["bytes"] / CHUNK))
            f["assets"] = [base] if k == 1 else [f"{base}.c{i:03d}" for i in range(k)]
            for i, name in enumerate(f["assets"]):
                size = min(CHUNK, f["bytes"] - i * CHUNK)
                if cur_bytes + size > BRANCH_MAX:
                    flush()
                cur.append({"name": name, "bytes": size})
                cur_bytes += size
    flush()
    lock["chunk_size"] = CHUNK
    lock["branches"] = branches
    lock["distribution"] = "git-branches"
    json.dump(lock, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for b, items in branches.items():
        print(b, len(items), "조각", round(sum(x["bytes"] for x in items) / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
