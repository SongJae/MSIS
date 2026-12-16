"""(회사 인터넷 PC) git 만으로 가중치 브랜치를 받는다. github.com 주소만 사용한다.
필요: git, python 3.8+ (표준 라이브러리만). 비공개 저장소라 GitHub 로그인(토큰) 필요.

  python download_weights_git.py --out weights_git
  python download_weights_git.py --out weights_git --assemble /opt/pandok/models   # 받은 뒤 바로 합치기

중간에 끊기면 같은 명령을 다시 실행하면 받은 브랜치는 건너뛴다.
"""
import argparse, subprocess, sys
from pathlib import Path

REPO = "https://github.com/SongJae/MSIS.git"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", required=True, help="브랜치를 받을 폴더")
    ap.add_argument("--assemble", help="받은 뒤 합칠 모델 루트 (예: /opt/pandok/models)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    refs = subprocess.run(["git", "ls-remote", "--heads", a.repo, "weights-*"],
                          check=True, capture_output=True, text=True).stdout.split()
    branches = sorted(r.split("refs/heads/")[1] for r in refs if r.startswith("refs/heads/weights-"))
    print(f"브랜치 {len(branches)}개: {' '.join(branches)}")
    for b in branches:
        d = out / b
        if (d / ".git").exists() and (d / "weights_lock.json").exists():
            print(f"건너뜀 {b} (이미 받음)"); continue
        if d.exists():
            import shutil; shutil.rmtree(d)
        print(f"받는 중 {b} …", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "--single-branch", "-b", b, a.repo, str(d)], check=True)
    print("모두 받음:", out.resolve())
    if a.assemble:
        here = Path(__file__).resolve().parent
        dirs = [str(out / b) for b in branches]
        sys.exit(subprocess.call([sys.executable, str(here / "assemble_weights.py"),
                                  "--keep-parts", "--assets", *dirs, "--out", a.assemble]))


if __name__ == "__main__":
    main()
