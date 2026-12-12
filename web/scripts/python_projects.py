"""Runs every exported Python project (scripts/out/projects) on its new rows, the way a person
would, and compares the answers with the ones the page gave."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

TOL = 2e-4  # the page writes probabilities with six digits and trains in 32 bits


def main() -> int:
    failed = 0
    dirs = sorted(p for p in (Path(__file__).parent / "out" / "projects").iterdir() if p.is_dir())
    for d in dirs:
        run = subprocess.run([sys.executable, "predict.py", "new.csv", "got.csv"], cwd=d, capture_output=True, text=True)
        if run.returncode != 0:
            print(f"{d.name:<16} FAIL\n{run.stderr[-1500:]}")
            failed += 1
            continue
        want = pd.read_csv(d / "expected.csv", dtype=str, keep_default_na=False)
        got = pd.read_csv(d / "got.csv", dtype=str, keep_default_na=False)
        worst, wrong = 0.0, []
        if list(want.columns) != list(got.columns) or len(want) != len(got):
            wrong.append(f"shape or columns: {list(want.columns)} {len(want)} / {list(got.columns)} {len(got)}")
        else:
            for c in want.columns:
                for a, b in zip(want[c], got[c]):
                    if a == b:
                        continue
                    try:
                        x, y = float(a), float(b)
                    except ValueError:
                        wrong.append(f"{c}: {a!r} / {b!r}")
                        continue
                    diff = abs(x - y) / max(1.0, abs(x))
                    worst = max(worst, diff)
                    if diff > TOL:
                        wrong.append(f"{c}: {a} / {b}")
        failed += 1 if wrong else 0
        print(f"{d.name:<16} {len(want):>4} rows, worst difference {worst:.1e} {'FAIL ' + '; '.join(wrong[:4]) if wrong else 'ok'}")
    print("python projects FAILED" if failed else f"python projects ok: {len(dirs)}")
    return 1 if failed or not dirs else 0


if __name__ == "__main__":
    sys.exit(main())
