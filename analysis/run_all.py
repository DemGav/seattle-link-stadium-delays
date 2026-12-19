"""
Run the analysis scripts in order.

    python analysis/run_all.py          # everything
    python analysis/run_all.py 02 03    # only scripts whose names start with 02 and 03

01 must run before 03 (03 reads the per-event table 01 writes).
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = sorted(HERE.glob("[0-9][0-9]_*.py"))
wanted = sys.argv[1:]
if wanted:
    scripts = [s for s in scripts if any(s.name.startswith(w) for w in wanted)]

for s in scripts:
    t = time.time()
    print(f"\n=== {s.name}")
    r = subprocess.run([sys.executable, "-W", "ignore", str(s)], cwd=HERE)
    if r.returncode:
        sys.exit(f"{s.name} failed (exit {r.returncode})")
    print(f"    ({time.time() - t:.0f}s)")
print("\nAll done. Figures in results/figures, tables in results/tables.")
