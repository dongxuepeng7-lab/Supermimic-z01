"""Exploratory high-force block with an independent 0 N control."""
import sys
from pathlib import Path
import robustness

if __name__ == "__main__":
    if "--mode" in sys.argv or "--out" in sys.argv:
        raise SystemExit("This block writes to logs/z01_robustness/ivg_high and is push-only.")
    out = Path("logs/z01_robustness/ivg_high")
    out.mkdir(exist_ok=True, parents=True)
    robustness.FORCES = [0, 200, 300, 400]
    spec = out / "block.txt"
    plan = f"forces_N={robustness.FORCES}\nscript={robustness.sha(__file__)}\n"
    if spec.exists() and spec.read_text() != plan:
        raise SystemExit("Existing extension has a different protocol.")
    spec.write_text(plan)
    sys.argv.extend(["--mode", "push", "--out", str(out)])
    robustness.main()
