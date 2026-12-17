"""Check BitSIMD estimates after building test-redmin and test-redmax."""

import math
from pathlib import Path
import re
import subprocess


def check(operation):
    executable = Path(__file__).resolve().parent / f"test-{operation}" / f"test-{operation}.out"
    output = subprocess.check_output([executable], text=True)
    if "ALL PASSED!" not in output:
        raise AssertionError(output)

    estimates = {}
    for mode in (operation, f"{operation}_range"):
        row = re.search(
            rf"^\s*{mode}\.uint32\.v\s*:\s+\d+\s+([\d.]+)\s+([\d.]+)",
            output,
            re.MULTILINE,
        )
        if row is None:
            raise AssertionError(f"Missing BitSIMD estimate for {mode}:\n{output}")
        estimates[mode] = tuple(map(float, row.groups()))

    # Both fixtures allocate 65,536 elements and select [12345, 22222).
    # The same per-level cost is charged for 14 levels instead of 16.
    for metric, full, ranged in zip(
        ("latency", "energy"), estimates[operation], estimates[f"{operation}_range"]
    ):
        if full <= 0 or not math.isclose(ranged, full * 14 / 16, abs_tol=1e-6):
            raise AssertionError(f"{operation} {metric}: full={full}, ranged={ranged}")


if __name__ == "__main__":
    for operation in ("redmin", "redmax"):
        check(operation)
