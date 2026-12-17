"""Verify that CPU benchmarks honor OpenMP's default and explicit thread counts."""

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (
        "PIMbench/axpy/baselines/CPU/axpy.out",
        ["-i", "1024"],
    ),
    (
        "PIMbench/kmeans/baselines/CPU/km.out",
        ["-p", "64", "-k", "4", "-i", "1"],
    ),
    (
        "PIMbench/knn/baselines/CPU/knn.out",
        ["-n", "64", "-m", "4"],
    ),
)


def check_threads(executable, args, environment_threads, expected_threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(environment_threads), OMP_DYNAMIC="FALSE")
    result = subprocess.run(
        [str(ROOT / executable), *args],
        capture_output=True,
        check=True,
        env=env,
        text=True,
        timeout=120,
    )
    expected = f"OpenMP threads configured: {expected_threads}"
    if expected not in result.stdout:
        raise AssertionError(f"{executable}: expected {expected!r}\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    for executable, args in CASES:
        check_threads(executable, args, environment_threads=2, expected_threads=2)
        check_threads(
            executable,
            [*args, "-t", "1"],
            environment_threads=2,
            expected_threads=1,
        )
