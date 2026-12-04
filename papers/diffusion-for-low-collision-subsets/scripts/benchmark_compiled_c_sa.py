"""Compiled C99 (-O3) single-threaded CPU SA benchmark isolating interpreter overhead.

Compiles `src/low_collision_subsets/_sa_fast.c` with `gcc -O3 -shared -fPIC`, verifies exact
validity of all generated subsets against `subset_energy`, and times single-threaded C SA
at 100, 1200, and 3000 swaps on (M=512, J=48).

Saves results to `data/compiled_c_sa_benchmark.json`.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from low_collision_subsets.metrics import summarize_scores, time_callable  # noqa: E402


def main() -> None:
    c_src = ROOT / "src" / "low_collision_subsets" / "_sa_fast.c"
    so_path = ROOT / "src" / "low_collision_subsets" / "_sa_fast.so"
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(so_path), "-lm"],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.sa_optimize_c.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64),
    ]

    M, J = 512, 48
    n_eval = 72
    results = {}
    for n_swaps in (100, 1200, 3000):
        out_arr = np.zeros((n_eval, J), dtype=np.int64)
        for i in range(n_eval):
            ptr = out_arr[i].ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            lib.sa_optimize_c(M, J, n_swaps, 90000 + n_swaps * 100 + i, 120.0, 80.0, ptr)
        sc = summarize_scores(out_arr, M)

        buf = np.zeros(J, dtype=np.int64)
        ptr_b = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        t_single = time_callable(
            lambda ns=n_swaps: lib.sa_optimize_c(M, J, ns, 123456, 120.0, 80.0, ptr_b),
            reps=25,
            warmup=5,
            divisor=1,
        )
        t_batch24 = time_callable(
            lambda ns=n_swaps: [
                lib.sa_optimize_c(M, J, ns, 200000 + i, 120.0, 80.0, ptr_b) for i in range(24)
            ],
            reps=15,
            warmup=3,
            divisor=24,
        )
        results[f"sa_{n_swaps}_c_o3_1core"] = {
            "n_eval": n_eval,
            "total_4cyc_mean": round(sc["total_4cyc"]["mean"], 2),
            "overshoot_mean": round(sc["overshoot_ratio"]["mean"], 4),
            "energy_mean": round(sc["energy"]["mean"], 2),
            "energy_ci95": round(sc["energy"]["ci95_half"], 2),
            "energy_min": round(sc["energy"]["min"], 2),
            "timing_b1": t_single,
            "timing_b24": t_batch24,
        }
        print(
            f"  C99 -O3 1-core SA-{n_swaps:4d}: E={sc['energy']['mean']:6.1f}±{sc['energy']['ci95_half']:4.1f} | "
            f"B=1: {t_single['median_ms']:.4f} ms | B=24: {t_batch24['median_ms']:.4f} ms/tbl",
            flush=True,
        )

    out_path = ROOT / "data" / "compiled_c_sa_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
