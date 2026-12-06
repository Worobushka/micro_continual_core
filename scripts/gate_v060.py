#!/usr/bin/env python3
"""Master Verification Gate for MicroContinualCore v0.6.0 (Stage 6)."""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(idx: int, name: str, cmd: list[str]) -> float:
    print(f"\n=== [{idx}] {name} ===")
    print(f"$ {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"[FAIL] [{idx}] {name} exited with {proc.returncode} ({dt:.2f}s)")
        sys.exit(proc.returncode)
    print(f"[PASS] [{idx}] {name} ({dt:.2f}s)")
    return dt


def main():
    steps = [
        ("Audit v0.6.0 Invariants (17/17 core modules)", [sys.executable, "scripts/audit_v060_invariants.py"]),
        ("axiom_zero unit tests", ["cargo", "test", "-p", "axiom_zero"]),
        ("Clippy workspace correctness & suspicious", ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "clippy::correctness", "-D", "clippy::suspicious"]),
        ("Clippy strict -D warnings on mcc_ffi", ["cargo", "clippy", "--no-deps", "-p", "mcc_ffi", "--all-targets", "--", "-D", "warnings"]),
        ("wasm32 no_std check (default)", ["cargo", "check", "-p", "micro_continual_core", "--lib", "--no-default-features", "--target", "wasm32-unknown-unknown"]),
        ("wasm32 no_std check (strict_deterministic)", ["cargo", "check", "-p", "micro_continual_core", "--lib", "--no-default-features", "--features", "strict_deterministic", "--target", "wasm32-unknown-unknown"]),
        ("Lean 4 Formal Proofs (76/76 theorems, 0 axioms)", ["lean", "proofs/MicroContinualCoreProofs.lean"]),
        ("Workspace tests (debug)", ["cargo", "test", "--workspace"]),
        ("Workspace tests (release + 1M fuzz stress)", ["cargo", "test", "--workspace", "--release"]),
        ("Strict-deterministic release verification suites", ["cargo", "test", "--release", "--features", "strict_deterministic", "--lib", "--test", "independent_verification_v060", "--test", "zero_alloc_unified"]),
        ("Build release mcc_ffi C-ABI shared library", ["cargo", "build", "--release", "-p", "mcc_ffi"]),
        ("Python ctypes FFI self-test", [sys.executable, "scripts/mcc_python.py", "--self-test"]),
        ("Export Stage 6 external oracle streams", ["cargo", "run", "--release", "--bin", "export_oracle_streams"]),
        ("Verify external numpy/sklearn kernel & metric oracle (<1e-5)", [sys.executable, "scripts/verify_external_oracle.py"]),
        ("Generate repo symbol index (target/audit_index.md)", [sys.executable, "scripts/gen_repo_index.py"]),
    ]

    timings = []
    t_all = time.perf_counter()
    for i, (name, cmd) in enumerate(steps, start=1):
        dt = run_step(i, name, cmd)
        timings.append((i, name, dt))

    total_dt = time.perf_counter() - t_all
    print("\n================ GATE v0.6.0 SUMMARY ================")
    for i, name, dt in timings:
        print(f"  [PASS] {i:2d}. {name:52s} {dt:6.2f}s")
    print(f"ALL {len(steps)} CHECKS PASSED IN {total_dt:.2f}s.")


if __name__ == "__main__":
    main()
