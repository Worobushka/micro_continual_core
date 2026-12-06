#!/usr/bin/env python3
"""Generates a compact symbol + line-range index in `target/audit_index.md`."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "target" / "audit_index.md"

TARGETS = [
    "crates/axiom_zero/src/lib.rs",
    "crates/mcc_ffi/src/lib.rs",
    "src/lib.rs",
    "src/algebra.rs",
    "src/math.rs",
    "src/fixed_point.rs",
    "src/serde_bin.rs",
    "src/fractional_od.rs",
    "src/env_hard_pomdp.rs",
    "src/modular/mod.rs",
    "src/modular/arena.rs",
    "src/modular/config.rs",
    "src/modular/traits.rs",
    "src/modular/input.rs",
    "src/modular/backbone.rs",
    "src/modular/heads.rs",
    "src/modular/kerr_overlay.rs",
    "src/modular/regime.rs",
    "src/modular/engine.rs",
    "tests/zero_alloc_unified.rs",
    "tests/independent_verification_v060.rs",
    "src/bin/bench_step10_continuous_rl.rs",
    "src/bin/bench_m4_kerr_pomdp.rs",
    "src/bin/export_oracle_streams.rs",
    "scripts/mcc_python.py",
    "scripts/verify_external_oracle.py",
    "scripts/gate_v060.py",
    "proofs/MicroContinualCoreProofs.lean",
]

RUST_PAT = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:extern\s+\"C\"\s+)?(?:const\s+)?"
    r"(?:fn|struct|enum|trait|impl(?:<[^>]*>)?|mod)\s+([A-Za-z0-9_:<>\s,]+)"
)
LEAN_PAT = re.compile(r"^\s*(?:theorem|lemma|def|structure|inductive)\s+([A-Za-z0-9_'.]+)")
PY_PAT = re.compile(r"^(?:def|class)\s+([A-Za-z0-9_]+)")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines_out = ["# MicroContinualCore v0.6.0 Audit Index\n"]
    for rel in TARGETS:
        p = ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace").splitlines()
        lines_out.append(f"## `{rel}` ({len(text)} lines)")
        pat = LEAN_PAT if rel.endswith(".lean") else (PY_PAT if rel.endswith(".py") else RUST_PAT)
        hits = []
        for idx, line in enumerate(text, start=1):
            if pat.match(line):
                hits.append(f"- L{idx}: `{line.strip()[:100]}`")
        # Limit huge test sections concisely while keeping every public API/theorem/test
        if len(hits) > 85:
            hits = hits[:40] + [f"- ... ({len(hits) - 80} middle items omitted) ..."] + hits[-40:]
        lines_out.extend(hits)
        lines_out.append("")
    OUT.write_text("\n".join(lines_out), encoding="utf-8")
    print(f"Generated {OUT} ({len(lines_out)} lines)")


if __name__ == "__main__":
    main()
