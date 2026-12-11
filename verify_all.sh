#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "========================================================================="
echo "  sqisign2d-theta: Full End-to-End Verification Suite (Lean 4 + Rust + Py)"
echo "========================================================================="

echo "[1/4] Auditing Lean 4 files for zero sorry / zero native_decide / zero custom axioms..."
for f in "$ROOT/lean/SQIsign2DTheta.lean" "$ROOT/lean/Theta4DIsogeny.lean"; do
  python3 -c '
import re, sys
src = open(sys.argv[1]).read()
src = re.sub(r"/-[\s\S]*?-/", "", src)
src = re.sub(r"--.*", "", src)
bad = re.findall(r"\b(sorry|admit|native_decide|axiom)\b", src)
if bad:
    print("FAIL:", sys.argv[1], "forbidden token(s):", bad)
    sys.exit(1)
' "$f"
done
echo "  PASS: 0 sorry, 0 admit, 0 native_decide, 0 custom axioms across both Lean 4 files."

echo "[2/4] Verifying strict #![no_std] Rust library build..."
(cd "$ROOT/rust" && cargo check --no-default-features --lib)
echo "  PASS: no_std build clean."

echo "[3/4] Running Rust verification & Apple Silicon benchmarks (--release)..."
(cd "$ROOT/rust" && RUSTFLAGS="-C target-cpu=native" cargo run --release)

echo "[4/4] Running Lean 4.36 formal verification (2D + 4D = 37 theorems) & independent Python oracle..."
/opt/homebrew/bin/lean "$ROOT/lean/SQIsign2DTheta.lean"
/opt/homebrew/bin/lean "$ROOT/lean/Theta4DIsogeny.lean"
python3 "$ROOT/scripts/verify_dmpr_kani.py"

echo "========================================================================="
echo "  ALL SQISIGN2D VERIFICATION CHECKS PASSED!"
echo "========================================================================="
