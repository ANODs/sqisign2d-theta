# `sqisign2d-theta`: Lean 4–Verified, Strictly Constant-Time `#![no_std]` Rust 2D & 4D Theta Isogeny Engine for NIST SQIsign (Levels I / III / V, Round 2 & Round 3)

**Author:** Timofei Timoshkin

A self-contained, zero-dependency, memory-safe `#![no_std]` Rust implementation and standalone Lean 4.36 formal verification suite targeting the two primary adoption hurdles flagged for **SQIsign** in **NIST IR 8610** (May 2026, Round 3 Additional Digital Signatures):
1. **Extreme mathematical & implementation complexity** (gluing, generic $(2,2)$- and 4D $(2,2,2,2)$-isogenies, splitting, and edge-case bugs such as uninitialized codomain state in C reference code);
2. **Side-channel resistance & constant-time execution** on embedded / ARM64 / `no_std` targets.

---

## Verified Milestone M1 Results (Apple M4 Pro, Pure Safe Rust, Zero Assembly, Zero Heap Alloc)

### 1. Standalone Lean 4.36 Formal Verification (37 Theorems, 0 `sorry`, Zero Mathlib)
All 37 public theorems compile cleanly with Lean 4.36 (`0 sorry`, `0 admit`, `0 native_decide`, `0 warnings`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`):
- **`lean/SQIsign2DTheta.lean` (29 theorems):** 2D Hadamard & Weil 2-torsion duality, branchless `S1`/`S2` alignment laws, exact dual-isogeny factorization $\widehat{\Phi}\circ\tilde{\Phi} = \texttt{theta\_double}$, DMPR kernel invariance & codomain ratios, exact algebraic collapse of the Göpel–Kummer quartic to the double Segre quadric $-(a_1^4-b_1^4)(a_2^4-b_2^4)\,d_G d_H\,(x_0 x_3 - x_1 x_2)^2$, DMPR gluing zero-dual-coordinate & zero-inversion recovery, $D_{12}$ splitting normalization, 1D theta $\leftrightarrow$ Montgomery `xDBL` equivalence, NIST R2/R3 prime identities, and inversion-free `Fp2::sqrt_ct` soundness.
- **`lean/Theta4DIsogeny.lean` (8 theorems):** 4D Walsh–Hadamard involution $H_4(H_4(x)) = 16x$, 4D tensor-product separability $H_4(u\otimes v)=H_2(u)\otimes H_2(v)$, 16-coordinate projective inverse exactness, 16-element isotropic kernel invariance ($Z_1,\dots,Z_4$), 4D dual-isogeny factorization $\widehat{\Phi}_4\circ\tilde{\Phi}_4 = \texttt{theta4\_double}$, 4D null-point preservation, and NIST Level III (`p376_65`) & Level V (`p500_27`) Montgomery/addition-chain prime identities.

### 2. Constant-Time `#![no_std]` Rust Engine Benchmarks (`rust/`)
Specialized Montgomery reduction exploiting $p = M_{\text{top}} \cdot 2^{64(N-1)} - 1$ reduces reduction multiplications from $N^2$ to $N$ (**4 vs 16** for L1 R2; **6 vs 36** for L1 R3 & L3; **8 vs 64** for L5), paired with zero-heap-allocation balanced $O(e\log e)$ chains and 4D $(2,2,2,2)$-isogenies:

| NIST Parameter Set (Apple M4 Pro, pure safe Rust) | `Fp::mul` | `Fp2::sqrt_ct` (`0I`) | `theta2_double` | **Full 2D Kani Chain (BALANCED, CT)** | Speedup vs naive $O(e^2)$ | **4D `theta4_double` / `isog4_eval`** |
|---|---:|---:|---:|---:|---:|---:|
| **R2 L1:** `p248_5 = 5·2^248 - 1` (251b, 4 limbs) | `15.70 ns` | `8.82 µs` | `563.5 ns` | **`1.01 ms`** (`e=124`, 986 ch/s) | **8.48×** | `2.50 µs` / `1.48 µs` |
| **R3 L1:** `p324_3 = 3·2^324 - 1` (326b, 6 limbs) | `24.46 ns` | `26.32 µs` | `1.01 µs` | **`2.48 ms`** (`e=162`, 403 ch/s) | **10.72×** | `4.74 µs` / `2.74 µs` |
| **L3:** `p376_65 = 65·2^376 - 1` (383b, 6 limbs) | `23.96 ns` | `28.98 µs` | `1.02 µs` | **`2.95 ms`** (`e=188`, 339 ch/s) | **12.08×** | `4.58 µs` / `2.70 µs` |
| **L5:** `p500_27 = 27·2^500 - 1` (505b, 8 limbs) | `44.38 ns` | `69.16 µs` | `2.11 µs` | **`8.50 ms`** (`e=250`, 118 ch/s) | **15.65×** | `9.07 µs` / `5.11 µs` |

Every full chain (`e = 124, 162, 188, 250`) is verified end-to-end via **Kani's Lemma** ($E_0 \times E_3 \to \text{gluing} \to (e-1)\text{ DMPR steps} \to D_{12}\text{ split} \to E_0 \times E_3$) and cross-checked by the independent Python oracle `scripts/verify_dmpr_kani.py`.

---

## Single-Command Reproduction

```bash
./verify_all.sh
```
