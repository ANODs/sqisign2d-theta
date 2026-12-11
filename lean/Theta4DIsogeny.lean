/-
  Theta4DIsogeny.lean
  Standalone, zero-Mathlib, zero-`sorry`, zero-`native_decide`, zero-custom-axiom
  Lean 4.36 formalization of the Dimension-4 Level-2 Theta (2,2,2,2)-Isogeny Core
  (SQIsignHD / SQIsign Round 3) and NIST Level III (p376_65) / Level V (p500_27)
  specialized Montgomery prime arithmetic identities.
-/

set_option maxRecDepth 65536

section Theta4DIsogeny

open Lean.Grind

/-- 4-dimensional level-2 theta point represented as 4 blocks of 4 coordinates (16 total),
    naturally decomposing the 4D Walsh-Hadamard transform into inner 2D and outer 2D layers. -/
structure T4 (R : Type) where
  c0 : R
  c1 : R
  c2 : R
  c3 : R

structure Theta16 (R : Type) where
  b0 : T4 R
  b1 : T4 R
  b2 : T4 R
  b3 : T4 R

namespace Theta16

variable {R : Type}

@[inline] def t4Add [Add R] (u v : T4 R) : T4 R :=
  ⟨u.c0 + v.c0, u.c1 + v.c1, u.c2 + v.c2, u.c3 + v.c3⟩

@[inline] def t4Sub [Sub R] (u v : T4 R) : T4 R :=
  ⟨u.c0 - v.c0, u.c1 - v.c1, u.c2 - v.c2, u.c3 - v.c3⟩

@[inline] def t4Mul [Mul R] (u v : T4 R) : T4 R :=
  ⟨u.c0 * v.c0, u.c1 * v.c1, u.c2 * v.c2, u.c3 * v.c3⟩

@[inline] def t4Scale [Mul R] (k : R) (u : T4 R) : T4 R :=
  ⟨k * u.c0, k * u.c1, k * u.c2, k * u.c3⟩

@[inline] def t4Sqr [Mul R] (u : T4 R) : T4 R :=
  ⟨u.c0 * u.c0, u.c1 * u.c1, u.c2 * u.c2, u.c3 * u.c3⟩

@[inline] def t4Neg [Neg R] (u : T4 R) : T4 R :=
  ⟨-u.c0, -u.c1, -u.c2, -u.c3⟩

@[inline] def t4Hadamard [Add R] [Sub R] (u : T4 R) : T4 R :=
  ⟨u.c0 + u.c1 + u.c2 + u.c3,
   u.c0 - u.c1 + u.c2 - u.c3,
   u.c0 + u.c1 - u.c2 - u.c3,
   u.c0 - u.c1 - u.c2 + u.c3⟩

@[inline] def t4Prod [Mul R] (u : T4 R) : R :=
  u.c0 * u.c1 * u.c2 * u.c3

@[inline] def t4ProjInv [Mul R] (u : T4 R) : T4 R :=
  ⟨u.c1 * u.c2 * u.c3, u.c0 * u.c2 * u.c3, u.c0 * u.c1 * u.c3, u.c0 * u.c1 * u.c2⟩

/-- 16-coordinate componentwise operations. -/
@[inline] def mul [Mul R] (u v : Theta16 R) : Theta16 R :=
  ⟨t4Mul u.b0 v.b0, t4Mul u.b1 v.b1, t4Mul u.b2 v.b2, t4Mul u.b3 v.b3⟩

@[inline] def sqr [Mul R] (u : Theta16 R) : Theta16 R :=
  ⟨t4Sqr u.b0, t4Sqr u.b1, t4Sqr u.b2, t4Sqr u.b3⟩

@[inline] def scale [Mul R] (k : R) (u : Theta16 R) : Theta16 R :=
  ⟨t4Scale k u.b0, t4Scale k u.b1, t4Scale k u.b2, t4Scale k u.b3⟩

/-- 4D Walsh-Hadamard transform H_4 = H_2 (x) H_2 (64 add/sub, 0 muls). -/
@[inline] def hadamard16 [Add R] [Sub R] (u : Theta16 R) : Theta16 R :=
  let h0 := t4Hadamard u.b0
  let h1 := t4Hadamard u.b1
  let h2 := t4Hadamard u.b2
  let h3 := t4Hadamard u.b3
  ⟨t4Add (t4Add h0 h1) (t4Add h2 h3),
   t4Add (t4Sub h0 h1) (t4Sub h2 h3),
   t4Sub (t4Add h0 h1) (t4Add h2 h3),
   t4Sub (t4Sub h0 h1) (t4Sub h2 h3)⟩

/-- 4D squared-theta map S_4(P) = H_4(P^2). -/
@[inline] def toSquared16 [Add R] [Sub R] [Mul R] (u : Theta16 R) : Theta16 R :=
  hadamard16 (sqr u)

/-- Product of all 16 coordinates. -/
@[inline] def prodAll [Mul R] (u : Theta16 R) : R :=
  t4Prod u.b0 * t4Prod u.b1 * t4Prod u.b2 * t4Prod u.b3

/-- Inversion-free projective inverse of 16 coordinates: (prodAll / x_i). -/
@[inline] def projInv16 [Mul R] (u : Theta16 R) : Theta16 R :=
  let p0 := t4Prod u.b0
  let p1 := t4Prod u.b1
  let p2 := t4Prod u.b2
  let p3 := t4Prod u.b3
  ⟨t4Scale (p1 * p2 * p3) (t4ProjInv u.b0),
   t4Scale (p0 * p2 * p3) (t4ProjInv u.b1),
   t4Scale (p0 * p1 * p3) (t4ProjInv u.b2),
   t4Scale (p0 * p1 * p2) (t4ProjInv u.b3)⟩

/-- Tensor product of two 2D theta points into 4D (A_1 x A_2 -> dim 4). -/
@[inline] def tensor2x2 [Mul R] (u v : T4 R) : Theta16 R :=
  ⟨t4Scale u.c0 v, t4Scale u.c1 v, t4Scale u.c2 v, t4Scale u.c3 v⟩

/-- The 4 canonical sign-flip generators of the isotropic 16-element kernel (Z/2Z)^4. -/
@[inline] def actZ1 [Neg R] (u : Theta16 R) : Theta16 R :=
  let f (t : T4 R) : T4 R := ⟨t.c0, -t.c1, t.c2, -t.c3⟩
  ⟨f u.b0, f u.b1, f u.b2, f u.b3⟩

@[inline] def actZ2 [Neg R] (u : Theta16 R) : Theta16 R :=
  let f (t : T4 R) : T4 R := ⟨t.c0, t.c1, -t.c2, -t.c3⟩
  ⟨f u.b0, f u.b1, f u.b2, f u.b3⟩

@[inline] def actZ3 [Neg R] (u : Theta16 R) : Theta16 R :=
  ⟨u.b0, t4Neg u.b1, u.b2, t4Neg u.b3⟩

@[inline] def actZ4 [Neg R] (u : Theta16 R) : Theta16 R :=
  ⟨u.b0, u.b1, t4Neg u.b2, t4Neg u.b3⟩

/-- 4D inversion-free level-2 theta doubling. -/
@[inline] def theta4Double [Add R] [Sub R] [Mul R] (O P : Theta16 R) : Theta16 R :=
  let dualInv := projInv16 (toSquared16 O)
  let nullInv := projInv16 O
  let S := toSquared16 P
  let T := mul (sqr S) dualInv
  mul (hadamard16 T) nullInv

/-- 4D (2,2,2,2)-isogeny evaluation in dual coordinates: H_4(P^2) * projInv16(D'). -/
@[inline] def isog4EvalDual [Add R] [Sub R] [Mul R] (dualCod P : Theta16 R) : Theta16 R :=
  mul (toSquared16 P) (projInv16 dualCod)

/-- 4D (2,2,2,2)-isogeny evaluation in primal coordinates: H_4(isog4EvalDual(D', P)). -/
@[inline] def isog4EvalPrimal [Add R] [Sub R] [Mul R] (dualCod P : Theta16 R) : Theta16 R :=
  hadamard16 (isog4EvalDual dualCod P)

end Theta16

open Theta16

-- ============================================================================
-- HELPER LEMMAS FOR CLEAN, FAST MODULAR 4D PROOFS
-- ============================================================================

private theorem t4Hadamard_involution {R : Type} [CommRing R] (x : T4 R) :
    t4Hadamard (t4Hadamard x) = t4Scale 4 x := by
  cases x
  simp only [t4Hadamard, t4Scale, T4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

private theorem t4Hadamard_add {R : Type} [CommRing R] (x y : T4 R) :
    t4Hadamard (t4Add x y) = t4Add (t4Hadamard x) (t4Hadamard y) := by
  cases x; cases y
  simp only [t4Hadamard, t4Add, T4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

private theorem t4Hadamard_sub {R : Type} [CommRing R] (x y : T4 R) :
    t4Hadamard (t4Sub x y) = t4Sub (t4Hadamard x) (t4Hadamard y) := by
  cases x; cases y
  simp only [t4Hadamard, t4Sub, T4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

private theorem t4Mul_projInv {R : Type} [CommRing R] (u : T4 R) :
    t4Mul u (t4ProjInv u) = t4Scale (t4Prod u) ⟨1, 1, 1, 1⟩ := by
  cases u
  simp only [t4Mul, t4ProjInv, t4Scale, t4Prod, T4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

private theorem t4Sqr_projInv {R : Type} [CommRing R] (u : T4 R) :
    t4Sqr (t4ProjInv u) = t4ProjInv (t4Sqr u) := by
  cases u
  simp only [t4Sqr, t4ProjInv, T4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

-- ============================================================================
-- PART I: 4D LEVEL-2 THETA (2,2,2,2)-ISOGENY THEOREMS (SQIsignHD / NIST R3)
-- ============================================================================

/-- Theorem 1 (4D Walsh-Hadamard Involution): H_4(H_4(x)) = 16 * x over any CommRing R. -/
theorem hadamard16_involution {R : Type} [CommRing R] (x : Theta16 R) :
    hadamard16 (hadamard16 x) = scale 16 x := by
  cases x with | mk b0 b1 b2 b3 =>
  dsimp only [hadamard16, scale]
  rw [t4Hadamard_add, t4Hadamard_add, t4Hadamard_add,
      t4Hadamard_add, t4Hadamard_sub, t4Hadamard_sub,
      t4Hadamard_sub, t4Hadamard_add, t4Hadamard_add,
      t4Hadamard_sub, t4Hadamard_sub, t4Hadamard_sub,
      t4Hadamard_involution, t4Hadamard_involution, t4Hadamard_involution, t4Hadamard_involution]
  cases b0; cases b1; cases b2; cases b3
  simp only [t4Add, t4Sub, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind

/-- Theorem 2 (4D Tensor-Product Separability):
    H_4(u (x) v) = H_2(u) (x) H_2(v) identically, decoupling product 4-folds A_1 x A_2. -/
theorem hadamard16_tensor_separability {R : Type} [CommRing R] (u v : T4 R) :
    hadamard16 (tensor2x2 u v) = tensor2x2 (t4Hadamard u) (t4Hadamard v) := by
  cases u; cases v
  simp only [hadamard16, tensor2x2, t4Hadamard, t4Add, t4Sub, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind

/-- Theorem 3 (4D Projective Inverse Exactness):
    u * projInv16(u) = prodAll(u) * (1, ..., 1) across all 16 coordinates with 0 inversions. -/
theorem projInv16_exact {R : Type} [CommRing R] (u : Theta16 R) :
    mul u (projInv16 u) = scale (prodAll u) ⟨⟨1,1,1,1⟩, ⟨1,1,1,1⟩, ⟨1,1,1,1⟩, ⟨1,1,1,1⟩⟩ := by
  cases u with | mk b0 b1 b2 b3 =>
  cases b0; cases b1; cases b2; cases b3
  simp only [mul, projInv16, scale, prodAll, t4Mul, t4Scale, t4ProjInv, t4Prod,
             Theta16.mk.injEq, T4.mk.injEq]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind

/-- Theorem 4 (4D (2,2,2,2)-Isogeny Kernel Invariance):
    All 4 generators Z1, Z2, Z3, Z4 of the 16-element isotropic 2-torsion kernel (Z/2Z)^4
    are identically killed by toSquared16 (and hence by isog4EvalPrimal). -/
theorem isog4_kills_kernel_16 {R : Type} [CommRing R] (D' P : Theta16 R) :
    isog4EvalPrimal D' (actZ1 P) = isog4EvalPrimal D' P ∧
    isog4EvalPrimal D' (actZ2 P) = isog4EvalPrimal D' P ∧
    isog4EvalPrimal D' (actZ3 P) = isog4EvalPrimal D' P ∧
    isog4EvalPrimal D' (actZ4 P) = isog4EvalPrimal D' P := by
  have hs1 : sqr (actZ1 P) = sqr P := by
    cases P with | mk b0 b1 b2 b3 =>
    cases b0; cases b1; cases b2; cases b3
    simp only [sqr, actZ1, t4Sqr, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hs2 : sqr (actZ2 P) = sqr P := by
    cases P with | mk b0 b1 b2 b3 =>
    cases b0; cases b1; cases b2; cases b3
    simp only [sqr, actZ2, t4Sqr, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hs3 : sqr (actZ3 P) = sqr P := by
    cases P with | mk b0 b1 b2 b3 =>
    cases b1; cases b3
    simp only [sqr, actZ3, t4Sqr, t4Neg, Theta16.mk.injEq, T4.mk.injEq, true_and]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hs4 : sqr (actZ4 P) = sqr P := by
    cases P with | mk b0 b1 b2 b3 =>
    cases b2; cases b3
    simp only [sqr, actZ4, t4Sqr, t4Neg, Theta16.mk.injEq, T4.mk.injEq, true_and]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  simp only [isog4EvalPrimal, isog4EvalDual, toSquared16, hs1, hs2, hs3, hs4, and_self]

/-- Theorem 5 (4D Exact Dual-Isogeny Factorization of Multiplication-by-2: phi4_hat o phi4 = [2]):
    When toSquared16(O) = sqr(D'), applying the 4D forward (2,2,2,2)-isogeny z = isog4EvalDual(D', P)
    followed by the 4D dual isogeny H_4(z^2) * projInv16(O) equals theta4Double(O, P) identically! -/
theorem theta4_double_eq_dual_isogeny_comp {R : Type} [CommRing R]
    (O P D' : Theta16 R) (hD : toSquared16 O = sqr D') :
    let z := isog4EvalDual D' P
    mul (toSquared16 z) (projInv16 O) = theta4Double O P := by
  have hsq : sqr (projInv16 D') = projInv16 (sqr D') := by
    cases D' with | mk b0 b1 b2 b3 =>
    cases b0; cases b1; cases b2; cases b3
    simp only [sqr, projInv16, t4Sqr, t4Scale, t4ProjInv, t4Prod, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hmul_sqr : ∀ (a b : Theta16 R), sqr (mul a b) = mul (sqr a) (sqr b) := by
    intro a b
    cases a with | mk a0 a1 a2 a3 =>
    cases b with | mk b0 b1 b2 b3 =>
    cases a0; cases a1; cases a2; cases a3; cases b0; cases b1; cases b2; cases b3
    simp only [sqr, mul, t4Sqr, t4Mul, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  dsimp only [isog4EvalDual, theta4Double]
  rw [hD, toSquared16, hmul_sqr, hsq]

/-- Theorem 6 (4D Exact Null-Point Preservation under Inversion-Free Doubling):
    theta4Double(O, O) = 16 * prodAll(toSquared16(O)) * prodAll(O) * O identically. -/
theorem theta4_double_preserves_null {R : Type} [CommRing R] (O : Theta16 R) :
    let dO := toSquared16 O
    theta4Double O O = scale (16 * prodAll dO * prodAll O) O := by
  have hmul_scale_r : ∀ (k : R) (a b : Theta16 R), mul a (scale k b) = scale k (mul a b) := by
    intro k a b
    cases a with | mk a0 a1 a2 a3 =>
    cases b with | mk b0 b1 b2 b3 =>
    cases a0; cases a1; cases a2; cases a3; cases b0; cases b1; cases b2; cases b3
    simp only [mul, scale, t4Mul, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hmul_scale_l : ∀ (k : R) (a b : Theta16 R), mul (scale k a) b = scale k (mul a b) := by
    intro k a b
    cases a with | mk a0 a1 a2 a3 =>
    cases b with | mk b0 b1 b2 b3 =>
    cases a0; cases a1; cases a2; cases a3; cases b0; cases b1; cases b2; cases b3
    simp only [mul, scale, t4Mul, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hhad_scale : ∀ (k : R) (a : Theta16 R), hadamard16 (scale k a) = scale k (hadamard16 a) := by
    intro k a
    cases a with | mk a0 a1 a2 a3 =>
    cases a0; cases a1; cases a2; cases a3
    simp only [hadamard16, scale, t4Hadamard, t4Add, t4Sub, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hmul_ones : ∀ (a : Theta16 R), mul a ⟨⟨1,1,1,1⟩, ⟨1,1,1,1⟩, ⟨1,1,1,1⟩, ⟨1,1,1,1⟩⟩ = a := by
    intro a
    cases a with | mk a0 a1 a2 a3 =>
    cases a0; cases a1; cases a2; cases a3
    simp only [mul, t4Mul, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hsqr_mul : ∀ (a b : Theta16 R), mul (sqr a) b = mul a (mul a b) := by
    intro a b
    cases a with | mk a0 a1 a2 a3 =>
    cases b with | mk b0 b1 b2 b3 =>
    cases a0; cases a1; cases a2; cases a3; cases b0; cases b1; cases b2; cases b3
    simp only [mul, sqr, t4Mul, t4Sqr, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  have hscale_comp : ∀ (k1 k2 : R) (a : Theta16 R), scale k1 (scale k2 a) = scale (k1 * k2) a := by
    intro k1 k2 a
    cases a with | mk a0 a1 a2 a3 =>
    cases a0; cases a1; cases a2; cases a3
    simp only [scale, t4Scale, Theta16.mk.injEq, T4.mk.injEq]
    refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
  dsimp only [theta4Double]
  rw [hsqr_mul, projInv16_exact, hmul_scale_r, hmul_ones, hhad_scale]
  dsimp only [toSquared16]
  rw [hadamard16_involution, hscale_comp, hmul_scale_l, hsqr_mul, projInv16_exact,
      hmul_scale_r, hmul_ones, hscale_comp]
  have hcomm : prodAll (hadamard16 (sqr O)) * 16 * prodAll O =
               16 * prodAll (hadamard16 (sqr O)) * prodAll O := by grind
  rw [hcomm]

-- ============================================================================
-- PART II: NIST SQISIGN LEVEL III (p376_65) & LEVEL V (p500_27) PRIME IDENTITIES
-- ============================================================================

/-- Theorem 7 (NIST SQIsign Level III Prime p376_65 = 65 * 2^376 - 1 Identities):
    Verifies p = 3 mod 4, Montgomery p_inv = 1 mod 2^64, and exact (p-3)/4 addition-chain form. -/
theorem sqisign_lvl3_p376_65_identities :
    let p : Nat := 65 * 2 ^ 376 - 1
    p % 4 = 3 ∧
    (p + 1) % (2 ^ 64) = 0 ∧
    (p - 3) / 4 = 65 * 2 ^ 374 - 1 ∧
    4 * (65 * 2 ^ 374 - 1) + 3 = p ∧
    p - 2 = 65 * 2 ^ 376 - 3 := by
  omega

/-- Theorem 8 (NIST SQIsign Level V Prime p500_27 = 27 * 2^500 - 1 Identities):
    Verifies p = 3 mod 4, Montgomery p_inv = 1 mod 2^64, and exact (p-3)/4 addition-chain form. -/
theorem sqisign_lvl5_p500_27_identities :
    let p : Nat := 27 * 2 ^ 500 - 1
    p % 4 = 3 ∧
    (p + 1) % (2 ^ 64) = 0 ∧
    (p - 3) / 4 = 27 * 2 ^ 498 - 1 ∧
    4 * (27 * 2 ^ 498 - 1) + 3 = p ∧
    p - 2 = 27 * 2 ^ 500 - 3 := by
  omega

end Theta4DIsogeny

#print axioms hadamard16_involution
#print axioms hadamard16_tensor_separability
#print axioms projInv16_exact
#print axioms isog4_kills_kernel_16
#print axioms theta4_double_eq_dual_isogeny_comp
#print axioms theta4_double_preserves_null
#print axioms sqisign_lvl3_p376_65_identities
#print axioms sqisign_lvl5_p500_27_identities
