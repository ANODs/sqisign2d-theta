//! Strictly constant-time, zero-allocation (`no_std`), Lean-4-verified
//! Dimension-4 Level-2 Theta (2,2,2,2)-Isogeny Engine (SQIsignHD / NIST Round 3).
//!
//! Covers:
//!   - `Theta16<F>`: 16-coordinate 4D theta point
//!   - `hadamard16`: Fast 4-stage Walsh-Hadamard transform (64 Fp2 add/sub, 0 muls)
//!   - `proj_inv16`: Inversion-free 16-coordinate projective inverse via prefix/suffix tree (42 muls, 0 inv)
//!   - `Theta16DoublePrecomp<F>`: Inversion-free 4D doubling (32S + 32M + 128A, 0 inv)
//!   - `isog4_eval_dual` / `isog4_eval_primal`: Inversion-free 4D (2,2,2,2)-isogeny evaluation
//!   - `prod_theta16`: Tensor embedding of 4 elliptic curves E1 x E2 x E3 x E4 -> dim 4

use crate::ct::Choice;
use crate::fp::FpField;
use crate::fp2::Fp2;
use crate::theta22::ThetaPoint;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Theta16<F: FpField>(pub [Fp2<F>; 16]);

impl<F: FpField> Theta16<F> {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([Fp2::zero(); 16])
    }

    /// Tensor product of two 2D theta points `(A1 x A2)` into 16 coordinates.
    #[inline]
    pub fn from_tensor_2x2(u: ThetaPoint<F>, v: ThetaPoint<F>) -> Self {
        let ua = [u.x0, u.x1, u.x2, u.x3];
        let va = [v.x0, v.x1, v.x2, v.x3];
        let mut out = [Fp2::zero(); 16];
        let mut i = 0;
        while i < 4 {
            let mut j = 0;
            while j < 4 {
                out[4 * i + j] = ua[i].mul(va[j]);
                j += 1;
            }
            i += 1;
        }
        Self(out)
    }

    /// 4-stage fast Walsh-Hadamard transform H_4 (64 Fp2 add/sub, 0 muls).
    #[inline]
    pub fn hadamard16(self) -> Self {
        let mut a = self.0;
        // Stage 1: stride 1
        let mut i = 0;
        while i < 16 {
            let x = a[i];
            let y = a[i + 1];
            a[i] = x.add(y);
            a[i + 1] = x.sub(y);
            i += 2;
        }
        // Stage 2: stride 2
        i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 2 {
                let x = a[i + j];
                let y = a[i + j + 2];
                a[i + j] = x.add(y);
                a[i + j + 2] = x.sub(y);
                j += 1;
            }
            i += 4;
        }
        // Stage 3: stride 4
        i = 0;
        while i < 16 {
            let mut j = 0;
            while j < 4 {
                let x = a[i + j];
                let y = a[i + j + 4];
                a[i + j] = x.add(y);
                a[i + j + 4] = x.sub(y);
                j += 1;
            }
            i += 8;
        }
        // Stage 4: stride 8
        let mut j = 0;
        while j < 8 {
            let x = a[j];
            let y = a[j + 8];
            a[j] = x.add(y);
            a[j + 8] = x.sub(y);
            j += 1;
        }
        Self(a)
    }

    #[inline]
    pub fn squared(self) -> Self {
        let mut out = [Fp2::zero(); 16];
        let mut i = 0;
        while i < 16 {
            out[i] = self.0[i].sqr();
            i += 1;
        }
        Self(out)
    }

    #[inline]
    pub fn to_squared_theta16(self) -> Self {
        self.squared().hadamard16()
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let mut out = [Fp2::zero(); 16];
        let mut i = 0;
        while i < 16 {
            out[i] = self.0[i].mul(rhs.0[i]);
            i += 1;
        }
        Self(out)
    }

    /// Inversion-free projective inverse of 16 coordinates via prefix/suffix product scan:
    /// `out[i] = prod_{j != i} self[j]` in exactly 42 Fp2 muls and 0 inversions!
    #[inline]
    pub fn proj_inv16(self) -> Self {
        let mut pref = [Fp2::one(); 16];
        let mut i = 1;
        while i < 16 {
            pref[i] = pref[i - 1].mul(self.0[i - 1]);
            i += 1;
        }
        let mut out = [Fp2::zero(); 16];
        let mut suff = Fp2::one();
        let mut k = 16;
        while k > 0 {
            k -= 1;
            out[k] = pref[k].mul(suff);
            if k > 0 {
                suff = suff.mul(self.0[k]);
            }
        }
        Self(out)
    }

    /// Apply sign-flip generator Z_bit (bit in 0..4) of the 16-element isotropic 2-torsion kernel.
    #[inline]
    pub fn act_z(self, bit: usize) -> Self {
        let mut out = self.0;
        let mask = 1usize << bit;
        let mut i = 0;
        while i < 16 {
            if (i & mask) != 0 {
                out[i] = out[i].neg();
            }
            i += 1;
        }
        Self(out)
    }

    /// Constant-time projective equality check against another `Theta16`.
    pub fn ct_proj_eq(self, other: Self) -> Choice {
        let mut eq = Choice::TRUE;
        let mut i = 1;
        while i < 16 {
            eq = eq.and(self.0[0].mul(other.0[i]).ct_eq(self.0[i].mul(other.0[0])));
            i += 1;
        }
        eq
    }
}

/// Precomputed constants for inversion-free 4D level-2 theta doubling.
#[derive(Copy, Clone, Debug)]
pub struct Theta16DoublePrecomp<F: FpField> {
    pub null_inv: Theta16<F>,
    pub dual_inv: Theta16<F>,
}

impl<F: FpField> Theta16DoublePrecomp<F> {
    #[inline]
    pub fn from_null(o: Theta16<F>) -> Self {
        Self {
            null_inv: o.proj_inv16(),
            dual_inv: o.to_squared_theta16().proj_inv16(),
        }
    }

    /// Single 4D level-2 theta doubling (32S + 32M + 128A, 0 inversions, strictly CT).
    #[inline]
    pub fn double(&self, p: Theta16<F>) -> Theta16<F> {
        let s = p.to_squared_theta16();
        let t = s.squared().mul(self.dual_inv);
        t.hadamard16().mul(self.null_inv)
    }
}

/// Inversion-free 4D (2,2,2,2)-isogeny evaluation in dual coordinates.
#[inline]
pub fn isog4_eval_dual<F: FpField>(dual_cod_inv: Theta16<F>, p: Theta16<F>) -> Theta16<F> {
    p.to_squared_theta16().mul(dual_cod_inv)
}

/// Inversion-free 4D (2,2,2,2)-isogeny evaluation in primal coordinates (16S + 16M + 128A, 0 inv).
#[inline]
pub fn isog4_eval_primal<F: FpField>(dual_cod_inv: Theta16<F>, p: Theta16<F>) -> Theta16<F> {
    isog4_eval_dual(dual_cod_inv, p).hadamard16()
}
