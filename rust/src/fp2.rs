//! Constant-time quadratic extension field Fp2 = Fp[i] / (i^2 + 1) for p = 3 mod 4.
//! Features Karatsuba mul (3M), fast squaring (2M), branchless inv, and our Lean-verified
//! inversion-free, branchless Fp2::sqrt (2 Fp exponentiations, 0 inversions, 0 secret branches).

use crate::ct::Choice;
use crate::fp::FpField;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fp2<F: FpField> {
    pub re: F,
    pub im: F,
}

impl<F: FpField> Fp2<F> {
    #[inline(always)]
    pub fn new(re: F, im: F) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self { re: F::zero(), im: F::zero() }
    }

    #[inline(always)]
    pub fn one() -> Self {
        Self { re: F::one(), im: F::zero() }
    }

    #[inline(always)]
    pub fn imag_unit() -> Self {
        Self { re: F::zero(), im: F::one() }
    }

    #[inline(always)]
    pub fn from_fp(re: F) -> Self {
        Self { re, im: F::zero() }
    }

    #[inline(always)]
    pub fn from_u64(v: u64) -> Self {
        Self { re: F::from_u64(v), im: F::zero() }
    }

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        Self { re: F::from_i64(v), im: F::zero() }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self { re: self.re.add(rhs.re), im: self.im.add(rhs.im) }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        Self { re: self.re.sub(rhs.re), im: self.im.sub(rhs.im) }
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self { re: self.re.neg(), im: self.im.neg() }
    }

    #[inline(always)]
    pub fn dbl(self) -> Self {
        Self { re: self.re.dbl(), im: self.im.dbl() }
    }

    #[inline(always)]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: self.im.neg() }
    }

    /// Karatsuba multiplication: 3 Fp muls + 5 Fp add/sub.
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let ac = self.re.mul(rhs.re);
        let bd = self.im.mul(rhs.im);
        let s = self.re.add(self.im).mul(rhs.re.add(rhs.im));
        Self {
            re: ac.sub(bd),
            im: s.sub(ac).sub(bd),
        }
    }

    /// Fast squaring: 2 Fp muls + 3 Fp add/sub.
    #[inline]
    pub fn sqr(self) -> Self {
        let t0 = self.re.add(self.im);
        let t1 = self.re.sub(self.im);
        let ab = self.re.mul(self.im);
        Self {
            re: t0.mul(t1),
            im: ab.dbl(),
        }
    }

    #[inline(always)]
    pub fn norm(self) -> F {
        self.re.sqr().add(self.im.sqr())
    }

    /// Constant-time inversion via norm in Fp (1 Fp::inv + 2 Fp::mul).
    #[inline(always)]
    pub fn inv(self) -> Self {
        let ni = self.norm().inv();
        Self {
            re: self.re.mul(ni),
            im: self.im.neg().mul(ni),
        }
    }

    #[inline(always)]
    pub fn div(self, rhs: Self) -> Self {
        self.mul(rhs.inv())
    }

    /// Strictly constant-time, inversion-free square root in Fp2 (Lean 4 Theorem 28):
    ///   1. delta = (a^2 + b^2)^((p+1)/4)                [1 Fp exp]
    ///   2. t = (a + delta)/2; if t == 0, t = (a - delta)/2 [ct_select]
    ///   3. s = t^((p-3)/4)                              [1 Fp exp]
    ///   4. is_sq = ct_eq(s^2 * t, 1)
    ///      u = t * s, v = (b/2) * s
    ///      (x, y) = is_sq ? (u, v) : (v, -u)
    /// Returns `(root, is_square_choice)` with ZERO inversions and ZERO secret branches!
    pub fn sqrt_ct(self) -> (Self, Choice) {
        let a = self.re;
        let b = self.im;
        let n = a.sqr().add(b.sqr());
        let delta = n.pow_pp1_div4();
        let norm_is_sq = delta.sqr().ct_eq(n);

        let t_pos = a.add(delta).half();
        let t_neg = a.sub(delta).half();
        let t_is_zero = t_pos.ct_is_zero();
        let t = F::ct_select(t_is_zero, t_neg, t_pos);

        let s = t.pow_pm3_div4();
        let s2t = s.sqr().mul(t);
        let t_is_sq = s2t.ct_eq(F::one());

        let u = t.mul(s);
        let v = b.half().mul(s);
        let x = F::ct_select(t_is_sq, u, v);
        let y = F::ct_select(t_is_sq, v, u.neg());

        // Handle self == 0 cleanly (u = v = 0 -> root = 0, ok = TRUE).
        let is_z = self.ct_is_zero();
        let root = Self::ct_select(is_z, Self::zero(), Self::new(x, y));
        let valid = norm_is_sq.and(root.sqr().ct_eq(self));
        (root, valid)
    }

    #[inline(always)]
    pub fn sqrt(self) -> Option<Self> {
        let (r, ok) = self.sqrt_ct();
        if ok.is_true() { Some(r) } else { None }
    }

    #[inline(always)]
    pub fn ct_is_zero(self) -> Choice {
        self.re.ct_is_zero().and(self.im.ct_is_zero())
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.ct_is_zero().is_true()
    }

    #[inline(always)]
    pub fn ct_eq(self, rhs: Self) -> Choice {
        self.re.ct_eq(rhs.re).and(self.im.ct_eq(rhs.im))
    }

    #[inline(always)]
    pub fn ct_select(c: Choice, a: Self, b: Self) -> Self {
        Self {
            re: F::ct_select(c, a.re, b.re),
            im: F::ct_select(c, a.im, b.im),
        }
    }

    #[inline(always)]
    pub fn ct_cneg(self, c: Choice) -> Self {
        Self::ct_select(c, self.neg(), self)
    }

    #[inline(always)]
    pub fn ct_cswap(c: Choice, a: &mut Self, b: &mut Self) {
        F::ct_cswap(c, &mut a.re, &mut b.re);
        F::ct_cswap(c, &mut a.im, &mut b.im);
    }
}
