//! Montgomery elliptic curves E_A : y^2 = x^3 + A*x^2 + x over Fp2.
//! Includes strictly constant-time x-only Montgomery arithmetic (xDBL, xADD, xDBLADD, xMUL)
//! plus affine helpers and Velu 3-isogeny for end-to-end Kani's Lemma test construction.

use crate::ct::Choice;
use crate::fp::FpField;
use crate::fp2::Fp2;

/// Projective x-only point `(X : Z)` on Montgomery curve `E_A`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct XPoint<F: FpField> {
    pub x: Fp2<F>,
    pub z: Fp2<F>,
}

impl<F: FpField> XPoint<F> {
    #[inline(always)]
    pub fn new(x: Fp2<F>, z: Fp2<F>) -> Self {
        Self { x, z }
    }

    #[inline(always)]
    pub fn inf() -> Self {
        Self { x: Fp2::one(), z: Fp2::zero() }
    }

    #[inline(always)]
    pub fn ct_cswap(c: Choice, a: &mut Self, b: &mut Self) {
        Fp2::ct_cswap(c, &mut a.x, &mut b.x);
        Fp2::ct_cswap(c, &mut a.z, &mut b.z);
    }

    /// Projective equality: X1 * Z2 == X2 * Z1.
    #[inline(always)]
    pub fn proj_eq(self, other: Self) -> bool {
        self.x.mul(other.z) == other.x.mul(self.z)
    }
}

/// Montgomery curve `E_A : y^2 = x^3 + A*x^2 + x` with precomputed `a24 = (A + 2) / 4`.
#[derive(Copy, Clone, Debug)]
pub struct MontCurve<F: FpField> {
    pub a: Fp2<F>,
    pub a24: Fp2<F>,
}

impl<F: FpField> MontCurve<F> {
    pub fn new(a: Fp2<F>) -> Self {
        let two = Fp2::from_u64(2);
        let four = Fp2::from_u64(4);
        let a24 = a.add(two).div(four);
        Self { a, a24 }
    }

    /// Exact j-invariant: j(E_A) = 256 * (A^2 - 3)^3 / (A^2 - 4).
    pub fn j_invariant(&self) -> Fp2<F> {
        let a2 = self.a.sqr();
        let t = a2.sub(Fp2::from_u64(3));
        let num = Fp2::from_u64(256).mul(t.sqr().mul(t));
        let den = a2.sub(Fp2::from_u64(4));
        num.div(den)
    }

    /// Constant-time Montgomery xDBL (4M + 2S + 4A).
    #[inline(always)]
    pub fn xdbl(&self, p: XPoint<F>) -> XPoint<F> {
        let t0 = p.x.add(p.z).sqr();
        let t1 = p.x.sub(p.z).sqr();
        let t2 = t0.sub(t1);
        let x2 = t0.mul(t1);
        let z2 = t2.mul(t1.add(self.a24.mul(t2)));
        XPoint { x: x2, z: z2 }
    }

    /// Constant-time Montgomery xDBLADD (simultaneous 2*P and P + Q given diff = P - Q).
    #[inline(always)]
    pub fn xdbladd(&self, p: XPoint<F>, q: XPoint<F>, diff: XPoint<F>) -> (XPoint<F>, XPoint<F>) {
        let a = p.x.add(p.z);
        let aa = a.sqr();
        let b = p.x.sub(p.z);
        let bb = b.sqr();
        let e = aa.sub(bb);
        let c = q.x.add(q.z);
        let d = q.x.sub(q.z);
        let da = d.mul(a);
        let cb = c.mul(b);
        let x_add = diff.z.mul(da.add(cb).sqr());
        let z_add = diff.x.mul(da.sub(cb).sqr());
        let x_dbl = aa.mul(bb);
        let z_dbl = e.mul(bb.add(self.a24.mul(e)));
        (XPoint { x: x_dbl, z: z_dbl }, XPoint { x: x_add, z: z_add })
    }

    /// Strictly constant-time Montgomery ladder computing `[k]P` for a `nbits`-bit scalar `k`.
    pub fn xmul_ct(&self, p: XPoint<F>, scalar_le: &[u64], nbits: usize) -> XPoint<F> {
        let mut r0 = XPoint::inf();
        let mut r1 = p;
        let mut swap = Choice::FALSE;
        let mut i = nbits;
        while i > 0 {
            i -= 1;
            let bit = ((scalar_le[i / 64] >> (i % 64)) & 1) as u8;
            let b = Choice::from_u8(bit);
            swap = swap.xor(b);
            XPoint::ct_cswap(swap, &mut r0, &mut r1);
            swap = b;
            let (nr0, nr1) = self.xdbladd(r0, r1, p);
            r0 = nr0;
            r1 = nr1;
        }
        XPoint::ct_cswap(swap, &mut r0, &mut r1);
        r0
    }
}

/// Affine point on `E_A : y^2 = x^3 + A*x^2 + x` (used for gluing setup and Kani test generation).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AffinePoint<F: FpField> {
    pub x: Fp2<F>,
    pub y: Fp2<F>,
    pub inf: bool,
}

impl<F: FpField> AffinePoint<F> {
    pub fn infinity() -> Self {
        Self { x: Fp2::zero(), y: Fp2::zero(), inf: true }
    }

    pub fn new(x: Fp2<F>, y: Fp2<F>) -> Self {
        Self { x, y, inf: false }
    }

    pub fn neg(self) -> Self {
        if self.inf { self } else { Self::new(self.x, self.y.neg()) }
    }

    pub fn to_xpoint(self) -> XPoint<F> {
        if self.inf { XPoint::inf() } else { XPoint::new(self.x, Fp2::one()) }
    }
}

impl<F: FpField> MontCurve<F> {
    pub fn on_curve(&self, p: AffinePoint<F>) -> bool {
        if p.inf {
            return true;
        }
        let x2 = p.x.sqr();
        p.y.sqr() == x2.mul(p.x).add(self.a.mul(x2)).add(p.x)
    }

    pub fn dbl_affine(&self, p: AffinePoint<F>) -> AffinePoint<F> {
        if p.inf || p.y.is_zero() {
            return AffinePoint::infinity();
        }
        let x2 = p.x.sqr();
        let num = Fp2::from_u64(3).mul(x2).add(self.a.dbl().mul(p.x)).add(Fp2::one());
        let den = p.y.dbl();
        let lam = num.div(den);
        let x3 = lam.sqr().sub(self.a).sub(p.x.dbl());
        let y3 = lam.mul(p.x.sub(x3)).sub(p.y);
        AffinePoint::new(x3, y3)
    }

    pub fn add_affine(&self, p: AffinePoint<F>, q: AffinePoint<F>) -> AffinePoint<F> {
        if p.inf {
            return q;
        }
        if q.inf {
            return p;
        }
        if p.x == q.x {
            if p.y == q.y.neg() {
                return AffinePoint::infinity();
            }
            return self.dbl_affine(p);
        }
        let lam = q.y.sub(p.y).div(q.x.sub(p.x));
        let x3 = lam.sqr().sub(self.a).sub(p.x).sub(q.x);
        let y3 = lam.mul(p.x.sub(x3)).sub(p.y);
        AffinePoint::new(x3, y3)
    }

    pub fn mul_affine_u128(&self, mut k: u128, mut p: AffinePoint<F>) -> AffinePoint<F> {
        let mut r = AffinePoint::infinity();
        while k > 0 {
            if (k & 1) == 1 {
                r = self.add_affine(r, p);
            }
            p = self.dbl_affine(p);
            k >>= 1;
        }
        r
    }

    pub fn mul_affine_pow2(&self, p: AffinePoint<F>, n: usize) -> AffinePoint<F> {
        let mut q = p;
        for _ in 0..n {
            q = self.dbl_affine(q);
        }
        q
    }
}

/// Velu 3-isogeny `tau3 : E0 -> E3` from `E0: y^2 = x^3 + x` (A = 0) over Fp2.
pub struct Velu3Isogeny<F: FpField> {
    pub codomain: MontCurve<F>,
    x0: Fp2<F>,
    v: Fp2<F>,
    u: Fp2<F>,
    r: Fp2<F>,
    s_inv: Fp2<F>,
    s32_inv: Fp2<F>,
}

impl<F: FpField> Velu3Isogeny<F> {
    /// Construct an Fp2-rational Velu 3-isogeny from E0 (A = 0) to Montgomery curve E3.
    pub fn from_e0() -> Self {
        let s3 = Fp2::<F>::from_u64(3).sqrt().expect("sqrt(3) in Fp2");
        let three = Fp2::from_u64(3);
        let m3 = Fp2::from_i64(-3);
        let two = Fp2::from_u64(2);
        let mut x0_sq = m3.add(two.mul(s3)).div(three);
        let x0 = match x0_sq.sqrt() {
            Some(rt) => rt,
            None => {
                x0_sq = m3.sub(two.mul(s3)).div(three);
                x0_sq.sqrt().expect("3-division root in Fp2")
            }
        };
        let v = Fp2::from_u64(6).mul(x0_sq).add(two);
        let u = Fp2::from_u64(4).mul(x0.mul(x0_sq).add(x0));
        let w = u.add(x0.mul(v));
        let a4 = Fp2::one().sub(Fp2::from_u64(5).mul(v));
        let _a6 = Fp2::from_i64(-7).mul(w);
        let r = v.neg().div(x0).add(u.div(x0_sq));
        let b_coeff = three.mul(r.sqr()).add(a4);
        let mut s = b_coeff.sqrt().expect("sqrt(B) in Fp2");
        let ss = match s.sqrt() {
            Some(rt) => rt,
            None => {
                s = s.neg();
                s.sqrt().expect("sqrt(-s) in Fp2")
            }
        };
        let a3 = three.mul(r).div(s);
        let s_inv = s.inv();
        let s32_inv = s.mul(ss).inv();
        Self {
            codomain: MontCurve::new(a3),
            x0,
            v,
            u,
            r,
            s_inv,
            s32_inv,
        }
    }

    pub fn eval(&self, p: AffinePoint<F>) -> AffinePoint<F> {
        if p.inf {
            return AffinePoint::infinity();
        }
        let dx = p.x.sub(self.x0);
        if dx.is_zero() {
            return AffinePoint::infinity();
        }
        let dx_inv = dx.inv();
        let dx_inv2 = dx_inv.sqr();
        let x_w = p.x.add(self.v.mul(dx_inv)).add(self.u.mul(dx_inv2));
        let y_w = p.y.mul(
            Fp2::one()
                .sub(self.v.mul(dx_inv2))
                .sub(self.u.dbl().mul(dx_inv).mul(dx_inv2)),
        );
        let xm = x_w.sub(self.r).mul(self.s_inv);
        let ym = y_w.mul(self.s32_inv);
        AffinePoint::new(xm, ym)
    }
}
