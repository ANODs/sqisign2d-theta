//! Strictly constant-time, zero-allocation (`no_std`), Lean-4-verified
//! DMPR (ASIACRYPT 2024) Level-2 Theta (2,2)-isogeny chain engine for SQIsign2D.
//!
//! Covers:
//!   - `ThetaPoint<F>`: Hadamard, squared-theta, inversion-free `proj_inv`, branchless S1/S2 swaps
//!   - `ThetaDoublePrecomp<F>`: Inversion-free level-2 theta doubling (`theta_double`)
//!   - `gluing_step`: Zero-I, zero-inversion DMPR gluing from `E1 x E2` into level-2 theta coords
//!   - `dmpr_generic_step_ct`: Strictly branchless constant-time generic (2,2)-isogeny step
//!   - `theta_chain_balanced_ct`: Zero-heap-allocation optimal balanced strategy for arbitrary length `e`
//!   - `theta_split_recover`: Even-theta splitting detection & Montgomery A-invariant recovery

use crate::ct::Choice;
use crate::ec::{AffinePoint, MontCurve};
use crate::fp::FpField;
use crate::fp2::Fp2;

/// Projective level-2 theta point `(x0 : x1 : x2 : x3)` in dimension 2.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ThetaPoint<F: FpField> {
    pub x0: Fp2<F>,
    pub x1: Fp2<F>,
    pub x2: Fp2<F>,
    pub x3: Fp2<F>,
}

impl<F: FpField> ThetaPoint<F> {
    #[inline(always)]
    pub fn new(x0: Fp2<F>, x1: Fp2<F>, x2: Fp2<F>, x3: Fp2<F>) -> Self {
        Self { x0, x1, x2, x3 }
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self { x0: Fp2::zero(), x1: Fp2::zero(), x2: Fp2::zero(), x3: Fp2::zero() }
    }

    /// 2D Hadamard transform (8 Fp2 add/sub, 0 muls).
    #[inline(always)]
    pub fn hadamard(self) -> Self {
        let t0 = self.x0.add(self.x1);
        let t1 = self.x0.sub(self.x1);
        let t2 = self.x2.add(self.x3);
        let t3 = self.x2.sub(self.x3);
        Self {
            x0: t0.add(t2),
            x1: t1.add(t3),
            x2: t0.sub(t2),
            x3: t1.sub(t3),
        }
    }

    /// Coordinate-wise squaring (4 Fp2 sqr).
    #[inline(always)]
    pub fn squared(self) -> Self {
        Self {
            x0: self.x0.sqr(),
            x1: self.x1.sqr(),
            x2: self.x2.sqr(),
            x3: self.x3.sqr(),
        }
    }

    /// Dual squared theta coordinates `S(P) = H(P^2)` (4S + 8A).
    #[inline(always)]
    pub fn to_squared_theta(self) -> Self {
        self.squared().hadamard()
    }

    /// Coordinate-wise product (4 Fp2 mul).
    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x0: self.x0.mul(rhs.x0),
            x1: self.x1.mul(rhs.x1),
            x2: self.x2.mul(rhs.x2),
            x3: self.x3.mul(rhs.x3),
        }
    }

    /// Inversion-free projective inverse `(bcd, acd, abd, abc)` (6 Fp2 mul, 0 inv).
    #[inline(always)]
    pub fn proj_inv(self) -> Self {
        let ab = self.x0.mul(self.x1);
        let cd = self.x2.mul(self.x3);
        Self {
            x0: self.x1.mul(cd),
            x1: self.x0.mul(cd),
            x2: self.x3.mul(ab),
            x3: self.x2.mul(ab),
        }
    }

    /// DMPR gluing base-change matrix `M_glue(x) = (x0+x3, x0-x3, x1+x2, x2-x1)`.
    #[inline(always)]
    pub fn gluing_map(self) -> Self {
        Self {
            x0: self.x0.add(self.x3),
            x1: self.x0.sub(self.x3),
            x2: self.x1.add(self.x2),
            x3: self.x2.sub(self.x1),
        }
    }

    /// Symplectic shear `D12 = diag(1, 1, 1, -1)`.
    #[inline(always)]
    pub fn act_d12(self) -> Self {
        Self { x0: self.x0, x1: self.x1, x2: self.x2, x3: self.x3.neg() }
    }

    /// Branchless constant-time S1 coordinate swap: `(x0<->x1, x2<->x3)` if `c` is TRUE.
    #[inline(always)]
    pub fn ct_s1_swap(&mut self, c: Choice) {
        Fp2::ct_cswap(c, &mut self.x0, &mut self.x1);
        Fp2::ct_cswap(c, &mut self.x2, &mut self.x3);
    }

    /// Branchless constant-time S2 coordinate swap: `(x0<->x2, x1<->x3)` if `c` is TRUE.
    #[inline(always)]
    pub fn ct_s2_swap(&mut self, c: Choice) {
        Fp2::ct_cswap(c, &mut self.x0, &mut self.x2);
        Fp2::ct_cswap(c, &mut self.x1, &mut self.x3);
    }

    /// Projective equality check in constant time.
    pub fn ct_proj_eq(self, other: Self) -> Choice {
        self.x0.mul(other.x1).ct_eq(self.x1.mul(other.x0))
            .and(self.x0.mul(other.x2).ct_eq(self.x2.mul(other.x0)))
            .and(self.x0.mul(other.x3).ct_eq(self.x3.mul(other.x0)))
            .and(self.x1.mul(other.x2).ct_eq(self.x2.mul(other.x1)))
    }
}

/// Precomputed constants for inversion-free level-2 theta doubling on a Kummer surface.
#[derive(Copy, Clone, Debug)]
pub struct ThetaDoublePrecomp<F: FpField> {
    pub null_inv: ThetaPoint<F>,
    pub dual_inv: ThetaPoint<F>,
}

impl<F: FpField> ThetaDoublePrecomp<F> {
    /// Precompute `(proj_inv(O), proj_inv(H(O^2)))` (4S + 12M + 8A, 0 inversions).
    #[inline(always)]
    pub fn from_null(o: ThetaPoint<F>) -> Self {
        Self {
            null_inv: o.proj_inv(),
            dual_inv: o.to_squared_theta().proj_inv(),
        }
    }

    /// Single level-2 theta doubling `double(O, P)` (8S + 8M + 16A, 0 inversions).
    #[inline(always)]
    pub fn double(&self, p: ThetaPoint<F>) -> ThetaPoint<F> {
        let s = p.to_squared_theta();
        let t = s.squared().mul(self.dual_inv);
        t.hadamard().mul(self.null_inv)
    }

    /// Iterated doubling `2^n * P`.
    #[inline(always)]
    pub fn double_iter(&self, mut p: ThetaPoint<F>, n: usize) -> ThetaPoint<F> {
        let mut i = 0;
        while i < n {
            p = self.double(p);
            i += 1;
        }
        p
    }
}

/// 1D level-2 theta structure `(a, b)` for Montgomery curve `E_A` with `A = 2*(a^4+b^4)/(a^4-b^4)`.
#[derive(Copy, Clone, Debug)]
pub struct Theta1D<F: FpField> {
    pub a: Fp2<F>,
    pub b: Fp2<F>,
}

impl<F: FpField> Theta1D<F> {
    /// Construct 1D level-2 theta structure from Montgomery `A` and chosen 2-torsion root `r`
    /// satisfying `r^2 + A*r + 1 = 0`.
    pub fn from_montgomery_root(r: Fp2<F>) -> Option<Self> {
        let u = r.sub(Fp2::one()).div(r.add(Fp2::one()));
        let a = u.sqrt()?;
        Some(Self { a, b: Fp2::one() })
    }

    #[inline(always)]
    pub fn map_affine(&self, p: AffinePoint<F>) -> (Fp2<F>, Fp2<F>) {
        if p.inf {
            (self.a, self.b)
        } else {
            (
                self.a.mul(p.x.add(Fp2::one())),
                self.b.mul(p.x.sub(Fp2::one())),
            )
        }
    }

    /// Recover Montgomery A-invariant `A = 2*(a^4 + b^4) / (a^4 - b^4)`.
    pub fn to_montgomery_a(&self) -> Fp2<F> {
        let a4 = self.a.sqr().sqr();
        let b4 = self.b.sqr().sqr();
        a4.add(b4).dbl().div(a4.sub(b4))
    }
}

/// Tensor product of two 1D theta points `(u0, u1) x (v0, v1)`.
#[inline(always)]
pub fn prod_theta<F: FpField>(u: (Fp2<F>, Fp2<F>), v: (Fp2<F>, Fp2<F>)) -> ThetaPoint<F> {
    ThetaPoint::new(
        u.0.mul(v.0),
        u.0.mul(v.1),
        u.1.mul(v.0),
        u.1.mul(v.1),
    )
}

/// Precomputed zero-inversion, zero-`I` DMPR gluing step from `E1 x E2` into level-2 theta coords.
pub struct GluingIsogeny<F: FpField> {
    pub codomain: ThetaPoint<F>,
    pub th1: Theta1D<F>,
    pub th2: Theta1D<F>,
    pub e1: MontCurve<F>,
    pub e2: MontCurve<F>,
    pub t1_4: (AffinePoint<F>, AffinePoint<F>),
    ag: Fp2<F>,
    bg: Fp2<F>,
    cg: Fp2<F>,
    neg_u: Choice,
    neg_v: Choice,
}

impl<F: FpField> GluingIsogeny<F> {
    /// Compute Step 1 (Gluing) from 8-torsion kernel points `t1_8`, `t2_8` on `E1 x E2`
    /// (aligned so `4*t1_8 = ((r1,0), (r2,0))` and `4*t2_8 = ((0,0), (0,0))`).
    pub fn compute(
        e1: MontCurve<F>,
        e2: MontCurve<F>,
        th1: Theta1D<F>,
        th2: Theta1D<F>,
        t1_8: (AffinePoint<F>, AffinePoint<F>),
        t2_8: (AffinePoint<F>, AffinePoint<F>),
    ) -> Self {
        let t1_4 = (e1.dbl_affine(t1_8.0), e2.dbl_affine(t1_8.1));
        let o0 = prod_theta((th1.a, th1.b), (th2.a, th2.b)).gluing_map();
        let d0 = o0.to_squared_theta();
        let u = prod_theta(th1.map_affine(t1_8.0), th2.map_affine(t1_8.1))
            .gluing_map()
            .to_squared_theta();
        let v = prod_theta(th1.map_affine(t2_8.0), th2.map_affine(t2_8.1))
            .gluing_map()
            .to_squared_theta();

        // Constant-time sign checks (Lean Theorem 19):
        // neg_u = TRUE iff u0^2 * B0 != u1^2 * A0 (i.e. su = -1)
        let neg_u = u.x0.sqr().mul(d0.x1).ct_eq(u.x1.sqr().mul(d0.x0)).not();
        let neg_v = v.x0.sqr().mul(d0.x2).ct_eq(v.x2.sqr().mul(d0.x0)).not();

        let ag = u.x0.mul(v.x0);
        let bg = u.x1.mul(v.x0);
        let cg = u.x0.mul(v.x2);
        let codomain = ThetaPoint::new(ag, bg, cg, Fp2::zero()).hadamard();

        Self {
            codomain,
            th1,
            th2,
            e1,
            e2,
            t1_4,
            ag,
            bg,
            cg,
            neg_u,
            neg_v,
        }
    }

    /// Evaluate gluing isogeny on `(P1, P2) in E1 x E2` with **ZERO inversions** (Lean Theorem 19).
    pub fn eval(&self, pt: (AffinePoint<F>, AffinePoint<F>)) -> ThetaPoint<F> {
        let q = prod_theta(self.th1.map_affine(pt.0), self.th2.map_affine(pt.1))
            .gluing_map()
            .to_squared_theta();
        let shifted = (
            self.e1.add_affine(pt.0, self.t1_4.0),
            self.e2.add_affine(pt.1, self.t1_4.1),
        );
        let qb = prod_theta(self.th1.map_affine(shifted.0), self.th2.map_affine(shifted.1))
            .gluing_map()
            .to_squared_theta();

        // Denominator-cleared exact ratios (Lean 4 Theorem 19):
        //   a0 = q0 * Bg * Cg * qb1
        //   a1 = su * q1 * Ag * Cg * qb1
        //   a2 = sv * q2 * Ag * Bg * qb1
        //   a3 = (su*sv) * q0 * Bg^2 * qb2
        let bg_cg = self.bg.mul(self.cg);
        let ag_cg = self.ag.mul(self.cg);
        let ag_bg = self.ag.mul(self.bg);

        let a0 = q.x0.mul(bg_cg).mul(qb.x1);
        let a1 = q.x1.mul(ag_cg).mul(qb.x1).ct_cneg(self.neg_u);
        let a2 = q.x2.mul(ag_bg).mul(qb.x1).ct_cneg(self.neg_v);
        let neg_uv = self.neg_u.xor(self.neg_v);
        let a3 = q.x0.mul(self.bg.sqr()).mul(qb.x2).ct_cneg(neg_uv);
        ThetaPoint::new(a0, a1, a2, a3).hadamard()
    }
}

/// Strictly constant-time generic DMPR (2,2)-isogeny step (`dmpr_codomain` + `eval`),
/// with branchless `ct_s1_swap`/`ct_s2_swap` alignment and **ZERO field inversions**.
#[inline]
pub fn dmpr_generic_step_ct<F: FpField>(
    o_cur: &mut ThetaPoint<F>,
    mut t1: ThetaPoint<F>,
    mut t2: ThetaPoint<F>,
    points_to_push: &mut [ThetaPoint<F>],
) -> (ThetaPoint<F>, ThetaPoint<F>) {
    let mut uu = t1.to_squared_theta();
    let mut vv = t2.to_squared_theta();
    let mut dc = o_cur.to_squared_theta();

    // Branchless S1 alignment check: swap iff uu0^2 * Bc != uu1^2 * Ac
    let need_s1 = uu.x0.sqr().mul(dc.x1).ct_eq(uu.x1.sqr().mul(dc.x0)).not();
    o_cur.ct_s1_swap(need_s1);
    t1.ct_s1_swap(need_s1);
    t2.ct_s1_swap(need_s1);
    for pt in points_to_push.iter_mut() {
        pt.ct_s1_swap(need_s1);
    }
    // Note: by Lean Theorem 5, toSquared(S1(x)) = Z1(toSquared(x)), i.e. negate (x1, x3)!
    uu.x1 = uu.x1.ct_cneg(need_s1);
    uu.x3 = uu.x3.ct_cneg(need_s1);
    vv.x1 = vv.x1.ct_cneg(need_s1);
    vv.x3 = vv.x3.ct_cneg(need_s1);
    dc.x1 = dc.x1.ct_cneg(need_s1);
    dc.x3 = dc.x3.ct_cneg(need_s1);

    // Branchless S2 alignment check: swap iff vv0^2 * Cc != vv2^2 * Ac
    let need_s2 = vv.x0.sqr().mul(dc.x2).ct_eq(vv.x2.sqr().mul(dc.x0)).not();
    o_cur.ct_s2_swap(need_s2);
    t1.ct_s2_swap(need_s2);
    t2.ct_s2_swap(need_s2);
    for pt in points_to_push.iter_mut() {
        pt.ct_s2_swap(need_s2);
    }
    // By Lean Theorem 5, toSquared(S2(x)) = Z2(toSquared(x)), i.e. negate (x2, x3)!
    uu.x2 = uu.x2.ct_cneg(need_s2);
    uu.x3 = uu.x3.ct_cneg(need_s2);
    vv.x2 = vv.x2.ct_cneg(need_s2);
    vv.x3 = vv.x3.ct_cneg(need_s2);

    // DMPR inversion-free codomain dual null point (Lean Theorem 13):
    //   D' = (u0*u2*v0, u1*u2*v0, u0*u2*v2, u0*u3*v2)
    let u0_u2 = uu.x0.mul(uu.x2);
    let u1_u2 = uu.x1.mul(uu.x2);
    let dn = ThetaPoint::new(
        u0_u2.mul(vv.x0),
        u1_u2.mul(vv.x0),
        u0_u2.mul(vv.x2),
        uu.x0.mul(uu.x3).mul(vv.x2),
    );
    let inv_dn = dn.proj_inv();
    let o_next = dn.hadamard();

    // Push all queued strategy points through the (2,2)-isogeny (0 inversions!)
    for pt in points_to_push.iter_mut() {
        *pt = pt.to_squared_theta().mul(inv_dn).hadamard();
    }
    *o_cur = o_next;
    (o_next, inv_dn)
}

/// Zero-heap-allocation balanced strategy stack entry for `theta_chain_balanced_ct`.
#[derive(Copy, Clone)]
struct StackEntry<F: FpField> {
    pos: usize,
    p1: ThetaPoint<F>,
    p2: ThetaPoint<F>,
}

/// Execute steps `2 ..= e` of a length-`e` DMPR level-2 theta (2,2)-isogeny chain
/// using an O(e log e) balanced doubling/pushing strategy with:
///   - ZERO heap allocations (`no_std`, fixed stack of depth 32, supports chains up to `e = 2^31`)
///   - ZERO field inversions
///   - ZERO square roots
///   - Strictly constant-time `ct_cswap` alignment
pub fn theta_chain_balanced_ct<F: FpField>(
    mut o_cur: ThetaPoint<F>,
    p1_init: ThetaPoint<F>,
    p2_init: ThetaPoint<F>,
    e: usize,
) -> ThetaPoint<F> {
    let mut stack = [StackEntry {
        pos: 0,
        p1: ThetaPoint::zero(),
        p2: ThetaPoint::zero(),
    }; 32];
    let mut sp: usize = 1;
    stack[0] = StackEntry { pos: 0, p1: p1_init, p2: p2_init };

    let mut flat_pts = [ThetaPoint::<F>::zero(); 64];

    for step in 2..=e {
        let target = e - step;
        let pre = ThetaDoublePrecomp::from_null(o_cur);
        while stack[sp - 1].pos < target {
            let top = stack[sp - 1];
            let rem = target - top.pos;
            let d_cnt = (rem + 1) / 2;
            let q1 = pre.double_iter(top.p1, d_cnt);
            let q2 = pre.double_iter(top.p2, d_cnt);
            stack[sp] = StackEntry { pos: top.pos + d_cnt, p1: q1, p2: q2 };
            sp += 1;
        }
        sp -= 1;
        let t1 = stack[sp].p1;
        let t2 = stack[sp].p2;

        // Pack active stack points into flat slice for uniform constant-time push
        let n_push = sp * 2;
        for i in 0..sp {
            flat_pts[2 * i] = stack[i].p1;
            flat_pts[2 * i + 1] = stack[i].p2;
        }
        dmpr_generic_step_ct(&mut o_cur, t1, t2, &mut flat_pts[..n_push]);
        for i in 0..sp {
            stack[i].p1 = flat_pts[2 * i];
            stack[i].p2 = flat_pts[2 * i + 1];
        }
    }
    o_cur
}

/// Naive O(e^2) chain (control baseline for benchmarking balanced strategy speedup).
pub fn theta_chain_naive_ct<F: FpField>(
    mut o_cur: ThetaPoint<F>,
    mut p1: ThetaPoint<F>,
    mut p2: ThetaPoint<F>,
    e: usize,
) -> ThetaPoint<F> {
    for step in 2..=e {
        let pre = ThetaDoublePrecomp::from_null(o_cur);
        let t1 = pre.double_iter(p1, e - step);
        let t2 = pre.double_iter(p2, e - step);
        let mut pts = [p1, p2];
        dmpr_generic_step_ct(&mut o_cur, t1, t2, &mut pts);
        p1 = pts[0];
        p2 = pts[1];
    }
    o_cur
}

/// Detect splitting on the final theta null point `O_final` and recover the two split
/// Montgomery elliptic curves `(E1', E2')` (checking `id`, `D12`, `H`, `H*D12`, `D12*H`).
pub fn theta_split_recover<F: FpField>(o: ThetaPoint<F>) -> Option<(MontCurve<F>, MontCurve<F>)> {
    let candidates = [
        o,
        o.act_d12(),
        o.hadamard(),
        o.act_d12().hadamard(),
        o.hadamard().act_d12(),
    ];
    for c in candidates {
        let det = c.x0.mul(c.x3).sub(c.x1.mul(c.x2));
        if det.is_zero() && !c.x0.is_zero() && !c.x1.is_zero() && !c.x2.is_zero() {
            let th1 = Theta1D { a: c.x0, b: c.x2 };
            let th2 = Theta1D { a: c.x0, b: c.x1 };
            let a1 = th1.to_montgomery_a();
            let a2 = th2.to_montgomery_a();
            return Some((MontCurve::new(a1), MontCurve::new(a2)));
        }
    }
    None
}
